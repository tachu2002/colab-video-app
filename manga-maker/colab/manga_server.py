# -*- coding: utf-8 -*-
"""
漫画メーカー Colab サーバー (Google Colab L4 用)

- 参考画像の解析（Qwen3-VL）
- あらすじ → ネーム（コマ割り・構図・セリフ）生成（Qwen3-VL）
- コマ画像の生成（SDXL アニメ系モデル + IP-Adapter Plus で画風を維持）

環境変数 MANGA_MOCK=1 で GPU なしの動作確認用モードになる。
"""
import base64
import io
import json
import os
import random
import re
import threading
import time
import traceback
import uuid
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image, ImageDraw, ImageFont

VERSION = "1.0.0"
MOCK = os.environ.get("MANGA_MOCK", "0") == "1"
# 空欄なら GPU に合わせて自動選択（L4/A100: 8B、T4: 4B を4bit化）
LLM_ID = os.environ.get("MANGA_LLM_ID", "")
LLM_BIG = "Qwen/Qwen3-VL-8B-Instruct"
LLM_SMALL = "Qwen/Qwen3-VL-4B-Instruct"
VAE_FIX = "madebyollin/sdxl-vae-fp16-fix"
SD_ID = os.environ.get("MANGA_SD_ID", "cagliostrolab/animagine-xl-4.0")
IPA_REPO = "h94/IP-Adapter"

# SDXL で扱いやすい解像度（幅, 高さ）
SDXL_BUCKETS = [
    (1024, 1024), (1152, 896), (896, 1152), (1216, 832), (832, 1216),
    (1344, 768), (768, 1344), (1536, 640), (640, 1536),
]

BASE_NEG = (
    "lowres, bad anatomy, bad hands, text, speech bubble, letters, words, error, "
    "missing finger, extra digits, fewer digits, cropped, worst quality, low quality, "
    "low score, bad score, average score, signature, watermark, username, blurry, "
    "multiple views, panels, comic panel border"
)
QUALITY = "masterpiece, high score, great score, absurdres"
MONO_TAGS = "monochrome, greyscale, manga, screentone, lineart, ink"

app = FastAPI(title="Manga Maker Server", version=VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------- 状態
STATE: Dict[str, Any] = {
    "loading": True,
    "load_message": "準備中",
    "load_error": None,
    "gpu": None,
    "profile": None,  # "large"（L4など）/ "small"（T4など）
    "default_steps": 28,
}
JOBS: Dict[str, Dict[str, Any]] = {}
REFS: Dict[str, Dict[str, Any]] = {}  # ref_id -> {"images": [PIL], "embeds": {...}}
GPU_LOCK = threading.Lock()


def log(msg: str):
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


# ---------------------------------------------------------------- 画像ユーティリティ
def b64_to_image(data: str) -> Image.Image:
    if "," in data[:100]:
        data = data.split(",", 1)[1]
    img = Image.open(io.BytesIO(base64.b64decode(data)))
    return img.convert("RGB")


def image_to_b64(img: Image.Image, fmt: str = "JPEG", quality: int = 92) -> str:
    buf = io.BytesIO()
    if fmt == "JPEG":
        img.convert("RGB").save(buf, format="JPEG", quality=quality)
        mime = "image/jpeg"
    else:
        img.save(buf, format="PNG")
        mime = "image/png"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode()


def nearest_bucket(w: float, h: float):
    target = w / max(h, 1e-6)
    return min(SDXL_BUCKETS, key=lambda b: abs((b[0] / b[1]) - target))


def shrink(img: Image.Image, max_side: int = 768) -> Image.Image:
    w, h = img.size
    s = max_side / max(w, h)
    if s < 1:
        img = img.resize((int(w * s), int(h * s)), Image.LANCZOS)
    return img


# ---------------------------------------------------------------- JSON 取り出し
def extract_json(text: str) -> Any:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    if m:
        text = m.group(1)
    start = None
    for i, ch in enumerate(text):
        if ch in "{[":
            start = i
            break
    if start is None:
        raise ValueError("JSONが見つかりません")
    opener = text[start]
    closer = "}" if opener == "{" else "]"
    depth = 0
    in_str = False
    esc = False
    for j in range(start, len(text)):
        c = text[j]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == opener:
            depth += 1
        elif c == closer:
            depth -= 1
            if depth == 0:
                chunk = text[start:j + 1]
                chunk = re.sub(r",\s*([}\]])", r"\1", chunk)  # 末尾カンマを除去
                return json.loads(chunk)
    raise ValueError("JSONが途中で切れています")


# ---------------------------------------------------------------- モデル管理
class Models:
    """LLM と SDXL を L4 (24GB) で扱うため、必要なほうだけ GPU に置く。"""

    def __init__(self):
        self.llm = None
        self.processor = None
        self.pipe = None
        self.compel = None
        self.on_gpu = None  # "llm" / "sd" / "both" / None
        self.profile = "large"

    def load(self):
        global LLM_ID
        import torch
        from transformers import AutoProcessor, CLIPVisionModelWithProjection, AutoModelForImageTextToText
        from diffusers import (StableDiffusionXLPipeline, EulerAncestralDiscreteScheduler,
                               AutoencoderKL)

        if not torch.cuda.is_available():
            raise RuntimeError("GPUが見つかりません。ランタイムのタイプでGPU（T4 または L4）を選んでください")
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / 1024 ** 3
        bf16 = torch.cuda.is_bf16_supported() and props.major >= 8
        STATE["gpu"] = f"{props.name}（{vram_gb:.0f}GB）"
        # L4(24GB)/A100 は大きいモデル＋入れ替え、T4(16GB) は小さいモデル＋省メモリ
        self.profile = "large" if (vram_gb >= 20 and bf16) else "small"
        STATE["profile"] = self.profile
        STATE["default_steps"] = 28 if self.profile == "large" else 24
        if not LLM_ID:
            LLM_ID = LLM_BIG if self.profile == "large" else LLM_SMALL
        log(f"GPU: {STATE['gpu']} / 構成: {self.profile} / 言語モデル: {LLM_ID}")

        STATE["load_message"] = "画像モデルを読み込み中（SDXL）"
        log(STATE["load_message"])
        image_encoder = CLIPVisionModelWithProjection.from_pretrained(
            IPA_REPO, subfolder="models/image_encoder", torch_dtype=torch.float16
        )
        # fp16 でも黒画像にならない VAE（メモリも節約できる）
        vae = AutoencoderKL.from_pretrained(VAE_FIX, torch_dtype=torch.float16)
        pipe = StableDiffusionXLPipeline.from_pretrained(
            SD_ID, torch_dtype=torch.float16, use_safetensors=True, vae=vae,
            image_encoder=image_encoder, add_watermarker=False,
        )
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
        STATE["load_message"] = "画風参照モデルを読み込み中（IP-Adapter）"
        log(STATE["load_message"])
        pipe.load_ip_adapter(IPA_REPO, subfolder="sdxl_models",
                             weight_name="ip-adapter-plus_sdxl_vit-h.safetensors")
        pipe.set_progress_bar_config(disable=True)
        try:
            pipe.enable_vae_slicing()
            pipe.enable_vae_tiling()
        except Exception:
            pass
        self.pipe = pipe

        STATE["load_message"] = "言語モデルを読み込み中（" + LLM_ID.split("/")[-1] + "）"
        log(STATE["load_message"])
        self.processor = AutoProcessor.from_pretrained(LLM_ID)
        if self.profile == "large":
            # CPU に置いておき、使うときだけ GPU に移す
            self.llm = AutoModelForImageTextToText.from_pretrained(
                LLM_ID, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
            pipe.to("cuda")
            self.on_gpu = "sd"
        else:
            # T4：言語モデルは4bitで常にGPU、画像モデルは部品ごとにGPUへ出し入れ
            from transformers import BitsAndBytesConfig
            qcfg = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float32, bnb_4bit_use_double_quant=True,
                llm_int8_skip_modules=["visual", "lm_head"],
            )
            self.llm = AutoModelForImageTextToText.from_pretrained(
                LLM_ID, torch_dtype=torch.float32, quantization_config=qcfg,
                device_map={"": 0}, low_cpu_mem_usage=True)
            pipe.enable_model_cpu_offload()
            self.on_gpu = "both"
        self.llm.eval()
        self._make_compel()

    def _make_compel(self):
        try:
            from compel import Compel, ReturnedEmbeddingsType
            p = self.pipe
            self.compel = Compel(
                tokenizer=[p.tokenizer, p.tokenizer_2],
                text_encoder=[p.text_encoder, p.text_encoder_2],
                returned_embeddings_type=ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED,
                requires_pooled=[False, True],
                truncate_long_prompts=False,
            )
        except Exception as e:  # compel が無くても動く（長いプロンプトは切れる）
            log(f"compel 使用不可: {e}")
            self.compel = None

    def _empty(self):
        import torch, gc
        gc.collect()
        torch.cuda.empty_cache()

    def use_llm(self):
        if self.profile != "large" or self.on_gpu == "llm":
            return
        self.pipe.to("cpu")
        self._empty()
        self.llm.to("cuda")
        self.on_gpu = "llm"

    def use_sd(self):
        if self.profile != "large" or self.on_gpu == "sd":
            return
        self.llm.to("cpu")
        self._empty()
        self.pipe.to("cuda")
        self.on_gpu = "sd"

    @property
    def llm_device(self):
        return next(self.llm.parameters()).device

    # ---------------- LLM
    def chat(self, text: str, images: Optional[List[Image.Image]] = None,
             max_new_tokens: int = 1500, temperature: float = 0.7) -> str:
        import torch
        self.use_llm()
        content = []
        for im in images or []:
            content.append({"type": "image", "image": shrink(im, 896)})
        content.append({"type": "text", "text": text})
        messages = [{"role": "user", "content": content}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to("cuda")
        if self.profile == "small":
            # 画像の値を言語モデルの型に合わせる
            for k in ("pixel_values", "pixel_values_videos"):
                if k in inputs and inputs[k] is not None:
                    inputs[k] = inputs[k].to(torch.float32)
        with torch.inference_mode():
            out = self.llm.generate(
                **inputs, max_new_tokens=max_new_tokens,
                do_sample=temperature > 0, temperature=max(temperature, 0.01),
                top_p=0.9, repetition_penalty=1.05,
            )
        trimmed = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True)[0]

    def chat_json(self, text: str, images=None, max_new_tokens=1500, retries=2) -> Any:
        last = None
        for attempt in range(retries + 1):
            temp = 0.7 if attempt == 0 else 0.3
            raw = self.chat(text, images, max_new_tokens=max_new_tokens, temperature=temp)
            try:
                return extract_json(raw)
            except Exception as e:
                last = e
                log(f"JSON解析失敗（{attempt + 1}回目）: {e}\n{raw[:400]}")
        raise RuntimeError(f"言語モデルの出力を読み取れませんでした: {last}")

    # ---------------- SDXL
    def ref_embeds(self, ref_id: str, mode: str):
        """参考画像の IP-Adapter 埋め込みを作ってキャッシュする。"""
        import torch
        ref = REFS[ref_id]
        if "embeds" not in ref:
            self.use_sd()
            images = [shrink(im, 1024) for im in ref["images"]]
            with torch.inference_mode():
                embeds = self.pipe.prepare_ip_adapter_image_embeds(
                    ip_adapter_image=[images], ip_adapter_image_embeds=None,
                    device="cuda", num_images_per_prompt=1,
                    do_classifier_free_guidance=True,
                )
            ref["embeds"] = [e.to("cpu") for e in embeds]
        return [e.to("cuda", dtype=torch.float16) for e in ref["embeds"]]

    def set_ip_scale(self, mode: str, strength: float):
        s = float(max(0.0, min(1.5, strength)))
        if mode == "style":  # InstantStyle：画風のみ（構図・キャラの形は写さない）
            scale = {"up": {"block_0": [0.0, s, 0.0]}}
        elif mode == "style_layout":
            scale = {"down": {"block_2": [0.0, s]}, "up": {"block_0": [0.0, s, 0.0]}}
        else:  # "full"：画風＋キャラの見た目も強く写す
            scale = s * 0.75
        self.pipe.set_ip_adapter_scale(scale)

    def generate(self, prompt: str, negative: str, width: int, height: int, seed: int,
                 steps: int, cfg: float, ref_id: Optional[str], mode: str, strength: float):
        import torch
        self.use_sd()
        kwargs = dict(width=width, height=height, num_inference_steps=steps,
                      guidance_scale=cfg,
                      generator=torch.Generator("cpu").manual_seed(seed))
        if ref_id and ref_id in REFS and strength > 0:
            kwargs["ip_adapter_image_embeds"] = self.ref_embeds(ref_id, mode)
            self.set_ip_scale(mode, strength)
        else:
            # 参考画像なし：IP-Adapter を無効化（ゼロ画像を弱く与える）
            self.pipe.set_ip_adapter_scale(0.0)
            kwargs["ip_adapter_image"] = [Image.new("RGB", (224, 224), "white")]
        with torch.inference_mode():
            if self.compel is not None:
                try:
                    cond, pooled = self.compel(prompt)
                    ncond, npooled = self.compel(negative)
                    cond, ncond = self.compel.pad_conditioning_tensors_to_same_length([cond, ncond])
                    return self.pipe(prompt_embeds=cond, pooled_prompt_embeds=pooled,
                                     negative_prompt_embeds=ncond,
                                     negative_pooled_prompt_embeds=npooled, **kwargs).images[0]
                except Exception as e:
                    log(f"compel で失敗したため通常のプロンプトで生成します: {e}")
                    self.compel = None
                    kwargs["generator"] = torch.Generator("cpu").manual_seed(seed)
            return self.pipe(prompt=prompt, negative_prompt=negative, **kwargs).images[0]


MODELS = Models()


# ---------------------------------------------------------------- モック（GPU不要の確認用）
def mock_panel(prompt: str, w: int, h: int, seed: int) -> Image.Image:
    rnd = random.Random(seed)
    img = Image.new("RGB", (w, h), (rnd.randint(200, 250),) * 3)
    d = ImageDraw.Draw(img)
    for _ in range(12):
        x, y = rnd.randint(0, w), rnd.randint(0, h)
        r = rnd.randint(40, 260)
        g = rnd.randint(60, 200)
        d.ellipse([x - r, y - r, x + r, y + r], outline=(20, 20, 20), width=6, fill=(g, g, g))
    d.text((20, 20), prompt[:120], fill=(0, 0, 0))
    return img


# ---------------------------------------------------------------- ジョブ
def new_job(kind: str) -> Dict[str, Any]:
    jid = uuid.uuid4().hex[:12]
    job = {"id": jid, "kind": kind, "status": "queued", "progress": 0.0,
           "message": "順番待ち", "result": None, "error": None, "created": time.time()}
    JOBS[jid] = job
    # 古いジョブを片付ける
    for k in [k for k, v in JOBS.items() if time.time() - v["created"] > 6 * 3600]:
        JOBS.pop(k, None)
    return job


def run_job(job, fn):
    def worker():
        with GPU_LOCK:
            job["status"] = "running"
            try:
                job["result"] = fn(job)
                job["status"] = "done"
                job["progress"] = 1.0
                job["message"] = "完了"
            except Exception as e:
                traceback.print_exc()
                job["status"] = "error"
                job["error"] = str(e)
                job["message"] = "エラー"
    threading.Thread(target=worker, daemon=True).start()


# ---------------------------------------------------------------- プロンプト（LLM向け）
ANALYZE_PROMPT = """あなたは漫画の作画監督です。添付の参考画像（{n}枚）を細かく観察し、
この絵柄で新しい漫画を描くための「画風の設定書」と「登場人物の設定書」を作ってください。
{notes}
観察する点：線の太さ・強弱、塗り（ベタ・トーン・グラデーション・カラーかどうか）、目や顔の描き方、
頭身、背景の描き込み量、時代感、全体の雰囲気。登場人物は髪型・髪色・目の色・服装・体格・年齢・小物を具体的に。

次のJSONだけを出力してください（説明文は不要）：
{{
  "monochrome": true または false（白黒漫画ならtrue）,
  "style_ja": "画風の説明（日本語、2〜3文）",
  "style_tags": "画風を表す英語のDanbooruタグをカンマ区切りで10〜20個（例: thick lineart, flat color, chibi, 90s anime style）",
  "characters": [
    {{"name": "人物の呼び名（不明なら「人物A」など）",
      "gender_tag": "1girl / 1boy / 1other のどれか",
      "look_ja": "見た目の説明（日本語）",
      "look_tags": "見た目を表す英語Danbooruタグをカンマ区切りで10〜20個（髪型・髪色・目・服装など）"}}
  ]
}}"""

OUTLINE_PROMPT = """あなたはプロの漫画編集者です。次のあらすじから{fmt_desc}の漫画の構成を作ってください。

# あらすじ
{synopsis}

# 登場人物
{chars}

# 条件
- 全{n_units}{unit}。{unit_rule}
- 起承転結がはっきりし、最後のコマ・ページで話がきちんと落ちること。
- 登場人物の名前は上の一覧の表記を使うこと（新しい人物を出してもよい）。

次のJSONだけを出力してください：
{{
  "title": "作品タイトル（日本語）",
  "units": [
    {{"no": 1, "summary": "この{unit}で起こること（日本語、1〜2文）", "panels": コマ数}}
  ]
}}"""

PAGE_PROMPT = """あなたはプロの漫画家です。次の{unit}のネーム（コマ割りとセリフ）を作ってください。

# 作品
タイトル：{title}
全体のあらすじ：{synopsis}
画風：{style_ja}

# 登場人物
{chars}

# これまでの流れ
{prev}

# この{unit}（{no}/{total}）
{summary}
コマ数：{n_panels}

# ルール
- コマは読む順に並べる。各コマに構図（ロング・アップ・あおりなど）と動きを具体的に。
- セリフは日本語で短く自然に（1つの吹き出しは25文字以内）。セリフがないコマがあってもよい。
- "prompt" は画像生成用の英語Danbooruタグ（人物の髪や服などの見た目は書かない。人数、構図、表情、動作、背景、時間帯、カメラアングルを書く）。
- "size" は large / medium / small。見せ場は large。
- "kind" は speech（会話）/ thought（心の声）/ narration（ナレーション）/ shout（叫び）。
- "sfx" は擬音（ドン、ザワザワなど。無ければ空文字）。

次のJSONだけを出力してください：
{{
  "panels": [
    {{
      "size": "medium",
      "shot_ja": "構図と内容の説明（日本語）",
      "characters": ["登場する人物名"],
      "prompt": "2girls, upper body, smiling, classroom, afternoon, from side",
      "dialogue": [{{"speaker": "人物名", "kind": "speech", "text": "セリフ"}}],
      "sfx": ""
    }}
  ]
}}"""


def chars_text(characters: List[Dict[str, Any]]) -> str:
    if not characters:
        return "（指定なし。あらすじから決めてよい）"
    lines = []
    for c in characters:
        lines.append(f"- {c.get('name', '?')}：{c.get('look_ja', '') or c.get('role', '')}")
    return "\n".join(lines)


# ---------------------------------------------------------------- API モデル
class AnalyzeReq(BaseModel):
    images: List[str]
    notes: str = ""


class PlanReq(BaseModel):
    synopsis: str
    format: str = "pages"  # "yonkoma" / "pages"
    count: int = 10  # 4コマ本数 または ページ数
    characters: List[Dict[str, Any]] = []
    style_ja: str = ""


class PanelReq(BaseModel):
    ref_id: Optional[str] = None
    prompt: str
    characters: List[str] = []
    character_defs: List[Dict[str, Any]] = []
    style_tags: str = ""
    monochrome: bool = True
    width: int = 1024
    height: int = 1024
    seed: int = -1
    steps: int = 0  # 0 = GPUに合わせて自動（L4: 28、T4: 24）
    cfg: float = 5.0
    mode: str = "style"  # style / style_layout / full
    strength: float = 0.8
    extra_negative: str = ""


class RefReq(BaseModel):
    images: List[str]


# ---------------------------------------------------------------- エンドポイント
@app.get("/health")
def health():
    return {
        "ok": not STATE["loading"] and STATE["load_error"] is None,
        "loading": STATE["loading"],
        "message": STATE["load_message"],
        "error": STATE["load_error"],
        "gpu": STATE["gpu"],
        "mock": MOCK,
        "version": VERSION,
        "llm": LLM_ID,
        "sd": SD_ID,
        "profile": STATE["profile"],
        "default_steps": STATE["default_steps"],
        "busy": GPU_LOCK.locked(),
    }


def require_ready():
    if STATE["loading"]:
        raise HTTPException(503, f"準備中です：{STATE['load_message']}")
    if STATE["load_error"]:
        raise HTTPException(500, f"モデルの読み込みに失敗しました：{STATE['load_error']}")


@app.post("/refs")
def set_refs(req: RefReq):
    """参考画像を登録して ref_id を返す（再接続時の再登録にも使う）。"""
    require_ready()
    if not req.images:
        raise HTTPException(400, "画像がありません")
    imgs = [b64_to_image(b) for b in req.images[:8]]
    rid = uuid.uuid4().hex[:12]
    REFS[rid] = {"images": imgs}
    return {"ref_id": rid, "count": len(imgs)}


@app.post("/analyze")
def analyze(req: AnalyzeReq):
    require_ready()
    if not req.images:
        raise HTTPException(400, "参考画像がありません")
    imgs = [b64_to_image(b) for b in req.images[:8]]
    rid = uuid.uuid4().hex[:12]
    REFS[rid] = {"images": imgs}
    job = new_job("analyze")

    def fn(job):
        job["message"] = "参考画像を観察しています"
        job["progress"] = 0.1
        if MOCK:
            time.sleep(1.5)
            res = {"monochrome": True, "style_ja": "（デモ）太めの線とトーンの白黒漫画。",
                   "style_tags": "thick lineart, screentone, clean lines",
                   "characters": [{"name": "人物A", "gender_tag": "1girl",
                                   "look_ja": "黒髪ボブの女の子", "look_tags": "black hair, bob cut"}]}
        else:
            notes = f"\nユーザーからの補足：{req.notes}\n" if req.notes.strip() else ""
            res = MODELS.chat_json(ANALYZE_PROMPT.format(n=len(imgs), notes=notes), imgs,
                                   max_new_tokens=1200)
            # 先に埋め込みも作っておく
            job["message"] = "画風の特徴を記録しています"
            job["progress"] = 0.8
            MODELS.ref_embeds(rid, "style")
        res["ref_id"] = rid
        return res

    run_job(job, fn)
    return {"job_id": job["id"], "ref_id": rid}


@app.post("/plan")
def plan(req: PlanReq):
    require_ready()
    if not req.synopsis.strip():
        raise HTTPException(400, "あらすじが空です")
    job = new_job("plan")
    yonkoma = req.format == "yonkoma"
    n_units = max(1, min(int(req.count), 40))
    unit = "本" if yonkoma else "ページ"
    page_unit = "4コマ" if yonkoma else "ページ"

    def fn(job):
        chars = chars_text(req.characters)
        if MOCK:
            return mock_plan(req, yonkoma, n_units, job)
        job["message"] = "全体の構成を考えています"
        job["progress"] = 0.03
        fmt_desc = f"4コマ漫画{n_units}本" if yonkoma else f"{n_units}ページ"
        unit_rule = ("1本は必ず4コマ（起・承・転・結）。panels は必ず 4。" if yonkoma
                     else "1ページは3〜6コマ。見せ場のページはコマを少なく大きく。")
        outline = MODELS.chat_json(OUTLINE_PROMPT.format(
            fmt_desc=fmt_desc, synopsis=req.synopsis, chars=chars, n_units=n_units,
            unit=page_unit if not yonkoma else unit, unit_rule=unit_rule),
            max_new_tokens=300 + 120 * n_units)
        units = outline.get("units") or []
        # 数を合わせる
        if len(units) < n_units:
            for i in range(len(units), n_units):
                units.append({"no": i + 1, "summary": "（続き）", "panels": 4})
        units = units[:n_units]
        title = outline.get("title") or "無題"
        pages = []
        prev_summaries: List[str] = []
        for i, u in enumerate(units):
            job["message"] = f"{i + 1}/{n_units}{unit}目のネームを作っています"
            job["progress"] = 0.05 + 0.95 * (i / n_units)
            n_panels = 4 if yonkoma else max(1, min(int(u.get("panels") or 4), 7))
            prev = "\n".join(prev_summaries[-4:]) or "（最初の" + page_unit + "）"
            data = MODELS.chat_json(PAGE_PROMPT.format(
                unit=page_unit, title=title, synopsis=req.synopsis,
                style_ja=req.style_ja or "指定なし", chars=chars, prev=prev,
                no=i + 1, total=n_units, summary=u.get("summary", ""), n_panels=n_panels),
                max_new_tokens=350 * n_panels + 200)
            panels = normalize_panels(data.get("panels") or [], n_panels if yonkoma else None)
            pages.append({"summary": u.get("summary", ""), "panels": panels})
            prev_summaries.append(f"{i + 1}{unit}目：{u.get('summary', '')}")
        return {"title": title, "format": req.format, "pages": pages}

    run_job(job, fn)
    return {"job_id": job["id"]}


def normalize_panels(panels: List[Dict[str, Any]], exact: Optional[int]) -> List[Dict[str, Any]]:
    out = []
    for p in panels:
        if not isinstance(p, dict):
            continue
        dlg = []
        for d in p.get("dialogue") or []:
            if isinstance(d, dict) and str(d.get("text", "")).strip():
                kind = d.get("kind", "speech")
                if kind not in ("speech", "thought", "narration", "shout"):
                    kind = "speech"
                dlg.append({"speaker": str(d.get("speaker", "")), "kind": kind,
                            "text": str(d.get("text", "")).strip()})
        size = p.get("size", "medium")
        if size not in ("large", "medium", "small"):
            size = "medium"
        chars = p.get("characters") or []
        if isinstance(chars, str):
            chars = [c.strip() for c in chars.split(",") if c.strip()]
        out.append({"size": size, "shot_ja": str(p.get("shot_ja", "")),
                    "characters": [str(c) for c in chars],
                    "prompt": str(p.get("prompt", "")), "dialogue": dlg,
                    "sfx": str(p.get("sfx", "") or "")})
    if exact:
        while len(out) < exact:
            out.append({"size": "medium", "shot_ja": "（空きコマ）", "characters": [],
                        "prompt": "scenery", "dialogue": [], "sfx": ""})
        out = out[:exact]
    if not out:
        out = [{"size": "large", "shot_ja": "（空きコマ）", "characters": [],
                "prompt": "scenery", "dialogue": [], "sfx": ""}]
    return out


def mock_plan(req: PlanReq, yonkoma: bool, n_units: int, job) -> Dict[str, Any]:
    sentences = [s for s in re.split(r"[。！？\n]", req.synopsis) if s.strip()] or ["話が始まる"]
    names = [c.get("name", "人物A") for c in req.characters] or ["人物A"]
    pages = []
    k = 0
    for i in range(n_units):
        job["progress"] = (i + 1) / n_units
        job["message"] = f"{i + 1}/{n_units}"
        time.sleep(0.3)
        n = 4 if yonkoma else [4, 5, 3, 6][i % 4]
        panels = []
        for j in range(n):
            s = sentences[k % len(sentences)]
            k += 1
            panels.append({
                "size": "large" if (not yonkoma and j == 0 and i % 2 == 0) else "medium",
                "shot_ja": f"{s}（デモの構図）", "characters": names[:1],
                "prompt": "1girl, upper body, classroom",
                "dialogue": [{"speaker": names[0], "kind": ["speech", "thought", "shout", "narration"][j % 4],
                              "text": s[:24] or "……"}],
                "sfx": "ドン" if j == n - 1 else ""})
        pages.append({"summary": sentences[i % len(sentences)], "panels": panels})
    return {"title": "デモ漫画", "format": req.format, "pages": pages}


@app.get("/job/{job_id}")
def job_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "ジョブが見つかりません（サーバーが再起動した可能性があります）")
    return {k: job[k] for k in ("id", "kind", "status", "progress", "message", "result", "error")}


def build_prompt(req: PanelReq) -> str:
    defs = {str(c.get("name")): c for c in req.character_defs}
    parts = []
    scene = req.prompt.strip()
    appear = []
    genders = []
    for name in req.characters:
        c = defs.get(name)
        if c:
            if c.get("gender_tag"):
                genders.append(c["gender_tag"])
            if c.get("look_tags"):
                appear.append(c["look_tags"])
    # 人数タグが scene に無ければ追加
    if genders and not re.search(r"\b\d(girl|boy|other)s?\b", scene):
        parts.append(", ".join(dict.fromkeys(genders)))
    if scene:
        parts.append(scene)
    parts.extend(appear)
    if req.monochrome:
        parts.append(MONO_TAGS)
    if req.style_tags:
        parts.append(req.style_tags)
    parts.append(QUALITY)
    return ", ".join(p for p in parts if p)


@app.post("/panel")
def panel(req: PanelReq):
    require_ready()
    w, h = nearest_bucket(req.width, req.height)
    seed = req.seed if req.seed >= 0 else random.randint(0, 2 ** 31 - 1)
    prompt = build_prompt(req)
    negative = BASE_NEG + (", color" if req.monochrome else ", monochrome, greyscale")
    if req.extra_negative:
        negative += ", " + req.extra_negative
    t0 = time.time()
    with GPU_LOCK:
        if MOCK:
            time.sleep(0.6)
            img = mock_panel(prompt, w, h, seed)
        else:
            if req.ref_id and req.ref_id not in REFS:
                raise HTTPException(409, "参考画像が見つかりません（再登録が必要です）")
            img = MODELS.generate(prompt, negative, w, h, seed, max(10, min(req.steps or STATE['default_steps'], 50)),
                                  req.cfg, req.ref_id, req.mode, req.strength)
    return {"image": image_to_b64(img, "JPEG", 90), "seed": seed, "width": w, "height": h,
            "prompt": prompt, "seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------- 起動
def load_models_bg():
    try:
        if MOCK:
            STATE["gpu"] = "MOCK"
            time.sleep(0.5)
        else:
            MODELS.load()
        STATE["load_message"] = "準備完了"
    except Exception as e:
        traceback.print_exc()
        STATE["load_error"] = str(e)
        STATE["load_message"] = "読み込み失敗"
    finally:
        STATE["loading"] = False
        log(STATE["load_message"])


def start_loading():
    threading.Thread(target=load_models_bg, daemon=True).start()


if __name__ == "__main__":
    import uvicorn
    start_loading()
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))
