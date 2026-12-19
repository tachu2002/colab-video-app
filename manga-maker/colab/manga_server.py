# -*- coding: utf-8 -*-
"""
漫画メーカー Colab サーバー (Google Colab L4 / T4 用)

- 参考画像の解析（Qwen3-VL）。枚数の制限なし。漫画を順に読んで話の流れもつかむ
- あらすじの自動作成（おまかせ／同じ話を別キャラで／続きを予想）
- あらすじ → ネーム（コマ割り・構図・セリフ）生成（Qwen3-VL）
- コマ画像の生成（SDXL アニメ系モデル + IP-Adapter Plus で画風を維持）
- 画風の学習（漫画のページからコマを自動で切り出して LoRA を作る。本人の Google ドライブに残し、次回は選んで読み出せる）
- すべての処理で進み具合と残り時間を返す

環境変数 MANGA_MOCK=1 で GPU なしの動作確認用モードになる。
"""
import base64
import io
import json
import math
import os
import random
import re
import threading
import time
import traceback
import uuid
from typing import Any, Callable, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image, ImageDraw, ImageFont

VERSION = "2.3.0"
MOCK = os.environ.get("MANGA_MOCK", "0") == "1"
MOCK_SPEED = float(os.environ.get("MANGA_MOCK_SPEED", "1"))  # モックの待ち時間の倍率
# 空欄なら GPU に合わせて自動選択（L4/A100: 8B、T4: 4B を4bit化）
LLM_ID = os.environ.get("MANGA_LLM_ID", "")
LLM_BIG = "Qwen/Qwen3-VL-8B-Instruct"
LLM_SMALL = "Qwen/Qwen3-VL-4B-Instruct"
# お話・ネーム・絵の指示を考える言語モデル（文章専用で、画像を読むモデルより大きい）。
# L4: Qwen3-14B（4bit）／T4: Qwen3-8B（4bit）。読めなければ画像を読むモデルで代わりに考える
PLANNER_ID = os.environ.get("MANGA_PLANNER_ID", "")
PLANNER_BIG = "unsloth/Qwen3-14B-bnb-4bit"
PLANNER_SMALL = "unsloth/Qwen3-8B-bnb-4bit"
VAE_FIX = "madebyollin/sdxl-vae-fp16-fix"
# もとの画像モデル。本人の希望で Illustrious XL だけを使う（絵柄の癖が少なく、学習した画風が出やすい）。
# quality は品質タグ
SD_MODELS = {
    "illustrious": {"id": "OnomaAIResearch/Illustrious-xl-early-release-v0", "name": "Illustrious XL 0.1",
                    "quality": "masterpiece, best quality, absurdres"},
}
SD_KEY = "illustrious"
SD_ID = os.environ.get("MANGA_SD_ID", SD_MODELS[SD_KEY]["id"])


def quality_tags() -> str:
    return SD_MODELS.get(SD_KEY, {}).get("quality", QUALITY)

IPA_REPO = "h94/IP-Adapter"
IPA_WEIGHT = "ip-adapter-plus_sdxl_vit-h.safetensors"

# SDXL で扱いやすい解像度（幅, 高さ）
SDXL_BUCKETS = [
    (1024, 1024), (1152, 896), (896, 1152), (1216, 832), (832, 1216),
    (1344, 768), (768, 1344), (1536, 640), (640, 1536),
]

BASE_NEG = (
    "lowres, bad anatomy, bad hands, text, speech bubble, letters, words, error, "
    "missing finger, extra digits, fewer digits, cropped, worst quality, low quality, "
    "low score, bad score, average score, signature, watermark, username, blurry, "
    "multiple views, panels, comic panel border, 3d, realistic"
)
QUALITY = "masterpiece, high score, great score, absurdres"
STYLE_WEIGHT = 1.0  # 画風タグの重み（強すぎると、あらすじの内容より画風の言葉が勝つ）
SCENE_WEIGHT = 1.15  # コマの内容（動作・物・場所）のタグの重み
COMP_WEIGHT = 1.3  # 構図（アップ・全身・あおりなど）のタグの重み
MONO_TAGS = "monochrome, greyscale, manga, screentone, lineart, ink"

# 処理時間の目安（実測で置き換わる）。large = L4 など、small = T4 など
SPEED = {
    "large": {"tok": 22.0, "img_read": 1.2, "sd_step": 0.42, "sd_over": 2.5, "enc": 0.06,
              "swap": 12.0, "lora_step": 1.15, "load_sd": 40.0, "load_ipa": 8.0, "load_llm": 50.0, "to_gpu": 12.0},
    "small": {"tok": 8.0, "img_read": 3.5, "sd_step": 1.25, "sd_over": 8.0, "enc": 0.2,
              "swap": 0.0, "lora_step": 2.6, "load_sd": 45.0, "load_ipa": 8.0, "load_llm": 80.0, "to_gpu": 4.0},
}
MOCK_SPEEDS = {"tok": 400.0, "img_read": 0.1, "sd_step": 0.03, "sd_over": 0.2, "enc": 0.01,
               "swap": 0.5, "lora_step": 0.01, "load_sd": 1.5, "load_ipa": 0.5, "load_llm": 1.5, "to_gpu": 0.5}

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
    "load_progress": 0.0,
    "load_eta": None,
    "gpu": None,
    "profile": None,  # "large"（L4など）/ "small"（T4など）
    "default_steps": 28,
    "started_at": time.time(),
}
JOBS: Dict[str, Dict[str, Any]] = {}
# ref_id -> {"jpegs": [bytes], "names": [str], "embeds": tensor|None, "feats": tensor|None}
REFS: Dict[str, Dict[str, Any]] = {}
GPU_LOCK = threading.Lock()
QUEUE: List[str] = []  # 順番待ちのジョブID


def sp(key: str) -> float:
    """処理時間の目安を返す。"""
    if MOCK:
        return MOCK_SPEEDS[key] * MOCK_SPEED
    return SPEED[STATE.get("profile") or "small"][key]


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


# ---------------------------------------------------------------- 進み具合と残り時間
TRACKERS: "set[Tracker]" = set()
TRACKERS_LOCK = threading.Lock()


class Tracker:
    """段階ごとの予想秒数をもとに、全体の進み具合（0〜1）と残り秒数を出す。

    段階の中で細かい進み具合が分かるとき（トークン数・ステップ数）は update() で伝える。
    分からない段階（モデルの読み込みなど）は timed=True にすると、時間の経過で少しずつ進める。
    実際にかかった時間で目安を補正するので、使うほど残り時間が正確になる。
    """

    def __init__(self, emit: Callable[[float, Optional[float], str], None]):
        self.emit = emit
        self.stages: List[Dict[str, Any]] = []
        self.i = -1
        self.frac = 0.0
        self.t0 = time.time()
        self.stage_t0 = time.time()
        self.msg = ""
        self.closed = False
        with TRACKERS_LOCK:
            TRACKERS.add(self)

    def add(self, key: str, prior: float, timed: bool = False):
        self.stages.append({"key": key, "prior": max(0.05, float(prior)), "timed": timed})
        return self

    def set_prior(self, key: str, prior: float):
        for s in self.stages:
            if s["key"] == key:
                s["prior"] = max(0.05, float(prior))

    def remove(self, key: str):
        idx = [n for n, s in enumerate(self.stages) if s["key"] == key]
        for n in reversed(idx):
            if n > self.i:
                self.stages.pop(n)

    def stage(self, key: str, msg: Optional[str] = None):
        for n, s in enumerate(self.stages):
            if s["key"] == key and n >= self.i:
                self.i = n
                break
        self.frac = 0.0
        self.stage_t0 = time.time()
        if msg is not None:
            self.msg = msg
        self._emit()

    def update(self, frac: float, msg: Optional[str] = None):
        self.frac = min(1.0, max(0.0, float(frac)))
        if msg is not None:
            self.msg = msg
        self._emit()

    def tick(self):
        if self.closed or self.i < 0 or self.i >= len(self.stages):
            return
        s = self.stages[self.i]
        if s["timed"]:
            self.frac = min(0.95, (time.time() - self.stage_t0) / s["prior"])
        self._emit()

    def close(self, msg: Optional[str] = None):
        self.closed = True
        with TRACKERS_LOCK:
            TRACKERS.discard(self)
        self.emit(1.0, 0.0, msg if msg is not None else self.msg)

    def numbers(self):
        total = sum(s["prior"] for s in self.stages) or 1.0
        done = sum(s["prior"] for s in self.stages[:max(self.i, 0)])
        if 0 <= self.i < len(self.stages):
            done += self.stages[self.i]["prior"] * self.frac
        elapsed = time.time() - self.t0
        ratio = 1.0
        if done > 0.5 and elapsed > 3:
            ratio = min(5.0, max(0.2, elapsed / done))
        eta = max(0.0, (total - done) * ratio)
        return min(0.999, done / total), eta

    def _emit(self):
        if self.closed:
            return
        p, eta = self.numbers()
        try:
            self.emit(p, eta, self.msg)
        except Exception:
            pass


def _ticker():
    while True:
        time.sleep(1.0)
        with TRACKERS_LOCK:
            items = list(TRACKERS)
        for t in items:
            try:
                t.tick()
            except Exception:
                pass


threading.Thread(target=_ticker, daemon=True).start()


class TokenCounter:
    """言語モデルが書いたトークン数を数える（generate の streamer として使う）。"""

    def __init__(self, cb: Optional[Callable[[int], None]]):
        self.cb = cb
        self.n = 0
        self.first = True

    def put(self, value):
        if self.first:  # 最初はプロンプト
            self.first = False
            return
        try:
            self.n += int(value.numel())
        except Exception:
            self.n += 1
        if self.cb:
            self.cb(self.n)

    def end(self):
        pass


def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def to_jpeg_bytes(img: Image.Image, max_side: int = 1280, quality: int = 88) -> bytes:
    img = img.convert("RGB")
    w, h = img.size
    s = max_side / max(w, h)
    if s < 1:
        img = img.resize((int(w * s), int(h * s)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def b64_to_bytes(data: str) -> bytes:
    if "," in data[:100]:
        data = data.split(",", 1)[1]
    raw = base64.b64decode(data)
    # 大きすぎる画像はここで縮めておく（メモリ節約）
    if len(raw) > 1_500_000:
        raw = to_jpeg_bytes(Image.open(io.BytesIO(raw)), max_side=1600)
    return raw


_PAGE_CACHE: Dict[tuple, Image.Image] = {}


def ref_image(rid: str, idx: int) -> Image.Image:
    key = (rid, idx)
    im = _PAGE_CACHE.get(key)
    if im is None:
        im = Image.open(io.BytesIO(REFS[rid]["jpegs"][idx])).convert("RGB")
        if len(_PAGE_CACHE) >= 6:  # 直近の数ページだけ覚えておく（同じページから何枚も切るため）
            _PAGE_CACHE.pop(next(iter(_PAGE_CACHE)))
        _PAGE_CACHE[key] = im
    return im.copy()


def new_ref(jpegs: Optional[List[bytes]] = None, names: Optional[List[str]] = None) -> str:
    rid = uuid.uuid4().hex[:12]
    REFS[rid] = {"jpegs": list(jpegs or []), "names": list(names or []),
                 "embeds": None, "feats": None, "created": time.time()}
    return rid


# ---------------------------------------------------------------- ダウンロード（進み具合つき）
BAD_EXT = (".bin", ".onnx", ".ckpt", ".msgpack", ".pb", ".h5", ".pt", ".pth", ".md",
           ".png", ".jpg", ".jpeg", ".gif", ".webp", ".gitattributes", ".ot")


def hf_download_plan(only_sd: Optional[str] = None) -> List[Dict[str, Any]]:
    """読み込むモデルのファイル一覧と大きさ（まだ手元にない分）を調べる。"""
    from huggingface_hub import HfApi, try_to_load_from_cache
    api = HfApi()

    def siblings(repo):
        info = api.model_info(repo, files_metadata=True)
        return [(s.rfilename, int(s.size or 0)) for s in info.siblings]

    comps = ("unet/", "text_encoder/", "text_encoder_2/", "tokenizer/", "tokenizer_2/", "scheduler/")
    sd_pred = (lambda f: f == "model_index.json" or (
        f.startswith(comps) and not f.endswith(BAD_EXT) and ".fp16." not in f))
    if only_sd:
        wants = [(only_sd, sd_pred)]
    else:
        wants = [
        (SD_ID, sd_pred),
        (VAE_FIX, lambda f: f in ("config.json", "diffusion_pytorch_model.safetensors")),
        (IPA_REPO, lambda f: f in ("models/image_encoder/config.json",
                                   "models/image_encoder/model.safetensors",
                                   "sdxl_models/" + IPA_WEIGHT)),
        (LLM_ID, lambda f: "/" not in f and not f.endswith(BAD_EXT)),
        ]
        if PLANNER_ID:
            wants.append((PLANNER_ID, lambda f: "/" not in f and not f.endswith(BAD_EXT)))
    plan = []
    for repo, pred in wants:
        files = [(f, s) for f, s in siblings(repo) if pred(f)]
        missing = 0
        for f, s in files:
            hit = try_to_load_from_cache(repo, f)
            if not isinstance(hit, str):
                missing += s
        plan.append({"repo": repo, "files": [f for f, _ in files], "missing": missing})
    return plan


def hf_blob_bytes(repo: str) -> int:
    from huggingface_hub import constants
    d = os.path.join(constants.HF_HUB_CACHE, "models--" + repo.replace("/", "--"), "blobs")
    total = 0
    for root, _, files in os.walk(d):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def hf_download(plan: List[Dict[str, Any]], tr: "Tracker"):
    from huggingface_hub import snapshot_download
    missing = sum(p["missing"] for p in plan)
    if missing <= 0:
        return
    base = {p["repo"]: hf_blob_bytes(p["repo"]) for p in plan}
    done_flag = {"done": False}

    def watch():
        while not done_flag["done"]:
            got = sum(max(0, hf_blob_bytes(r) - b) for r, b in base.items())
            tr.update(min(0.99, got / missing),
                      f"モデルをダウンロード中（{got / 1e9:.1f} / {missing / 1e9:.1f}GB）")
            time.sleep(1.0)

    th = threading.Thread(target=watch, daemon=True)
    th.start()
    try:
        for p in plan:
            if p["missing"] > 0:
                snapshot_download(p["repo"], allow_patterns=p["files"], max_workers=8)
    finally:
        done_flag["done"] = True


# ---------------------------------------------------------------- モデル管理
class Models:
    """LLM と SDXL を GPU で扱う。L4 は入れ替え、T4 は小さいモデル＋省メモリ。"""

    def __init__(self):
        self.llm = None
        self.processor = None
        self.pipe = None
        self.compel = None
        self.on_gpu = None  # "llm" / "sd" / "both" / None
        self.profile = "large"
        self.adapters = set()  # 学習済みの LoRA
        self.planner = None  # お話・ネーム用の言語モデル（4bit、使うときに読み込む）
        self.ptok = None

    def load(self, tr: Tracker):
        global LLM_ID
        import torch
        tr.stage("gpu", "GPUを確認しています")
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
        global PLANNER_ID
        if not PLANNER_ID:
            PLANNER_ID = PLANNER_BIG if self.profile == "large" else PLANNER_SMALL
        for k in ("load_sd", "load_ipa", "load_llm", "to_gpu"):
            tr.set_prior(k, sp(k))
        log(f"GPU: {STATE['gpu']} / 構成: {self.profile} / 言語モデル: {LLM_ID}")

        tr.stage("plan", "ダウンロードするファイルを調べています")
        try:
            plan = hf_download_plan()
            missing = sum(p["missing"] for p in plan)
            tr.set_prior("dl", missing / 120e6 + 2)
            tr.stage("dl", f"モデルをダウンロード中（0 / {missing / 1e9:.1f}GB）")
            hf_download(plan, tr)
        except Exception as e:  # 調べられなくても、読み込み時に自動でダウンロードされる
            log(f"事前ダウンロードを省略: {e}")

        from transformers import AutoProcessor, CLIPVisionModelWithProjection, AutoModelForImageTextToText
        from diffusers import (StableDiffusionXLPipeline, EulerAncestralDiscreteScheduler,
                               AutoencoderKL)
        pipe = self.build_sd(SD_ID, tr)
        self.pipe = pipe

        tr.stage("load_llm", "言語モデルを読み込み中（" + LLM_ID.split("/")[-1] + "）")
        log(tr.msg)
        self.processor = AutoProcessor.from_pretrained(LLM_ID)
        if self.profile == "large":
            # CPU に置いておき、使うときだけ GPU に移す
            self.llm = AutoModelForImageTextToText.from_pretrained(
                LLM_ID, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
            tr.stage("to_gpu", "GPUに載せています")
            pipe.to("cuda")
            self.on_gpu = "sd"
        else:
            # T4：言語モデルは4bitで常にGPU、画像モデルは部品ごとにGPUへ出し入れ
            self._load_small_llm()
            tr.stage("to_gpu", "GPUに載せています")
            pipe.enable_model_cpu_offload()
            self.on_gpu = "both"
        self.llm.eval()
        self._make_compel()

    def build_sd(self, sd_id: str, tr: Tracker):
        import torch
        from transformers import CLIPVisionModelWithProjection
        from diffusers import StableDiffusionXLPipeline, EulerAncestralDiscreteScheduler, AutoencoderKL
        tr.stage("load_sd", "画像モデルを読み込み中（" + sd_id.split("/")[-1] + "）")
        log(tr.msg)
        image_encoder = CLIPVisionModelWithProjection.from_pretrained(
            IPA_REPO, subfolder="models/image_encoder", torch_dtype=torch.float16
        )
        # fp16 でも黒画像にならない VAE（メモリも節約できる）
        vae = AutoencoderKL.from_pretrained(VAE_FIX, torch_dtype=torch.float16)
        pipe = StableDiffusionXLPipeline.from_pretrained(
            sd_id, torch_dtype=torch.float16, use_safetensors=True, vae=vae,
            image_encoder=image_encoder, add_watermarker=False,
        )
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
        tr.stage("load_ipa", "画風参照モデルを読み込み中（IP-Adapter）")
        log(tr.msg)
        pipe.load_ip_adapter(IPA_REPO, subfolder="sdxl_models", weight_name=IPA_WEIGHT)
        pipe.set_progress_bar_config(disable=True)
        try:
            pipe.enable_vae_slicing()
            pipe.enable_vae_tiling()
        except Exception:
            pass
        return pipe

    def _place_sd(self):
        if self.profile == "large":
            if self.llm is not None and self.on_gpu == "llm":
                self.llm.to("cpu")
                self._empty()
            self.pipe.to("cuda")
            self.on_gpu = "sd"
        else:
            self.pipe.enable_model_cpu_offload()
            self.on_gpu = "both"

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

    def swap_cost(self, need: str) -> float:
        """GPUの載せ替えにかかる秒数の目安。"""
        if MOCK:
            return 0.0
        if self.profile != "large" or self.on_gpu == need:
            return 0.0
        return sp("swap")

    # ---------------- お話・ネーム用の言語モデル
    def drop_planner(self):
        if self.planner is not None:
            self.planner = None
            self._empty()

    def use_planner(self) -> bool:
        """文章だけの仕事を大きい言語モデルで行う準備。使えないときは False。"""
        if MOCK or not PLANNER_ID or STATE.get("planner_error"):
            return False
        if self.planner is not None:
            return True
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        if self.profile == "large":
            if self.on_gpu == "llm":  # 画像を読むモデルは CPU に戻す（画像モデルは後で必要なときに載せる）
                self.llm.to("cpu")
                self.on_gpu = None
        else:
            self.llm = None  # T4：4bit の画像を読むモデルを手放す（画像を読むときに読み直す）
        self._empty()
        try:
            log(f"お話・ネーム用の言語モデルを読み込み中（{PLANNER_ID.split('/')[-1]}）")
            self.ptok = AutoTokenizer.from_pretrained(PLANNER_ID)
            dtype = torch.bfloat16 if self.profile == "large" else torch.float16
            self.planner = AutoModelForCausalLM.from_pretrained(
                PLANNER_ID, torch_dtype=dtype, device_map={"": 0}, low_cpu_mem_usage=True)
            if self.profile != "large":  # T4 は bfloat16 が苦手なので計算を float16 に
                for m in self.planner.modules():
                    if hasattr(m, "compute_dtype"):
                        m.compute_dtype = torch.float16
            self.planner.eval()
            STATE["planner"] = PLANNER_ID
            return True
        except Exception as e:
            log(f"お話・ネーム用の言語モデルを使えないので、画像を読むモデルで考えます: {e}")
            STATE["planner_error"] = str(e)[:200]
            self.planner = None
            self._empty()
            return False

    def _chat_planner(self, text: str, max_new_tokens: int, temperature: float,
                      on_tokens: Optional[Callable[[int], None]]) -> str:
        import torch
        msgs = [{"role": "user", "content": text}]
        try:
            prompt = self.ptok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=False)
        except TypeError:
            prompt = self.ptok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.ptok(prompt, return_tensors="pt").to("cuda")
        counter = TokenCounter(on_tokens)
        t0 = time.time()
        with torch.inference_mode():
            out = self.planner.generate(
                **inputs, max_new_tokens=max_new_tokens,
                do_sample=temperature > 0, temperature=max(temperature, 0.01),
                top_p=0.8, top_k=20, repetition_penalty=1.05, streamer=counter,
            )
        dt = time.time() - t0
        if counter.n > 60 and dt > 1:
            prof = SPEED[self.profile]
            prof["tok"] = 0.6 * prof["tok"] + 0.4 * (counter.n / dt)
        text_out = self.ptok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return re.sub(r"<think>.*?</think>", "", text_out, flags=re.S).strip()

    def use_llm(self):
        if not MOCK and self.planner is not None:
            # 画像を読むモデルを載せる場所を空ける（お話用のモデルは次に使うときに読み直す）
            self.drop_planner()
        if not MOCK and self.llm is None:
            self.reload_llm()
        if MOCK or self.profile != "large" or self.on_gpu == "llm":
            return
        self.pipe.to("cpu")
        self._empty()
        self.llm.to("cuda")
        self.on_gpu = "llm"

    def use_sd(self):
        if MOCK or self.profile != "large" or self.on_gpu == "sd":
            return
        self.llm.to("cpu")
        self._empty()
        self.pipe.to("cuda")
        self.on_gpu = "sd"

    # ---------------- LLM
    def chat(self, text: str, images: Optional[List[Image.Image]] = None,
             max_new_tokens: int = 1500, temperature: float = 0.7,
             on_tokens: Optional[Callable[[int], None]] = None, max_side: int = 896) -> str:
        import torch
        if not images and self.use_planner():
            return self._chat_planner(text, max_new_tokens, temperature, on_tokens)
        self.use_llm()
        content = []
        for im in images or []:
            content.append({"type": "image", "image": shrink(im, max_side)})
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
        counter = TokenCounter(on_tokens)
        t0 = time.time()
        with torch.inference_mode():
            out = self.llm.generate(
                **inputs, max_new_tokens=max_new_tokens,
                do_sample=temperature > 0, temperature=max(temperature, 0.01),
                top_p=0.9, repetition_penalty=1.05, streamer=counter,
            )
        dt = time.time() - t0
        if counter.n > 60 and dt > 1:  # 実際の速さで目安を直す
            prof = SPEED[self.profile]
            prof["tok"] = 0.6 * prof["tok"] + 0.4 * (counter.n / dt)
        trimmed = out[:, inputs["input_ids"].shape[1]:]
        text_out = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        return re.sub(r"<think>.*?</think>", "", text_out, flags=re.S).strip()

    def chat_json(self, text: str, images=None, max_new_tokens=1500, retries=2,
                  on_tokens=None, max_side: int = 896) -> Any:
        last = None
        for attempt in range(retries + 1):
            temp = 0.7 if attempt == 0 else 0.3
            raw = self.chat(text, images, max_new_tokens=max_new_tokens, temperature=temp,
                            on_tokens=on_tokens, max_side=max_side)
            try:
                return extract_json(raw)
            except Exception as e:
                last = e
                log(f"JSON解析失敗（{attempt + 1}回目）: {e}\n{raw[:400]}")
        raise RuntimeError(f"言語モデルの出力を読み取れませんでした: {last}")

    # ---------------- 参考画像の特徴（IP-Adapter）
    def _encode(self, images: List[Image.Image]):
        """画像エンコーダーの最後から2番目の層（IP-Adapter Plus が使う 257×1280）。"""
        import torch
        dev = self.pipe._execution_device
        enc = self.pipe.image_encoder
        pixel = self.pipe.feature_extractor(images, return_tensors="pt").pixel_values
        pixel = pixel.to(dev, dtype=enc.dtype)
        with torch.inference_mode():
            hs = enc(pixel, output_hidden_states=True).hidden_states[-2]
            un = enc(torch.zeros_like(pixel[:1]), output_hidden_states=True).hidden_states[-2]
        return hs, un

    def encode_ref(self, rid: str, on_progress: Optional[Callable[[float], None]] = None):
        """全画像を特徴にし、代表的で互いに違う数枚＋全体の平均で画風の手本を作る。"""
        import torch
        ref = REFS[rid]
        if ref.get("embeds") is not None:
            return
        n = len(ref["jpegs"])
        if n == 0:
            raise RuntimeError("参考画像がありません")
        self.use_sd()
        feats, hs_sum, uncond = [], None, None
        bs = 16
        for s in range(0, n, bs):
            imgs = [ref_image(rid, i) for i in range(s, min(n, s + bs))]
            hs, un = self._encode(imgs)
            uncond = un
            hsf = hs.float()
            f = hsf.mean(1)
            feats.append(torch.nn.functional.normalize(f, dim=-1).cpu())
            part = hsf.sum(0)
            hs_sum = part if hs_sum is None else hs_sum + part
            if on_progress:
                on_progress(min(n, s + bs) / n)
        feats_t = torch.cat(feats)
        ref["feats"] = feats_t
        if n <= 7:
            chosen = list(range(n))
            pos, _ = self._encode([ref_image(rid, i) for i in chosen])
        else:
            chosen = pick_typical(feats_t, 6)
            pos, _ = self._encode([ref_image(rid, i) for i in chosen])
            mean = (hs_sum / n).to(pos.dtype)[None]
            pos = torch.cat([pos, mean])
        neg = uncond.repeat(pos.shape[0], 1, 1)
        ref["embeds"] = torch.stack([neg, pos]).to("cpu", torch.float16)
        ref["chosen"] = chosen
        log(f"参考画像 {n}枚 → 手本 {len(chosen)}枚" + ("＋平均" if n > 7 else ""))

    def ref_embeds(self, rid: str, on_progress=None):
        import torch
        self.encode_ref(rid, on_progress)
        return [REFS[rid]["embeds"].to("cuda", torch.float16)]

    def set_ip_scale(self, mode: str, strength: float):
        """アプリの「効き具合」(0.3〜1.5) を IP-Adapter の強さに変える。
        画風の層には 1.0 を超える強さもかけられる。"""
        s = float(max(0.0, min(1.5, strength)))
        # 強くしすぎると参考画像の中身（人物の向きや場面）まで写り、あらすじどおりの絵にならない
        if mode == "style":  # InstantStyle：画風の層だけ（構図・キャラの形は写さない）
            scale = {"up": {"block_0": [0.0, min(1.6, s * 1.25), 0.0]}}
        elif mode == "style_layout":  # 画風＋描き込み（線の密度・トーンの貼り方も寄せる）
            scale = {"down": {"block_2": [0.0, min(1.2, s * 0.7)]},
                     "up": {"block_0": [0.0, min(1.6, s * 1.25), 0.0]}}
        else:  # "full"：画風＋キャラの見た目も写す
            scale = min(1.3, s * 1.0)
        self.pipe.set_ip_adapter_scale(scale)

    def generate(self, prompt: str, negative: str, width: int, height: int, seed: int,
                 steps: int, cfg: float, ref_id: Optional[str], mode: str, strength: float,
                 on_step: Optional[Callable[[int, int], None]] = None,
                 lora_id: Optional[str] = None, lora_scale: float = 1.0):
        import torch
        self.use_sd()
        self.apply_lora(lora_id, lora_scale)
        kwargs = dict(width=width, height=height, num_inference_steps=steps,
                      guidance_scale=cfg,
                      generator=torch.Generator("cpu").manual_seed(seed))
        if on_step:
            def cb(pipe, step, timestep, kw):
                on_step(step + 1, steps)
                return kw
            kwargs["callback_on_step_end"] = cb
        if ref_id and ref_id in REFS and strength > 0:
            kwargs["ip_adapter_image_embeds"] = self.ref_embeds(ref_id)
            if lora_id:
                # 学習した画風があるときは、画風はそちらに任せる。参考画像は軽く添えるだけにして、
                # 二重にかかって内容（あらすじ）が負けないようにする
                mode, strength = "style", strength * 0.45
            self.set_ip_scale(mode, strength)
        else:
            # 参考画像なし：IP-Adapter を無効化（白い画像を強さ0で与える）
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

    # ---------------- 画風の学習（LoRA）
    def _load_small_llm(self):
        import torch
        from transformers import AutoModelForImageTextToText, BitsAndBytesConfig
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float32, bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["visual", "lm_head"],
        )
        self.llm = AutoModelForImageTextToText.from_pretrained(
            LLM_ID, torch_dtype=torch.float32, quantization_config=qcfg,
            device_map={"": 0}, low_cpu_mem_usage=True)
        self.llm.eval()

    def reload_llm(self):
        """T4 で学習のために手放した言語モデルを読み直す。"""
        if MOCK or self.llm is not None:
            return
        log("言語モデルを読み直しています")
        self._load_small_llm()

    def image_feats(self, images: List[Image.Image]):
        """コマの似ている度合いを比べるための特徴（正規化済み）。"""
        import torch
        dev = self.pipe._execution_device
        enc = self.pipe.image_encoder
        pixel = self.pipe.feature_extractor(images, return_tensors="pt").pixel_values.to(dev, dtype=enc.dtype)
        with torch.inference_mode():
            e = enc(pixel).image_embeds.float()
        return torch.nn.functional.normalize(e, dim=-1).cpu()

    def load_lora_file(self, lid: str, path: str):
        d, f = os.path.split(path)
        self.pipe.load_lora_weights(d, weight_name=f, adapter_name=lid)
        self.adapters.add(lid)

    def apply_lora(self, lora_id: Optional[str], scale: float):
        if not self.adapters:
            return
        if lora_id and lora_id in self.adapters:
            self.pipe.enable_lora()
            self.pipe.set_adapters([lora_id], [float(scale)])
        else:
            self.pipe.disable_lora()

    def train_lora(self, lid: str, data: List[Dict[str, Any]], steps: int, tr: Tracker,
                   check_cancel: Callable[[], None], start_step: int = 0, init_path: Optional[str] = None,
                   ckpt_cb: Optional[Callable[[int, Dict[str, Any]], None]] = None, ckpt_every: int = 200):
        """切り出したコマで UNet に LoRA を学習させる。終わったらすぐ使える状態にする。"""
        import numpy as np
        import torch
        import torch.nn.functional as F
        from diffusers import DDPMScheduler
        from diffusers.models.attention_processor import AttnProcessor2_0
        from peft import LoraConfig
        pipe = self.pipe
        small = self.profile != "large"
        dev = torch.device("cuda")
        if small:
            # T4：4bitの言語モデルはCPUに移せないので一度手放し、部品の出し入れも止める
            self.llm = None
            self.planner = None
            pipe.remove_all_hooks()
            pipe.to("cpu")
            self._empty()
            pipe.vae.to(dev)
            pipe.text_encoder.to(dev)
            pipe.text_encoder_2.to(dev)
        else:
            self.drop_planner()  # L4：学習のあいだはお話用のモデルも手放す
            self.use_sd()
        unet, vae = pipe.unet, pipe.vae
        try:
            vae.disable_tiling()
        except Exception:
            pass

        # 1) 絵と説明を先に数値にしておく
        cached = []
        with torch.no_grad():
            for i, d in enumerate(data):
                bw, bh = d["bucket"]
                im = fit_crop(d["img"].convert("RGB"), bw, bh)
                x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 127.5 - 1.0)
                x = x.permute(2, 0, 1)[None].to(dev, vae.dtype)
                lat = vae.encode(x).latent_dist.sample() * vae.config.scaling_factor
                pe, _, pooled, _ = pipe.encode_prompt(d["caption"], device=dev, num_images_per_prompt=1,
                                                      do_classifier_free_guidance=False)
                w, h = d["size"]
                tids = torch.tensor([[h, w, 0, 0, bh, bw]], dtype=torch.float16)
                cached.append((lat.to("cpu", torch.float16), pe.to("cpu", torch.float16),
                               pooled.to("cpu", torch.float16), tids))
                if i % 4 == 0:
                    tr.update((i + 1) / len(data))
                    check_cancel()
        try:
            vae.enable_tiling()
        except Exception:
            pass
        if small:
            vae.to("cpu")
            pipe.text_encoder.to("cpu")
            pipe.text_encoder_2.to("cpu")
            unet.to(dev)
            self._empty()

        # 2) IP-Adapter を一時的に外して LoRA を付ける
        procs = unet.attn_processors
        hid = unet.encoder_hid_proj
        unet.encoder_hid_proj = None
        unet.set_attn_processor(AttnProcessor2_0())
        unet.requires_grad_(False)
        # 前に「画風を使わない」で描いていると LoRA 全体が切ってあり、新しい LoRA も学習されずに止まる
        try:
            unet.enable_adapters()
        except Exception:
            pass
        # 注意（何を描くか）の層に加えて、線やトーンの質感を担う層（ff）にも覚えさせる
        unet.add_adapter(LoraConfig(r=16, lora_alpha=16, init_lora_weights="gaussian",
                                    target_modules=["to_k", "to_q", "to_v", "to_out.0",
                                                    "ff.net.0.proj", "ff.net.2"]), adapter_name=lid)
        if init_path:  # 途中まで学習した状態から続ける
            from safetensors.torch import load_file
            from peft import set_peft_model_state_dict
            res = set_peft_model_state_dict(unet, load_file(init_path), adapter_name=lid)
            log(f"途中まで学習した状態を読み込みました（{start_step}/{steps}ステップ）"
                + (f"・読めなかった部分 {len(res.unexpected_keys)}" if getattr(res, "unexpected_keys", None) else ""))
        params = []
        for n, p in unet.named_parameters():
            if "lora_" in n and f".{lid}." in n:
                p.data = p.data.float()
                p.requires_grad_(True)
                params.append(p)
        sched = DDPMScheduler.from_config(pipe.scheduler.config)
        acp = sched.alphas_cumprod.to(dev)
        vpred = sched.config.prediction_type == "v_prediction"
        LR = 1.5e-4
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=1e-2)
        try:
            scaler = torch.amp.GradScaler("cuda")
        except Exception:
            scaler = torch.cuda.amp.GradScaler()
        unet.enable_gradient_checkpointing()
        unet.train()
        ok = False
        tr.stage("train", f"画風を学習しています（0/{steps}）")
        t0 = time.time()
        try:
            order: List[int] = []
            for st in range(start_step, steps):
                if not order:
                    order = list(range(len(cached)))
                    random.shuffle(order)
                lat, pe, pooled, tids = cached[order.pop()]
                lat, pe, pooled, tids = lat.to(dev), pe.to(dev), pooled.to(dev), tids.to(dev)
                noise = torch.randn_like(lat) + 0.03 * torch.randn(1, lat.shape[1], 1, 1, device=dev, dtype=lat.dtype)
                t = torch.randint(0, sched.config.num_train_timesteps, (1,), device=dev).long()
                noisy = sched.add_noise(lat, noise, t)
                target = sched.get_velocity(lat, noise, t) if vpred else noise
                for g in opt.param_groups:
                    # 最初はゆっくり上げ、終わりに向けて少し下げる（絵柄を安定させる）
                    g["lr"] = LR * min(1.0, (st - start_step + 1) / 50) * (0.35 + 0.65 * math.cos(math.pi / 2 * st / max(1, steps)))
                with torch.autocast("cuda", dtype=torch.float16):
                    pred = unet(noisy, t, encoder_hidden_states=pe,
                                added_cond_kwargs={"text_embeds": pooled, "time_ids": tids}).sample
                snr = acp[t] / (1 - acp[t])
                wgt = torch.clamp(snr, max=5.0) / (snr + 1 if vpred else snr)
                loss = F.mse_loss(pred.float(), target.float()) * wgt.mean()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if st % 5 == 4 or st == steps - 1:
                    tr.update((st + 1) / steps, f"画風を学習しています（{st + 1}/{steps}）")
                    check_cancel()
                if ckpt_cb and (st + 1) % ckpt_every == 0 and st + 1 < steps:
                    # 途中経過をドライブに残す（Colabが切れても、ここから続けられる）
                    try:
                        from peft.utils import get_peft_model_state_dict
                        sd = {k: v.detach().to("cpu", torch.float16).contiguous()
                              for k, v in get_peft_model_state_dict(unet, adapter_name=lid).items()}
                        ckpt_cb(st + 1, sd)
                    except Exception as e:
                        log(f"途中経過を残せませんでした（学習は続けます）: {e}")
                if st == start_step + 20:
                    per = (time.time() - t0) / 21
                    SPEED[self.profile]["lora_step"] = per
                    tr.set_prior("train", per * steps)
            ok = True
        finally:
            unet.eval()
            unet.disable_gradient_checkpointing()
            for p in params:
                p.requires_grad_(False)
                p.data = p.data.half()
            unet.set_attn_processor(procs)
            unet.encoder_hid_proj = hid
            del opt, cached
            if not ok:
                try:
                    unet.delete_adapters(lid)
                except Exception:
                    pass
            if small:
                pipe.enable_model_cpu_offload()
            self._empty()
        self.adapters.add(lid)
        # 3) まず Colab の中に保存（このあとドライブにも写す）
        try:
            from peft.utils import get_peft_model_state_dict
            from diffusers.utils import convert_state_dict_to_diffusers
            from diffusers import StableDiffusionXLPipeline
            sd = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet, adapter_name=lid))
            sd = {k: v.detach().to("cpu").contiguous() for k, v in sd.items()}
            os.makedirs(LORA_DIR, exist_ok=True)
            try:
                StableDiffusionXLPipeline.save_lora_weights(LORA_DIR, unet_lora_layers=sd,
                                                            weight_name=f"{lid}.safetensors", safe_serialization=True)
            except Exception as e:
                # 保存の関数が使えないときは、同じ形（unet. を頭に付けた名前）で直接書く
                log(f"LoRAの保存を別の方法でやり直します: {e}")
                from safetensors.torch import save_file
                save_file({("unet." + k if not k.startswith("unet.") else k): v for k, v in sd.items()},
                          os.path.join(LORA_DIR, f"{lid}.safetensors"))
        except Exception as e:
            log(f"LoRAファイルを保存できませんでした: {e}")
            traceback.print_exc()
            LORA_FILE_ERR[lid] = f"{type(e).__name__}: {str(e)[:160]}"
            mm_log(f"画風 {lid} のファイルを作れませんでした: {LORA_FILE_ERR[lid]}\n" +
                   "".join(traceback.format_exc().splitlines(True)[-12:]))
        log(f"LoRA {lid}: {steps}ステップ・{time.time() - t0:.0f}秒で学習")


def pick_typical(feats, k: int) -> List[int]:
    """全体の平均にいちばん近い（その作品らしい）画像を k 枚選ぶ。表紙・白紙・文字だけのページは外れる。"""
    import torch
    n = feats.shape[0]
    if n <= k:
        return list(range(n))
    center = torch.nn.functional.normalize(feats.mean(0), dim=-1)
    sim = feats @ center
    return [int(i) for i in torch.argsort(sim, descending=True)[:k]]


def pick_diverse(feats, k: int) -> List[int]:
    """代表的な1枚から始めて、互いにいちばん違う画像を順に選ぶ（表紙や白紙などの外れは除く）。"""
    import torch
    n = feats.shape[0]
    if n <= k:
        return list(range(n))
    center = torch.nn.functional.normalize(feats.mean(0), dim=-1)
    sim = feats @ center
    cand = torch.ones(n, dtype=torch.bool)
    if n >= 20:  # いちばん典型的でない1割は候補から外す
        cut = torch.quantile(sim, 0.10)
        cand = sim >= cut
    first = int(torch.where(cand, sim, torch.full_like(sim, -9)).argmax())
    chosen = [first]
    dist = 1 - feats @ feats[first]
    dist[~cand] = -1
    while len(chosen) < k:
        j = int(dist.argmax())
        if dist[j] <= 0:
            break
        chosen.append(j)
        dist = torch.minimum(dist, 1 - feats @ feats[j])
        dist[~cand] = -1
        dist[chosen] = -1
    return chosen


def pick_diverse_ids(rid: str, k: int) -> List[int]:
    """解析に使う画像を選ぶ。特徴がまだ無ければ均等に間引く。"""
    ref = REFS[rid]
    n = len(ref["jpegs"])
    if n <= k:
        return list(range(n))
    if ref.get("feats") is not None:
        return sorted(pick_diverse(ref["feats"], k))
    return [round(i * (n - 1) / (k - 1)) for i in range(k)]


MODELS = Models()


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
    job = {"id": jid, "kind": kind, "status": "queued", "progress": 0.0, "eta": None,
           "message": "順番待ち", "result": None, "error": None, "created": time.time(),
           "started": None, "finished": None}
    JOBS[jid] = job
    # 古いジョブを片付ける
    now = time.time()
    for k in [k for k, v in JOBS.items()
              if now - v["created"] > 6 * 3600
              or (v.get("delivered") and now - v["delivered"] > 120)]:
        JOBS.pop(k, None)
    return job


def job_tracker(job) -> Tracker:
    def emit(p, eta, msg):
        job["progress"] = p
        job["eta"] = eta
        if msg:
            job["message"] = msg
    return Tracker(emit)


def run_job(job, fn):
    QUEUE.append(job["id"])

    def worker():
        with GPU_LOCK:
            if job["id"] in QUEUE:
                QUEUE.remove(job["id"])
            if job["status"] == "cancelled":
                return
            job["status"] = "running"
            job["started"] = time.time()
            try:
                job["result"] = fn(job)
                job["status"] = "done"
                job["progress"] = 1.0
                job["eta"] = 0.0
                job["message"] = "完了"
            except Exception as e:
                traceback.print_exc()
                job["status"] = "error"
                job["error"] = str(e)
                STATE["last_error"] = {"at": time.time(), "kind": job.get("kind"), "message": str(e)[:500]}
                try:
                    mm_log(f"エラー（{job.get('kind')}・{job.get('message') or ''}）: {e}\n" +
                           "".join(traceback.format_exc().splitlines(True)[-15:]))
                except Exception:
                    pass
                job["message"] = "エラー"
            finally:
                job["finished"] = time.time()
                tr = job.pop("_tracker", None)
                if tr:
                    tr.closed = True
                    with TRACKERS_LOCK:
                        TRACKERS.discard(tr)
    threading.Thread(target=worker, daemon=True).start()


def mock_sleep(sec: float, tr: Optional[Tracker] = None, steps: int = 10):
    """モック用：時間をかけながら進み具合を動かす。"""
    sec = sec * MOCK_SPEED
    for i in range(steps):
        time.sleep(sec / steps)
        if tr:
            tr.update((i + 1) / steps)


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

STORY_CHUNK_PROMPT = """あなたは漫画の編集者です。ある漫画のページ画像を最初から順番に読んでいます。
添付は {start}〜{end} ページ目です（全{total}ページ）。日本の漫画なので、ページの中は右上から左下へ読みます。

# ここまでの読書メモ
{memo}

# やること
添付ページのコマ・絵・セリフを読み、上の読書メモに書き足して、新しい読書メモを日本語で書いてください。
- 【あらすじ】これまでの出来事を順番に。誰が何をして、どうなったか具体的に（固有名詞やセリフの要点も）。
- 【人物】名前（分からなければ見た目で呼ぶ）、立場、性格、口調、人物どうしの関係、見た目の特徴。
- 【演出】1ページのコマ数の目安、セリフの量、テンポ、大ゴマ・見開きの使い方、ギャグかシリアスか。
- 【気になる点】伏線や、まだ解決していないこと。
メモ全体で1200字以内。メモだけを出力してください。"""

STORY_FINAL_PROMPT = """次は、ある漫画を最初から最後まで読んだ読書メモです。

{memo}

このメモをもとに、次のJSONだけを出力してください（説明文は不要）：
{{
  "title_guess": "作品名（分からなければ内容に合う仮題）",
  "synopsis": "物語のあらすじ（日本語、300〜500字。起承転結が分かるように）",
  "characters": [{{"name": "人物名", "role": "立場・性格・口調", "look_ja": "見た目の特徴"}}],
  "ending": "最後の場面で物語がどうなっているか（日本語、1〜2文）",
  "open_threads": ["未解決の伏線や、続きが気になる点"],
  "direction": "演出の特徴（1ページのコマ数、セリフ量、テンポ、大ゴマの使い方、ジャンルの雰囲気など。日本語、2〜3文）",
  "panels_per_page": 1ページあたりの平均コマ数（数値）
}}"""

SYNOPSIS_PROMPT = """あなたは人気漫画の原作者です。{task}

# 画風
{style_ja}

# 登場人物
{chars}
{story_block}
# 長さ
{length}
{hint}
# 条件
- 話は起承転結がはっきりしていて、最後にきちんとオチがつくこと。
- 長さに合った量の出来事にすること（短い作品に詰め込みすぎない）。
- あらすじは {syn_len} 字程度の日本語で、場面の順番が分かるように書くこと。

次のJSONだけを出力してください：
{{
  "title": "タイトル（日本語）",
  "synopsis": "あらすじ",
  "characters": [
    {{"name": "人物名", "role": "立場・性格・口調",
      "gender_tag": "1girl / 1boy / 1other のどれか",
      "look_ja": "見た目の説明（日本語）",
      "look_tags": "見た目を表す英語Danbooruタグをカンマ区切りで10〜20個（髪型・髪色・目・服装など）"}}
  ]
}}"""

SYNOPSIS_TASKS = {
    "auto": ("登場人物と画風に合う、新しいオリジナルの話を考えてください。"
             "読者が最後に「笑える」「ぐっとくる」「なるほど」と感じる話にすること。"
             "characters には話に出る人物を全員書くこと（上の人物はそのままの名前と見た目で使い、必要なら新しい人物を足す）。"),
    "recast": ("下の漫画と同じ筋書き（出来事の順番・山場・オチ）のまま、登場人物をまったく別のキャラクターに置き換えた話を作ってください。"
               "新しい人物は、名前・見た目・性格を元の人物と変え、画風に合うデザインにすること。"
               "人物が変わったことで生まれるセリフや反応の違いも楽しめるようにすること。"
               "characters には新しい人物を全員書くこと（元の人物は出さない）。"),
    "sequel": ("下の漫画の続きの話を予想して作ってください。"
               "最後の場面と未解決の点から自然につながり、人物の性格・口調・関係を保つこと。"
               "characters には続きに出る人物を全員書くこと（元の人物はそのままの名前と見た目で使い、必要なら新しい人物を足す）。"),
}

OUTLINE_PROMPT = """あなたはプロの漫画編集者です。次のあらすじから{fmt_desc}の漫画の構成を作ってください。

# あらすじ
{synopsis}

# 登場人物
{chars}
{direction}
# 条件
- {length_rule}{unit_rule}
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
{direction}
# 登場人物
{chars}

# これまでの流れ
{prev}

# この{unit}（{no}/{total}）
{summary}
コマ数：{n_panels}

# ルール
- コマは読む順に並べる。各コマに構図（ロング・アップ・あおりなど）と動きを具体的に。
- セリフは日本語で短く自然に（1つの吹き出しは25文字以内）。人物ごとの口調を守る。セリフがないコマがあってもよい。
- "shot_ja" には、そのコマに描くもの（誰が・何をしている・何を持っている・どこで・どんな表情・構図）を具体的に書く。あらすじの出来事がきちんと絵で分かるように。
- 構図は話の流れで選ぶ。場面の始まりは "long shot" で場所を見せる、会話は "bust" や "waist"、感情の山場は "close-up"、動きは "full body"。同じ構図を続けすぎない。
- "shot" は次のどれか：extreme close-up / close-up / bust / waist / full body / long shot / extreme long shot
- "angle" は次のどれか：eye level / from above / from below / from side / from behind / dutch angle / pov
- "cast" は写る人物ごとに、英語で "action"（何をしているか 例: running toward the camera, holding a letter）と "expression"（表情 例: teary eyes, angry, smiling）。人物がいないコマは空。
- "background"（場所を英語で 例: school rooftop, chain-link fence）、"time"（時間帯と天気 例: sunset, rain）、"props"（大事な物 例: umbrella, smartphone）も書く。
- "prompt" は shot_ja の内容を、画像生成用の英語Danbooruタグ 10〜25個に直したもの。順番は 人数（1girl, 2boys など）→ 動作・ポーズ（running, eating, hugging など）→ 持ち物・周りの物 → 場所・背景 → 時間帯・天気 → 表情 → 構図（close-up, cowboy shot, full body, from above など）。shot_ja に書いたことは全部タグにする。髪の色・服・画風・品質のタグは書かない。
- "size" は large / medium / small。見せ場は large。
- "kind" は speech（会話）/ thought（心の声）/ narration（ナレーション）/ shout（叫び）。
- "sfx" は擬音（ドン、ザワザワなど。無ければ空文字）。

次のJSONだけを出力してください：
{{
  "panels": [
    {{
      "size": "medium",
      "shot_ja": "構図と内容の説明（日本語）",
      "shot": "waist",
      "angle": "from side",
      "cast": [{{"name": "人物名", "action": "eating a sandwich, sitting at a desk", "expression": "smiling"}}],
      "background": "classroom, window",
      "time": "afternoon, sunlight",
      "props": "lunch box",
      "characters": ["登場する人物名"],
      "prompt": "2girls, sitting, desk, eating, holding sandwich, lunch box, classroom, window, afternoon, sunlight, smiling, open mouth, upper body, from side",
      "dialogue": [{{"speaker": "人物名", "kind": "speech", "text": "セリフ"}}],
      "sfx": ""
    }}
  ]
}}"""


TAGS_PROMPT = """次の漫画のコマを、画像生成AI（Danbooruタグで指示する）で描くための英語タグに直してください。

# 作品のあらすじ
{synopsis}

# 登場人物（髪や服などの見た目は別に指定するので、タグには書かない）
{chars}

# コマ（番号：内容 ／ 登場人物 ／ セリフ）
{items}

# ルール
- 1コマにつき英語のDanbooruタグを10〜25個、カンマ区切りで。
- 順番は 人数（1girl, 2boys, no humans など）→ 動作・ポーズ → 持ち物・周りの物 → 場所・背景 → 時間帯・天気 → 表情 → 構図（close-up, upper body, cowboy shot, full body, wide shot, from above, from below など）。
- 構図のタグは必ず1つ以上入れる。内容の説明に構図（アップ・全身・ロング・あおり・俯瞰など）があれば、それに合わせる。
- 内容に書いてあることは全部タグにする。セリフから分かる状況（泣いている、怒っている、走っているなど）も入れる。書いていないものは足さない。
- Danbooruに無いものは短い英語でよい（例: holding ramen bowl, train station platform）。
- 髪の色・服・画風・白黒・品質のタグは書かない。

次のJSONだけを出力してください（コマの番号順）：
{{"tags": ["1girl, running, holding bag, street, morning, panicking, full body", "..."]}}"""

_STYLE_WORDS = re.compile(r"^(masterpiece|best quality|high score|great score|absurdres|monochrome|greyscale|"
                          r"manga|screentone|lineart|ink|comic|sketch|traditional media|anime coloring)$")


def clean_tags(text: str) -> str:
    """英語タグだけ残す（日本語は画像AIが読めない）。重複・品質・白黒タグも除く。"""
    out = []
    for t in re.split(r"[,、\n]", text or ""):
        t = t.strip().strip(".").strip()
        if not t or re.search(r"[^\x00-\x7f]", t) or _STYLE_WORDS.match(t.lower()):
            continue
        if t.lower() not in (x.lower() for x in out):
            out.append(t)
    return ", ".join(out[:30])


def weak_tags(text: str) -> bool:
    raw = text or ""
    return bool(re.search(r"[^\x00-\x7f]", raw)) or len([t for t in clean_tags(raw).split(",") if t.strip()]) < 6


def mock_tags(shot_ja: str, n_chars: int) -> str:
    who = "no humans" if n_chars == 0 else ("1girl" if n_chars == 1 else f"{min(n_chars, 6)}girls")
    words = {"走": "running", "泣": "crying", "笑": "smiling", "食": "eating", "雨": "rain", "夜": "night",
             "学校": "school", "教室": "classroom", "海": "ocean", "空": "sky", "怒": "angry", "驚": "surprised"}
    extra = [v for k, v in words.items() if k in (shot_ja or "")]
    return ", ".join([who] + extra + ["standing", "outdoors", "day", "looking at viewer", "upper body"])


def retag_panels(panels: List[Dict[str, Any]], synopsis: str, chars: str,
                 on_tokens=None) -> List[str]:
    """コマの日本語の内容（shot_ja・セリフ）から、画像用の英語タグを作り直す。"""
    out: List[str] = []
    for i in range(0, len(panels), 8):
        chunk = panels[i:i + 8]
        if MOCK:
            out += [mock_tags(p.get("shot_ja", ""), len(p.get("characters") or [])) for p in chunk]
            continue
        items = []
        for k, p in enumerate(chunk, 1):
            dl = " ".join(f"{d.get('speaker', '')}「{d.get('text', '')}」" for d in (p.get("dialogue") or [])
                          if isinstance(d, dict))
            items.append(f"{k}：{p.get('shot_ja', '') or '（説明なし）'} ／ "
                         f"{'、'.join(p.get('characters') or []) or 'なし'} ／ {dl or 'なし'}")
        data = MODELS.chat_json(TAGS_PROMPT.format(synopsis=synopsis[:600] or "（なし）", chars=chars,
                                                   items="\n".join(items)),
                                max_new_tokens=110 * len(chunk) + 60, on_tokens=on_tokens)
        tags = data.get("tags") if isinstance(data, dict) else None
        tags = tags if isinstance(tags, list) else []
        for k, p in enumerate(chunk):
            t = clean_tags(str(tags[k])) if k < len(tags) else ""
            out.append(t or clean_tags(p.get("prompt", "")) or "scenery")
    return out


def chars_text(characters: List[Dict[str, Any]]) -> str:
    if not characters:
        return "（指定なし。あらすじから決めてよい）"
    lines = []
    for c in characters:
        desc = "、".join(x for x in [c.get("role", ""), c.get("look_ja", "")] if x)
        lines.append(f"- {c.get('name', '?')}：{desc}")
    return "\n".join(lines)


def story_text(story: Optional[Dict[str, Any]]) -> str:
    if not story:
        return ""
    parts = []
    if story.get("title_guess"):
        parts.append(f"作品：{story['title_guess']}")
    if story.get("synopsis"):
        parts.append(f"あらすじ：{story['synopsis']}")
    if story.get("ending"):
        parts.append(f"最後の場面：{story['ending']}")
    threads = story.get("open_threads") or []
    if threads:
        parts.append("未解決の点：" + " / ".join(str(t) for t in threads))
    chars = story.get("characters") or []
    if chars:
        parts.append("元の人物：" + " / ".join(
            f"{c.get('name', '?')}（{c.get('role', '')}）" for c in chars if isinstance(c, dict)))
    return "\n".join(parts)


def length_text(fmt: str, count: int) -> str:
    if count <= 0:
        return "長さはおまかせ（話に合う長さ）"
    return f"4コマ漫画 {count}本分" if fmt == "yonkoma" else f"{count}ページの漫画"


# ---------------------------------------------------------------- API モデル
class RefReq(BaseModel):
    images: List[str] = []
    names: List[str] = []


class AnalyzeReq(BaseModel):
    ref_id: Optional[str] = None
    images: List[str] = []  # 古いアプリ用（ref_id を使わない場合）
    notes: str = ""
    read_story: bool = False  # 漫画として順番に読み、話の流れもつかむ


class SynopsisReq(BaseModel):
    mode: str = "auto"  # auto（完全おまかせ）/ recast（同じ話を別キャラで）/ sequel（続きを予想）
    hint: str = ""
    format: str = "pages"
    count: int = 0  # 0 = おまかせ
    characters: List[Dict[str, Any]] = []
    style_ja: str = ""
    story: Optional[Dict[str, Any]] = None


class PlanReq(BaseModel):
    synopsis: str
    format: str = "pages"  # "yonkoma" / "pages"
    count: int = 10  # 4コマ本数 または ページ数（0 = おまかせ）
    characters: List[Dict[str, Any]] = []
    style_ja: str = ""
    direction: str = ""  # 読み込んだ漫画の演出の特徴（おまかせ時に使う）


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
    cfg: float = 6.0  # 高いほどプロンプト（あらすじの内容）どおりに描く。低いと参考画像・画風が勝つ
    mode: str = "style"  # style / style_layout / full
    strength: float = 0.8
    extra_negative: str = ""
    lora_id: Optional[str] = None  # 学習した画風
    lora_scale: float = 0.9


# ---------------------------------------------------------------- エンドポイント
def panel_seconds(steps: int = 0) -> float:
    steps = steps or STATE["default_steps"]
    return steps * sp("sd_step") + sp("sd_over")


@app.get("/health")
def health():
    running = [j for j in JOBS.values() if j["status"] == "running"]
    return {
        "ok": not STATE["loading"] and STATE["load_error"] is None,
        "loading": STATE["loading"],
        "message": STATE["load_message"],
        "error": STATE["load_error"],
        "progress": round(STATE["load_progress"], 4),
        "eta": None if STATE["load_eta"] is None else round(STATE["load_eta"], 1),
        "gpu": STATE["gpu"],
        "mock": MOCK,
        "version": VERSION,
        "llm": LLM_ID,
        "planner": (PLANNER_ID if not STATE.get("planner_error") else ""),
        "sd": SD_ID,
        "sd_key": SD_KEY,
        "sd_models": {k: v["name"] for k, v in SD_MODELS.items()},
        "profile": STATE["profile"],
        "default_steps": STATE["default_steps"],
        "busy": GPU_LOCK.locked(),
        "queue": len(QUEUE),
        "job": ({"kind": running[0]["kind"], "progress": round(running[0]["progress"], 3),
                 "message": running[0]["message"]} if running else None),
        "est": {"panel": round(panel_seconds(), 1), "tok": round(sp("tok"), 1)} if STATE["profile"] or MOCK else None,
        "uptime": round(time.time() - STATE["started_at"]),
        "loras": list(LORAS.keys()),
        "lora_saved": lora_saved_ids(),
        "last_error": STATE.get("last_error"),
        "lora_unfinished": work_list(),
        "drive": STATE.get("drive") or {},
    }


def require_ready():
    if STATE["loading"]:
        raise HTTPException(503, f"準備中です：{STATE['load_message']}")
    if STATE["load_error"]:
        raise HTTPException(500, f"モデルの読み込みに失敗しました：{STATE['load_error']}")


def require_lora(lid: Optional[str]):
    if lid and lid not in LORAS and not lora_saved_meta(lid):
        raise HTTPException(410, "学習した画風が見つかりません。ドライブから消したか、保存できなかった可能性があります。もう一度学習してください")


def require_ref(rid: Optional[str]):
    if not rid or rid not in REFS:
        raise HTTPException(409, "参考画像が見つかりません（再登録が必要です）")


@app.post("/refs")
def set_refs(req: RefReq):
    """参考画像をまとめて登録して ref_id を返す（古いアプリ用。枚数の制限なし）。"""
    require_ready()
    if not req.images:
        raise HTTPException(400, "画像がありません")
    rid = new_ref([b64_to_bytes(b) for b in req.images], req.names)
    return {"ref_id": rid, "count": len(REFS[rid]["jpegs"])}


@app.post("/refs/new")
def refs_new():
    """参考画像の入れ物を作る。画像は /refs/{ref_id}/add で少しずつ送る。"""
    require_ready()
    return {"ref_id": new_ref()}


@app.post("/refs/{ref_id}/add")
def refs_add(ref_id: str, req: RefReq):
    require_ref(ref_id)
    ref = REFS[ref_id]
    for i, b in enumerate(req.images):
        ref["jpegs"].append(b64_to_bytes(b))
        ref["names"].append(req.names[i] if i < len(req.names) else "")
    ref["embeds"] = None
    ref["feats"] = None
    return {"ref_id": ref_id, "count": len(ref["jpegs"])}


@app.get("/refs/{ref_id}")
def refs_info(ref_id: str):
    require_ref(ref_id)
    ref = REFS[ref_id]
    return {"ref_id": ref_id, "count": len(ref["jpegs"]), "encoded": ref.get("embeds") is not None}


def even_pick(n: int, k: int) -> List[int]:
    if n <= k:
        return list(range(n))
    return sorted(set(round(i * (n - 1) / (k - 1)) for i in range(k)))


@app.post("/analyze")
def analyze(req: AnalyzeReq):
    require_ready()
    if req.ref_id:
        require_ref(req.ref_id)
        rid = req.ref_id
    elif req.images:
        rid = new_ref([b64_to_bytes(b) for b in req.images])
    else:
        raise HTTPException(400, "参考画像がありません")
    n = len(REFS[rid]["jpegs"])
    if n == 0:
        raise HTTPException(400, "参考画像がありません")
    job = new_job("analyze")
    large = (STATE["profile"] == "large") and not MOCK
    read = req.read_story and n >= 2
    cap = 48 if (large or MOCK) else 24
    per = 4 if (large or MOCK) else 2
    story_ids = even_pick(n, cap) if read else []
    chunks = [story_ids[i:i + per] for i in range(0, len(story_ids), per)]
    swap = sp("swap") if large else 0.0

    def fn(job):
        tr = job_tracker(job)
        job["_tracker"] = tr
        encoded = REFS[rid].get("embeds") is not None
        tr.add("embed", 0.5 if encoded else MODELS.swap_cost("sd") + n * sp("enc") + 1)
        chunk_tok = 520.0
        for ci, ch in enumerate(chunks):
            tr.add(f"read{ci}", (swap if ci == 0 else 0) + len(ch) * sp("img_read") + chunk_tok / sp("tok"))
        if read:
            tr.add("story", 650 / sp("tok"))
        tr.add("style", (0 if read else swap) + 8 * sp("img_read") + 850 / sp("tok"))

        # 1) 全画像の特徴（画風の手本と、解析用の画像選び）
        tr.stage("embed", f"参考画像 {n}枚の特徴を調べています")
        if MOCK:
            mock_sleep(n * sp("enc") + 0.5, tr)
            REFS[rid]["embeds"] = "mock"
        else:
            MODELS.encode_ref(rid, lambda f: tr.update(f))

        # 2) 漫画として順番に読む
        story = None
        if read:
            memo = "（まだ何も読んでいません）"
            for ci, ch in enumerate(chunks):
                a, b = ch[0] + 1, ch[-1] + 1
                note = f"漫画を読んでいます（{a}〜{b}ページ目／{n}ページ）"
                if len(story_ids) < n:
                    note += f"・{len(story_ids)}ページを抜き出して読みます"
                tr.stage(f"read{ci}", note)
                if MOCK:
                    mock_sleep(len(ch) * sp("img_read") + chunk_tok / sp("tok"), tr)
                    memo = f"（デモ）{b}ページ目まで読んだメモ"
                else:
                    imgs = [ref_image(rid, i) for i in ch]
                    memo = MODELS.chat(
                        STORY_CHUNK_PROMPT.format(start=a, end=b, total=n, memo=memo), imgs,
                        max_new_tokens=1400, temperature=0.3, max_side=1024 if large else 896,
                        on_tokens=lambda k: tr.update(min(0.98, k / chunk_tok)))
            tr.stage("story", "話の流れをまとめています")
            if MOCK:
                mock_sleep(650 / sp("tok"), tr)
                story = {"title_guess": "デモ作品", "synopsis": "（デモ）少女が転校先で不思議な猫と出会い、町の秘密に近づいていく。",
                         "characters": [{"name": "ミナ", "role": "主人公。明るく突っ走る", "look_ja": "黒髪ボブの女の子"},
                                        {"name": "クロ", "role": "しゃべる黒猫。皮肉屋", "look_ja": "黒猫"}],
                         "ending": "ミナが古い地図を見つけたところで終わる。",
                         "open_threads": ["地図の印は何か", "クロの正体"],
                         "direction": "1ページ5コマ前後。会話多めのテンポのよいコメディ。", "panels_per_page": 5}
            else:
                story = MODELS.chat_json(STORY_FINAL_PROMPT.format(memo=memo), max_new_tokens=1600,
                                         on_tokens=lambda k: tr.update(min(0.98, k / 650)))
                story["memo"] = memo

        # 3) 画風と人物の設定書
        tr.stage("style", "画風と登場人物を観察しています")
        if MOCK:
            mock_sleep(850 / sp("tok"), tr)
            res = {"monochrome": True, "style_ja": "（デモ）太めの線とトーンの白黒漫画。",
                   "style_tags": "thick lineart, screentone, clean lines",
                   "characters": [{"name": "ミナ" if story else "人物A", "gender_tag": "1girl",
                                   "look_ja": "黒髪ボブの女の子", "look_tags": "black hair, bob cut"}]}
        else:
            ids = pick_diverse_ids(rid, 8)
            imgs = [ref_image(rid, i) for i in ids]
            notes = ""
            if req.notes.strip():
                notes += f"\nユーザーからの補足：{req.notes}\n"
            if story and story.get("characters"):
                names = "、".join(str(c.get("name")) for c in story["characters"] if isinstance(c, dict))
                notes += f"\nこの漫画の登場人物：{names}。画像に出てくる人物はこの名前で、見つかる人物は全員書くこと。\n"
            res = MODELS.chat_json(ANALYZE_PROMPT.format(n=len(imgs), notes=notes), imgs,
                                   max_new_tokens=1400,
                                   on_tokens=lambda k: tr.update(min(0.98, k / 850)))
        chars = [c for c in (res.get("characters") or []) if isinstance(c, dict)]
        if story:
            roles = {str(c.get("name")): c for c in story.get("characters") or [] if isinstance(c, dict)}
            for c in chars:
                s = roles.get(str(c.get("name")))
                if s and s.get("role"):
                    c["role"] = s["role"]
        res["characters"] = chars
        res["ref_id"] = rid
        res["count"] = n
        if story:
            res["story"] = story
        tr.close("完了")
        return res

    run_job(job, fn)
    return {"job_id": job["id"], "ref_id": rid}


def norm_char(c: Dict[str, Any]) -> Dict[str, Any]:
    g = str(c.get("gender_tag", "1other"))
    if g not in ("1girl", "1boy", "1other"):
        g = "1other"
    return {"name": str(c.get("name", "人物")).strip() or "人物", "role": str(c.get("role", "")),
            "gender_tag": g, "look_ja": str(c.get("look_ja", "")), "look_tags": str(c.get("look_tags", ""))}


@app.post("/synopsis")
def synopsis(req: SynopsisReq):
    require_ready()
    mode = req.mode if req.mode in SYNOPSIS_TASKS else "auto"
    if mode in ("recast", "sequel") and not req.story:
        raise HTTPException(400, "先に参考の漫画を「話も読む」で読み込んでください")
    job = new_job("synopsis")
    count = max(0, min(int(req.count), 40))
    if count <= 0:
        syn_len = 400
    elif req.format == "yonkoma":
        syn_len = max(150, min(1000, 90 * count))
    else:
        syn_len = max(200, min(1200, 60 * count))
    expect = syn_len * 1.2 + 120 * max(1, len(req.characters) or 2)

    def fn(job):
        tr = job_tracker(job)
        job["_tracker"] = tr
        tr.add("write", MODELS.swap_cost("llm") + expect / sp("tok"))
        label = {"auto": "お話を考えています", "recast": "別のキャラクターで話を作り直しています",
                 "sequel": "続きの話を考えています"}[mode]
        tr.stage("write", label)
        if MOCK:
            mock_sleep(expect / sp("tok"), tr)
            names = [c.get("name") for c in req.characters] or ["ミナ"]
            if mode == "recast":
                chars = [{"name": "ハル", "role": "元気な男の子", "gender_tag": "1boy",
                          "look_ja": "短い茶髪の男の子", "look_tags": "brown hair, short hair, school uniform"}]
                syn = "（デモ）同じ筋書きで、主人公を元気な男の子ハルに変えた話。転校初日に不思議な猫と出会い、町の秘密に近づく。"
            elif mode == "sequel":
                chars = [norm_char(c) for c in req.characters]
                syn = f"（デモ）続き：{names[0]}は古い地図の印をたどって旧校舎へ。そこでクロの正体を知る。"
            else:
                chars = [norm_char(c) for c in req.characters]
                syn = f"（デモ）{names[0]}が雨の日に拾った傘が、持ち主のところへ勝手に歩いていく。追いかけた先で小さな恋が始まる。"
            return {"title": "デモのお話", "synopsis": syn, "characters": chars, "mode": mode}
        hint = f"# 希望\n{req.hint.strip()}\n" if req.hint.strip() else ""
        story_block = ""
        if mode in ("recast", "sequel"):
            story_block = "\n# 元の漫画\n" + story_text(req.story) + "\n"
        data = MODELS.chat_json(SYNOPSIS_PROMPT.format(
            task=SYNOPSIS_TASKS[mode], style_ja=req.style_ja or "指定なし",
            chars=chars_text(req.characters), story_block=story_block,
            length=length_text(req.format, count), hint=hint, syn_len=syn_len),
            max_new_tokens=int(expect * 1.8) + 300,
            on_tokens=lambda k: tr.update(min(0.98, k / expect)))
        chars = [norm_char(c) for c in (data.get("characters") or []) if isinstance(c, dict)]
        tr.close("完了")
        return {"title": str(data.get("title", "")), "synopsis": str(data.get("synopsis", "")),
                "characters": chars, "mode": mode}

    run_job(job, fn)
    return {"job_id": job["id"]}


@app.post("/plan")
def plan(req: PlanReq):
    require_ready()
    if not req.synopsis.strip():
        raise HTTPException(400, "あらすじが空です")
    job = new_job("plan")
    yonkoma = req.format == "yonkoma"
    single = req.format == "single"  # 1ページ1コマ（ページ全体を使う大きな1枚絵）
    auto_len = int(req.count) <= 0
    n_units = 6 if auto_len else max(1, min(int(req.count), 40))
    unit = "本" if yonkoma else "ページ"
    page_unit = "4コマ" if yonkoma else "ページ"
    ppp = 4 if yonkoma else (1 if single else 5)

    def page_prior(n_panels: int) -> float:
        return (120 * n_panels + 40) / sp("tok") + 1.0

    def fn(job):
        tr = job_tracker(job)
        job["_tracker"] = tr
        out_tok = 60 + 45 * n_units
        tr.add("outline", MODELS.swap_cost("llm") + out_tok / sp("tok") + 1)
        for i in range(n_units):
            tr.add(f"p{i}", page_prior(ppp))
        chars = chars_text(req.characters)
        if MOCK:
            return mock_plan(req, yonkoma, n_units, tr, single)
        tr.stage("outline", "全体の構成を考えています")
        if auto_len:
            fmt_desc = "4コマ漫画" if yonkoma else "ストーリー"
            length_rule = ("全体の長さはあなたが話に合わせて決めてよい（4コマなら2〜8本）。" if yonkoma
                           else "全体の長さはあなたが話に合わせて決めてよい（4〜24ページ）。")
        else:
            fmt_desc = f"4コマ漫画{n_units}本" if yonkoma else (f"{n_units}ページ（1ページ1コマ）" if single else f"{n_units}ページ")
            length_rule = f"全{n_units}{page_unit if not yonkoma else unit}。"
        unit_rule = ("1本は必ず4コマ（起・承・転・結）。panels は必ず 4。" if yonkoma
                     else "1ページは必ず1コマ（ページ全体を使う大きな1枚絵）。panels は必ず 1。1ページで1つの場面がはっきり分かるように。" if single
                     else "1ページは3〜6コマ。見せ場のページはコマを少なく大きく。")
        direction = f"\n# 演出の方針（参考の漫画から）\n{req.direction.strip()}\n" if req.direction.strip() else ""
        outline = MODELS.chat_json(OUTLINE_PROMPT.format(
            fmt_desc=fmt_desc, synopsis=req.synopsis, chars=chars, direction=direction,
            length_rule=length_rule, unit_rule=unit_rule,
            unit=page_unit if not yonkoma else unit),
            max_new_tokens=300 + 120 * 40 if auto_len else 300 + 120 * n_units,
            on_tokens=lambda k: tr.update(min(0.98, k / out_tok)))
        units = [u for u in (outline.get("units") or []) if isinstance(u, dict)]
        if auto_len:
            total = max(1, min(len(units) or 4, 40))
        else:
            total = n_units
            # 数を合わせる
            for i in range(len(units), total):
                units.append({"no": i + 1, "summary": "（続き）", "panels": 4})
        units = units[:total]
        if not units:
            units = [{"no": 1, "summary": req.synopsis[:80], "panels": 4}]
        # 実際のコマ数で残り時間の目安を作り直す
        for i in range(n_units):
            tr.remove(f"p{i}")
        sizes = []
        for u in units:
            sizes.append(4 if yonkoma else 1 if single else max(1, min(int(u.get("panels") or 4), 7)))
        for i, s in enumerate(sizes):
            tr.add(f"q{i}", page_prior(s))
        title = outline.get("title") or "無題"
        pages = []
        prev_summaries: List[str] = []
        for i, u in enumerate(units):
            n_panels = sizes[i]
            tr.stage(f"q{i}", f"{i + 1}/{len(units)}{unit}目のネームを作っています")
            prev = "\n".join(prev_summaries[-4:]) or "（最初の" + page_unit + "）"
            expect = 120 * n_panels + 40
            data = MODELS.chat_json(PAGE_PROMPT.format(
                unit=page_unit, title=title, synopsis=req.synopsis,
                style_ja=req.style_ja or "指定なし", direction=direction, chars=chars, prev=prev,
                no=i + 1, total=len(units), summary=u.get("summary", ""), n_panels=n_panels),
                max_new_tokens=480 * n_panels + 200,
                on_tokens=lambda k: tr.update(min(0.98, k / expect)))
            panels = normalize_panels(data.get("panels") or [], n_panels if (yonkoma or single) else None)
            if single:
                for p in panels:
                    p["size"] = "large"
            # 英語タグが足りない・日本語が混じったコマは、内容の説明から作り直す
            weak = [p for p in panels if weak_tags(p["prompt"])]
            if weak:
                tr.update(0.98, f"{i + 1}{unit}目の絵の指示を整えています")
                for p, t in zip(weak, retag_panels(weak, req.synopsis, chars)):
                    p["prompt"] = t
            for p in panels:
                p["prompt"] = clean_tags(p["prompt"]) or "scenery"
                p["tag_src"] = p["shot_ja"]
            pages.append({"summary": u.get("summary", ""), "panels": panels})
            prev_summaries.append(f"{i + 1}{unit}目：{u.get('summary', '')}")
        tr.close("完了")
        return {"title": title, "format": req.format, "pages": pages}

    run_job(job, fn)
    return {"job_id": job["id"]}


SHOT_TAGS = {
    "extreme close-up": "extreme close-up, face focus", "close-up": "close-up, portrait",
    "bust": "upper body", "waist": "cowboy shot", "full body": "full body",
    "long shot": "wide shot, full body", "extreme long shot": "very wide shot, scenery",
}
ANGLE_TAGS = {"from above": "from above", "from below": "from below", "from side": "from side",
              "from behind": "from behind", "dutch angle": "dutch angle", "pov": "pov"}
COMPOSITION_TAGS = {t.strip() for v in list(SHOT_TAGS.values()) + list(ANGLE_TAGS.values()) for t in v.split(",")} | {
    "close-up", "portrait", "upper body", "cowboy shot", "full body", "wide shot", "very wide shot",
    "from above", "from below", "from side", "from behind", "dutch angle", "pov", "face focus", "profile"}


def merge_composition(p: Dict[str, Any]) -> str:
    """ネームの構図の項目（shot・angle・cast など）から絵の指示を組み立て、言語モデルのタグと合わせる。"""
    parts: List[str] = []
    cast = [c for c in (p.get("cast") or []) if isinstance(c, dict)]
    for c in cast:
        for key in ("action", "expression"):
            v = str(c.get(key, "")).strip()
            if v:
                parts.append(v)
    for key in ("props", "background", "time"):
        v = str(p.get(key, "") or "").strip()
        if v:
            parts.append(v)
    shot = str(p.get("shot", "") or "").strip().lower()
    angle = str(p.get("angle", "") or "").strip().lower()
    if shot in SHOT_TAGS:
        parts.append(SHOT_TAGS[shot])
    if angle in ANGLE_TAGS:
        parts.append(ANGLE_TAGS[angle])
    llm_tags = str(p.get("prompt", "") or "")
    if shot in SHOT_TAGS:  # 構図の項目を優先し、食い違う構図タグは外す
        llm_tags = ", ".join(t for t in llm_tags.split(",") if t.strip().lower() not in COMPOSITION_TAGS)
    return clean_tags(", ".join([llm_tags] + parts))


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
                    "prompt": merge_composition(p), "dialogue": dlg,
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


def mock_plan(req: PlanReq, yonkoma: bool, n_units: int, tr: Tracker, single: bool = False) -> Dict[str, Any]:
    sentences = [s for s in re.split(r"[。！？\n]", req.synopsis) if s.strip()] or ["話が始まる"]
    names = [c.get("name", "人物A") for c in req.characters] or ["人物A"]
    tr.stage("outline", "全体の構成を考えています")
    mock_sleep(0.6, tr)
    pages = []
    k = 0
    for i in range(n_units):
        tr.stage(f"p{i}", f"{i + 1}/{n_units}のネームを作っています")
        mock_sleep(0.3, tr, 3)
        n = 4 if yonkoma else 1 if single else [4, 5, 3, 6][i % 4]
        panels = []
        for j in range(n):
            s = sentences[k % len(sentences)]
            k += 1
            panels.append({
                "size": "large" if (not yonkoma and j == 0 and i % 2 == 0) else "medium",
                "shot_ja": f"{s}（デモの構図）", "characters": names[:1],
                "prompt": "1girl, upper body, classroom", "tag_src": f"{s}（デモの構図）",
                "dialogue": [{"speaker": names[0], "kind": ["speech", "thought", "shout", "narration"][j % 4],
                              "text": s[:24] or "……"}],
                "sfx": "ドン" if j == n - 1 else ""})
        pages.append({"summary": sentences[i % len(sentences)], "panels": panels})
    tr.close("完了")
    return {"title": "デモ漫画", "format": req.format, "pages": pages}


@app.get("/job/{job_id}")
def job_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "ジョブが見つかりません（サーバーが再起動した可能性があります）")
    out = {k: job[k] for k in ("id", "kind", "status", "progress", "eta", "message", "result", "error")}
    if job.get("partial") and job["status"] != "done":
        out["partial"] = job["partial"]
    if job["status"] == "done" and job["kind"] == "panel" and not job.get("delivered"):
        # 描いた絵はアプリに渡したら少し後に消す（Colab にも残さない）
        job["delivered"] = time.time()
        threading.Timer(120, lambda: JOBS.pop(job_id, None)).start()
    out["progress"] = round(out["progress"], 4)
    if out["eta"] is not None:
        out["eta"] = round(out["eta"], 1)
    if job["started"]:
        out["elapsed"] = round((job["finished"] or time.time()) - job["started"], 1)
    if job["status"] == "queued" and job["id"] in QUEUE:
        ahead = QUEUE.index(job["id"])
        out["queue"] = ahead
        out["message"] = "前の処理が終わるのを待っています" + (f"（あと{ahead}件）" if ahead else "")
    return out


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
    scene = clean_tags(scene)
    if genders and not re.search(r"\b\d\+?(girl|boy|other)s?\b", scene):
        parts.append(", ".join(dict.fromkeys(genders)))
    if scene:
        # コマの内容（何をしているか・何があるか・どこか）を前に置き、少し強める。構図のタグはさらに強める
        tags = [t.strip() for t in re.sub(r"[()]", "", scene).split(",") if t.strip()]
        comp = [t for t in tags if t.lower() in COMPOSITION_TAGS]
        rest = [t for t in tags if t.lower() not in COMPOSITION_TAGS]
        if MODELS.compel is not None:
            if rest:
                parts.append(f"({', '.join(rest)}){SCENE_WEIGHT}")
            if comp:
                parts.append(f"({', '.join(comp)}){COMP_WEIGHT}")
        else:
            parts.append(", ".join(rest + comp))
    parts.extend(appear)
    if req.lora_id:
        # 学習した画風を使うときは、学習したときの説明と同じ形にそろえる。
        # 画風の言葉や品質タグ（masterpiece など）を足すと、もとのモデルの絵柄に引き戻される
        parts.append("monochrome, greyscale" if req.monochrome else "color")
        return f"{LORA_TRIGGER}, " + ", ".join(p for p in parts if p)
    st = re.sub(r"[()]", "", (req.style_tags or "").strip().strip(","))
    if st:
        # 画風の言葉は内容のあとに置く（前に置いて強めると、内容より画風が勝ってしまう）
        parts.append(f"({st}){STYLE_WEIGHT}" if MODELS.compel is not None and STYLE_WEIGHT != 1.0 else st)
    if req.monochrome:
        parts.append(MONO_TAGS)
    parts.append(quality_tags())
    body = ", ".join(p for p in parts if p)
    return body


def panel_args(req: PanelReq):
    w, h = nearest_bucket(req.width, req.height)
    seed = req.seed if req.seed >= 0 else random.randint(0, 2 ** 31 - 1)
    prompt = build_prompt(req)
    negative = BASE_NEG + (", color" if req.monochrome else ", monochrome, greyscale")
    if req.extra_negative:
        negative += ", " + req.extra_negative
    steps = max(10, min(req.steps or STATE["default_steps"], 50))
    return w, h, seed, prompt, negative, steps


def draw_panel(req: PanelReq, tr: Optional[Tracker] = None) -> Dict[str, Any]:
    """GPU_LOCK を持った状態で呼ぶ。"""
    if req.lora_id and (req.lora_id not in LORAS or (not MOCK and req.lora_id not in MODELS.adapters)):
        if tr:
            tr.update(0, "ドライブから画風を読み出しています")
        ensure_lora(req.lora_id)
    w, h, seed, prompt, negative, steps = panel_args(req)
    use_ref = bool(req.ref_id and req.strength > 0)
    t0 = time.time()
    if tr:
        need_enc = use_ref and REFS.get(req.ref_id, {}).get("embeds") is None
        n = len(REFS[req.ref_id]["jpegs"]) if need_enc else 0
        tr.add("prep", MODELS.swap_cost("sd") + (n * sp("enc") + 1 if need_enc else 0.3))
        scale = (w * h) / (1024 * 1024)
        tr.add("gen", steps * sp("sd_step") * scale + sp("sd_over"))
        tr.stage("prep", "画風の手本を用意しています" if need_enc else "描く準備をしています")
    if MOCK:
        if tr:
            mock_sleep(0.3, tr, 2)
            tr.stage("gen", "描いています")
        for s in range(steps):
            time.sleep(sp("sd_step"))
            if tr:
                tr.update((s + 1) / steps * 0.95, f"描いています（{s + 1}/{steps}）")
        img = mock_panel(prompt, w, h, seed)
    else:
        if use_ref:
            MODELS.encode_ref(req.ref_id, (lambda f: tr.update(f)) if tr else None)
        if tr:
            tr.stage("gen", "描いています")
        marks = {"first": None, "last": None}

        def on_step(s, total):
            now = time.time()
            if marks["first"] is None:
                marks["first"] = now
            marks["last"] = now
            if tr:
                tr.update(s / total * 0.95, f"描いています（{s}/{total}）")

        img = MODELS.generate(prompt, negative, w, h, seed, steps, req.cfg,
                              req.ref_id if use_ref else None, req.mode, req.strength, on_step,
                              lora_id=req.lora_id, lora_scale=req.lora_scale)
        # 実際の速さで目安を直す
        try:
            prof = SPEED[STATE["profile"]]
            if marks["first"] and marks["last"] and steps > 2:
                per = (marks["last"] - marks["first"]) / (steps - 1) / ((w * h) / (1024 * 1024))
                prof["sd_step"] = 0.6 * prof["sd_step"] + 0.4 * per
                over = (time.time() - t0) - per * steps
                if over > 0:
                    prof["sd_over"] = 0.6 * prof["sd_over"] + 0.4 * over
        except Exception:
            pass
    return {"image": image_to_b64(img, "JPEG", 90), "seed": seed, "width": w, "height": h,
            "prompt": prompt, "seconds": round(time.time() - t0, 1)}


@app.post("/panel")
def panel(req: PanelReq):
    """1コマ描く（終わるまで待つ。古いアプリ用）。"""
    require_ready()
    if req.ref_id and req.strength > 0:
        require_ref(req.ref_id)
    require_lora(req.lora_id)
    with GPU_LOCK:
        return draw_panel(req)


class TagsReq(BaseModel):
    panels: List[Dict[str, Any]] = []  # shot_ja, characters, dialogue, prompt
    synopsis: str = ""
    characters: List[Dict[str, Any]] = []


@app.post("/tags")
def tags_job(req: TagsReq):
    """書き直したコマの説明（日本語）から、画像用の英語タグを作る。"""
    require_ready()
    if not req.panels:
        raise HTTPException(400, "コマがありません")
    job = new_job("tags")
    n = len(req.panels)

    def fn(job):
        tr = job_tracker(job)
        job["_tracker"] = tr
        expect = 80 * n
        tr.add("tags", MODELS.swap_cost("llm") + expect / sp("tok") + 1)
        tr.stage("tags", f"{n}コマの絵の指示を作っています")
        if MOCK:
            mock_sleep(0.3, tr, 2)
        tags = retag_panels(req.panels, req.synopsis, chars_text(req.characters),
                            on_tokens=lambda k: tr.update(min(0.98, k / expect)))
        tr.close("完了")
        return {"tags": tags}

    run_job(job, fn)
    return {"job_id": job["id"]}


@app.post("/panel_job")
def panel_job(req: PanelReq):
    """1コマ描く（ジョブとして受け付け、進み具合を /job/{id} で返す）。"""
    require_ready()
    if req.ref_id and req.strength > 0:
        require_ref(req.ref_id)
    require_lora(req.lora_id)
    job = new_job("panel")

    def fn(job):
        tr = job_tracker(job)
        job["_tracker"] = tr
        res = draw_panel(req, tr)
        tr.close("完了")
        return res

    run_job(job, fn)
    return {"job_id": job["id"], "estimate": round(panel_seconds(req.steps), 1)}


# ---------------------------------------------------------------- 画風の学習（LoRA）
# 読み込んだ漫画のページからコマを自動で切り出し、人物（顔・上半身・全身）と背景を選んで
# 説明を付け、その画風を SDXL に覚えさせる。学習したファイルは Colab の中だけに置く。
LORA_DIR = os.environ.get("MANGA_LORA_DIR", "/content/mm_lora")
# 学習した画風を残しておく Google ドライブのフォルダ（ノートブックが渡す）。本人のドライブだけに置き、共有はしない
LORA_DRIVE = os.environ.get("MANGA_LORA_DRIVE", "")
if not LORA_DRIVE and os.path.isdir("/content/drive/MyDrive"):
    # ノートブックが渡し忘れても、ドライブがつながっていれば同じ場所に残す
    LORA_DRIVE = "/content/drive/MyDrive/MangaMaker/lora"
# エラーの記録を書くドライブのフォルダ（MangaMaker）。アプリで消えてしまう文を後から読めるように
LOG_DIR = os.environ.get("MANGA_LOG_DIR", "") or (os.path.dirname(LORA_DRIVE) if LORA_DRIVE else "")
LOG_FILE = os.path.join(LOG_DIR, "manga_log.txt") if LOG_DIR else ""


def mm_log(text: str):
    """ドライブの MangaMaker/manga_log.txt に1件書き足す（日本時間つき）。書けなくても止めない。"""
    line = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(time.time() + 9 * 3600)) + " " + text.rstrip() + "\n"
    print("[記録] " + text.splitlines()[0] if text else "", flush=True)
    if not LOG_FILE:
        return
    try:
        if os.path.exists(LOG_FILE) and os.path.getsize(LOG_FILE) > 1_000_000:  # 大きくなりすぎたら後ろだけ残す
            with open(LOG_FILE, "r", encoding="utf-8", errors="ignore") as f:
                keep = f.read()[-200_000:]
            with open(LOG_FILE, "w", encoding="utf-8") as f:
                f.write(keep)
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
    except Exception as e:
        print(f"記録を書けませんでした: {e}", flush=True)


def drive_check() -> Dict[str, Any]:
    """保存先のドライブが使えるかを調べる（起動時と健康チェックで使う）。"""
    info = {"lora_drive": LORA_DRIVE, "drive_mounted": os.path.isdir("/content/drive/MyDrive"),
            "lora_dir_ok": False, "drive_error": ""}
    if not LORA_DRIVE:
        info["drive_error"] = "保存先（MANGA_LORA_DRIVE）が空です"
        return info
    try:
        os.makedirs(LORA_DRIVE, exist_ok=True)
        info["lora_dir_ok"] = os.path.isdir(LORA_DRIVE)
    except Exception as e:
        info["drive_error"] = f"{type(e).__name__}: {e}"
    return info
LORA_TRIGGER = "mmstyle"
LORAS: Dict[str, Dict[str, Any]] = {}  # lora_id -> 情報


class LoraReq(BaseModel):
    ref_id: str
    name: str = ""  # ドライブに残すときの名前
    steps: int = 0  # 0 = おまかせ
    max_samples: int = 0  # 学習に使う枚数の上限（0 = おまかせ：L4 160枚・T4 110枚。最大300枚）


class LoraLoadReq(BaseModel):
    lora_id: str


def lora_meta_path(lid: str) -> str:
    return os.path.join(LORA_DRIVE, f"{lid}.json")


def lora_saved_ids() -> List[str]:
    if not LORA_DRIVE or not os.path.isdir(LORA_DRIVE):
        return []
    try:
        return [f[:-5] for f in os.listdir(LORA_DRIVE)
                if f.endswith(".json") and os.path.exists(os.path.join(LORA_DRIVE, f[:-5] + ".safetensors"))]
    except Exception:
        return []


def lora_saved_meta(lid: str) -> Optional[Dict[str, Any]]:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", lid or ""):
        return None
    p = lora_meta_path(lid) if LORA_DRIVE else ""
    if not p or not os.path.exists(p) or not os.path.exists(p[:-5] + ".safetensors"):
        return None
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return None


LORA_SAVE_ERR: Dict[str, str] = {}  # 保存できなかった理由（画風ごと）
LORA_FILE_ERR: Dict[str, str] = {}  # Colab の中にファイルを作れなかった理由


def _copy_to_drive(src: str, dst: str):
    """ドライブ（FUSE）へ確実に書く。shutil.copyfile は Linux で sendfile を使い、
    ドライブでは失敗することがあるので、普通の読み書き＋fsync で写す。"""
    size = os.path.getsize(src)
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        while True:
            buf = fi.read(8 * 1024 * 1024)
            if not buf:
                break
            fo.write(buf)
        fo.flush()
        try:
            os.fsync(fo.fileno())
        except OSError:
            pass
    got = 0
    for _ in range(5):  # ドライブは大きさが少し遅れて見えることがある
        got = os.path.getsize(dst)
        if got == size:
            return
        time.sleep(1.0)
    if got == 0:
        raise OSError("ドライブに書いたファイルが空のままです")



def save_lora_to_drive(lid: str, meta: Dict[str, Any]) -> bool:
    """学習した画風をドライブに残す（次に Colab を起動したときも選んで使える）。
    できなかったときは理由を LORA_SAVE_ERR に残す。"""
    if not LORA_DRIVE:
        LORA_SAVE_ERR[lid] = "Googleドライブがつながっていません（ノートブックを最初から実行し、ドライブの許可を出してください）"
        return False
    drive_root = LORA_DRIVE.split("/MyDrive")[0] if "/MyDrive" in LORA_DRIVE else os.path.dirname(LORA_DRIVE)
    if not MOCK and drive_root.startswith("/content/drive") and not os.path.isdir("/content/drive/MyDrive"):
        LORA_SAVE_ERR[lid] = "Googleドライブの接続が切れています（Colabのドライブのマウントが外れた可能性があります）"
        mm_log(f"画風 {lid} の保存に失敗: {LORA_SAVE_ERR[lid]}")
        return False
    src = os.path.join(LORA_DIR, f"{lid}.safetensors")
    if not os.path.exists(src) or os.path.getsize(src) == 0:
        why = LORA_FILE_ERR.get(lid, "")
        LORA_SAVE_ERR[lid] = "学習した画風のファイルを作れませんでした" + (f"（{why}）" if why else "")
        mm_log(f"画風 {lid} の保存に失敗: {LORA_SAVE_ERR[lid]}（{src}）")
        return False
    last = None
    for attempt in range(3):  # ドライブは一時的に書けないことがあるので、少し待って何度か試す
        try:
            os.makedirs(LORA_DRIVE, exist_ok=True)
            dst = os.path.join(LORA_DRIVE, f"{lid}.safetensors")
            _copy_to_drive(src, dst)  # 名前の付け替え（rename）はせず、直接書く
            text = json.dumps(meta, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
            with open(lora_meta_path(lid), "w", encoding="utf-8") as f:
                f.write(text)
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError:
                    pass
            LORA_SAVE_ERR.pop(lid, None)
            log(f"ドライブに保存しました: {meta.get('name') or lid}（{os.path.getsize(src) / 1e6:.0f}MB）")
            mm_log(f"画風 {lid}（{meta.get('name') or ''}）をドライブに保存しました: {dst}（{os.path.getsize(src) / 1e6:.0f}MB）")
            return True
        except Exception as e:
            last = e
            log(f"ドライブへの保存に失敗（{attempt + 1}回目）: {type(e).__name__}: {e}")
            traceback.print_exc()
            time.sleep(3 * (attempt + 1))
    LORA_SAVE_ERR[lid] = f"ドライブに書き込めませんでした（{type(last).__name__}: {str(last)[:120]}）"
    mm_log(f"画風 {lid} の保存に失敗: {LORA_SAVE_ERR[lid]}\n保存先: {LORA_DRIVE}")
    return False


# ---------------- 学習の途中経過（Colabが切れても続きから学習できるように、ドライブに残す）
def lora_work_dir(lid: str) -> str:
    return os.path.join(LORA_DRIVE, "_work", lid) if LORA_DRIVE else ""


def _write_json_drive(path: str, obj: Any):
    text = json.dumps(obj, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass


def work_save_data(lid: str, data: List[Dict[str, Any]], state: Dict[str, Any], tr: Optional[Tracker] = None) -> bool:
    """学習に使う絵と説明、学習の設定をドライブに残す。"""
    wd = lora_work_dir(lid)
    if not wd:
        return False
    try:
        os.makedirs(wd, exist_ok=True)
        items = []
        for i, d in enumerate(data):
            fn = f"img_{i:03d}.jpg"
            buf = io.BytesIO()
            d["img"].convert("RGB").save(buf, "JPEG", quality=93)
            with open(os.path.join(wd, fn), "wb") as f:
                f.write(buf.getvalue())
            items.append({"file": fn, "size": list(d["size"]), "bucket": list(d["bucket"]), "caption": d["caption"]})
            if tr and i % 10 == 0:
                tr.update(min(0.95, (i + 1) / len(data)), f"続きから学習できるように、学習の材料をドライブに残しています（{i + 1}/{len(data)}）")
        _write_json_drive(os.path.join(wd, "data.json"), items)
        _write_json_drive(os.path.join(wd, "state.json"), state)
        mm_log(f"画風 {lid} の学習の材料をドライブに残しました（{len(items)}枚）")
        return True
    except Exception as e:
        mm_log(f"画風 {lid} の学習の材料をドライブに残せませんでした（学習は続けます）: {type(e).__name__}: {e}")
        return False


def work_checkpoint(lid: str, step: int, sd: Dict[str, Any], state: Dict[str, Any]):
    """学習の途中の状態（LoRAの重み）をドライブに残す。"""
    wd = lora_work_dir(lid)
    if not wd or not os.path.isdir(wd):
        return
    from safetensors.torch import save_file
    os.makedirs(LORA_DIR, exist_ok=True)
    tmp = os.path.join(LORA_DIR, f"{lid}.ckpt.safetensors")
    save_file(sd, tmp)
    _copy_to_drive(tmp, os.path.join(wd, "ckpt.safetensors"))
    state["step"] = int(step)
    state["updated"] = time.time()
    _write_json_drive(os.path.join(wd, "state.json"), state)
    log(f"途中経過をドライブに残しました（{step}/{state.get('steps')}ステップ）")


_WORK_CACHE: Dict[str, Any] = {"at": 0.0, "items": []}


def work_list(force: bool = False) -> List[Dict[str, Any]]:
    """途中で止まった学習の一覧（今動いている学習は除く）。"""
    if not force and time.time() - _WORK_CACHE["at"] < 10:
        return _WORK_CACHE["items"]
    out = []
    root = os.path.join(LORA_DRIVE, "_work") if LORA_DRIVE else ""
    running = {j.get("lora_id") for j in JOBS.values() if j["kind"] == "lora" and j["status"] in ("queued", "running")}
    try:
        for lid in sorted(os.listdir(root)) if root and os.path.isdir(root) else []:
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", lid) or lid in running:
                continue
            try:
                st = json.load(open(os.path.join(root, lid, "state.json"), encoding="utf-8"))
            except Exception:
                continue
            out.append({k: st.get(k) for k in ("id", "name", "step", "steps", "samples", "created", "base")})
    except Exception as e:
        log(f"途中の学習の一覧を読めませんでした: {e}")
    out.sort(key=lambda m: -float(m.get("created") or 0))
    _WORK_CACHE.update(at=time.time(), items=out)
    return out


def work_load(lid: str):
    wd = lora_work_dir(lid)
    st = json.load(open(os.path.join(wd, "state.json"), encoding="utf-8"))
    items = json.load(open(os.path.join(wd, "data.json"), encoding="utf-8"))
    data = []
    for it in items:
        img = Image.open(os.path.join(wd, it["file"])).convert("RGB")
        data.append({"img": img, "size": tuple(it["size"]), "bucket": tuple(it["bucket"]), "caption": it["caption"]})
    ck = os.path.join(wd, "ckpt.safetensors")
    return st, data, (ck if os.path.exists(ck) and int(st.get("step") or 0) > 0 else None)


def work_remove(lid: str):
    wd = lora_work_dir(lid)
    if wd and os.path.isdir(wd):
        import shutil
        shutil.rmtree(wd, ignore_errors=True)
    _WORK_CACHE["at"] = 0.0


def ensure_lora(lid: str):
    """まだ読み込んでいない画風をドライブから読み込む（GPU_LOCK を持った状態で呼ぶ）。"""
    if lid in LORAS and (MOCK or lid in MODELS.adapters):
        return
    local0 = os.path.join(LORA_DIR, f"{lid}.safetensors")
    if lid in LORAS and os.path.exists(local0):  # モデルを切り替えた後など：手元のファイルから付け直す
        MODELS.load_lora_file(lid, local0)
        return
    meta = lora_saved_meta(lid)
    if not meta:
        raise RuntimeError("学習した画風が見つかりません")
    if not MOCK:
        import shutil
        os.makedirs(LORA_DIR, exist_ok=True)
        local = os.path.join(LORA_DIR, f"{lid}.safetensors")
        if not os.path.exists(local):
            shutil.copyfile(os.path.join(LORA_DRIVE, f"{lid}.safetensors"), local)
        MODELS.load_lora_file(lid, local)
    LORAS[lid] = {k: v for k, v in meta.items() if k not in ("thumbs", "sample")}
    LORAS[lid]["file"] = os.path.join(LORA_DIR, f"{lid}.safetensors")
    log(f"ドライブから画風を読み込みました: {meta.get('name') or lid}")


LORA_CAPTION_PROMPT = """添付の{n}枚は、漫画のページから切り出したコマです（添付の順に番号1〜{n}）。
画風を学習させるための説明を付けます。1枚ずつ次の2つを答えてください。
- kind: いちばん大きく写っている人物の写り方。
  "face"＝顔のアップ、"upper"＝上半身・バストアップ、"full"＝全身かほぼ全身、
  "scene"＝人物がいないか小さい（背景・物・風景）、
  "text"＝文字や吹き出し・効果音がほとんど、白紙、目次や広告
- tags: 写っている内容を英語のDanbooruタグでカンマ区切り8〜15個。
  人数（1girl, 2boys など）、髪型・髪の色、体つき、服装、表情、ポーズ、アングル、背景。
  白黒かカラーかは書かない。線の太さなど画風そのものも書かない。吹き出しがあれば speech bubble を入れる。
出力はJSONのみ：{{"items": [{{"i": 1, "kind": "upper", "tags": "1girl, long hair, ..."}}]}}"""


# アニメ・漫画の顔を見つける小さな検出器（nagadomi/lbpcascade_animeface、MITライセンス）
ANIMEFACE_URL = "https://raw.githubusercontent.com/nagadomi/lbpcascade_animeface/master/lbpcascade_animeface.xml"
_FACE_DET: Any = None


def face_detector():
    global _FACE_DET
    if _FACE_DET is None:
        try:
            import cv2
            import tempfile
            import urllib.request
            path = os.path.join(tempfile.gettempdir(), "lbpcascade_animeface.xml")
            if not os.path.exists(path):
                urllib.request.urlretrieve(ANIMEFACE_URL, path + ".part")
                os.replace(path + ".part", path)
            det = cv2.CascadeClassifier(path)
            if det.empty():
                raise RuntimeError("検出器のファイルを読めません")
            _FACE_DET = det
        except Exception as e:
            log(f"顔の検出器を使えないので、コマ全体だけで学習します: {e}")
            _FACE_DET = False
    return _FACE_DET or None


def find_faces(img: Image.Image) -> List[tuple]:
    """ページの中の顔の枠（元画像の座標）を返す。"""
    det = face_detector()
    if det is None:
        return []
    import cv2
    import numpy as np
    W, H = img.size
    s = min(1.0, 1400 / max(W, H))
    g = img.convert("L")
    if s < 1:
        g = g.resize((max(1, int(W * s)), max(1, int(H * s))), Image.BILINEAR)
    a = cv2.equalizeHist(np.asarray(g, dtype=np.uint8))
    m = max(24, int(min(a.shape) * 0.04))
    m = max(20, int(min(a.shape) * 0.03))
    found = det.detectMultiScale(a, scaleFactor=1.05, minNeighbors=3, minSize=(m, m))
    return [(x / s, y / s, (x + w) / s, (y + h) / s) for (x, y, w, h) in (found if len(found) else [])]


def _clip_box(box, lim):
    x0, y0, x1, y1 = box
    L0, T0, R0, B0 = lim
    return (max(L0, x0), max(T0, y0), min(R0, x1), min(B0, y1))


def face_boxes(page: Image.Image, panels: List[tuple]) -> List[tuple]:
    """顔のまわり（髪・首まで）と、顔から下の上半身の枠を作る。コマからはみ出さないようにする。
    返り値は (種類の見込み, 枠) のリスト。"""
    W, H = page.size
    out = []
    for f in find_faces(page):
        x0, y0, x1, y1 = f
        fw = x1 - x0
        if fw < 44:  # 小さすぎる顔は学習に使えない
            continue
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        lim = next((p for p in panels if p[0] <= cx <= p[2] and p[1] <= cy <= p[3]), (0, 0, W, H))
        # 顔のアップ：顔の幅の約2.3倍の正方形（少し下寄せ）
        side = fw * 2.3
        fb = _clip_box((cx - side / 2, cy - side * 0.45, cx + side / 2, cy + side * 0.55), lim)
        if min(fb[2] - fb[0], fb[3] - fb[1]) >= 110:
            out.append(("face", tuple(int(v) for v in fb)))
        # 上半身：顔の幅の約4.2倍×5.5倍（コマが十分大きいときだけ）
        ub = _clip_box((cx - fw * 2.1, y0 - fw * 0.7, cx + fw * 2.1, y0 + fw * 4.8), lim)
        ua = (ub[2] - ub[0]) * (ub[3] - ub[1])
        la = (lim[2] - lim[0]) * (lim[3] - lim[1])
        if ub[3] - ub[1] > fw * 3.2 and ua < la * 0.6:
            out.append(("upper", tuple(int(v) for v in ub)))
    return out


def find_panels(img: Image.Image) -> List[tuple]:
    """ページの白い余白（コマの間）で縦横に切り分けて、コマの枠を返す（元画像の座標）。"""
    import numpy as np
    W, H = img.size
    s = min(1.0, 1000 / max(W, H))
    g = img.convert("L")
    if s < 1:
        g = g.resize((max(1, int(W * s)), max(1, int(H * s))), Image.BILINEAR)
    a = np.asarray(g, dtype=np.uint8)
    ink = a < 215
    h, w = ink.shape
    out = []

    def gaps(sub, axis, min_gap):
        """ほぼ白い行（列）が min_gap 以上続く所の真ん中を返す（端は除く）。
        絵がはみ出して一部だけ黒い行も、黒い部分の幅が狭ければ余白とみなす。"""
        line = sub if axis == 0 else sub.T
        n, m = line.shape
        frac = line.mean(1)
        has = line.any(1)
        first = np.where(has, np.argmax(line, 1), 0)
        last = np.where(has, m - 1 - np.argmax(line[:, ::-1], 1), 0)
        span = np.where(has, last - first + 1, 0)
        blank = (frac < 0.012) | (span < 0.15 * m)
        cuts, i = [], 0
        while i < n:
            if blank[i]:
                j = i
                while j < n and blank[j]:
                    j += 1
                if i > 0 and j < n and j - i >= min_gap:
                    cuts.append((i + j) // 2)
                i = j
            else:
                i += 1
        return cuts

    def cut(x0, y0, x1, y1, depth):
        sub = ink[y0:y1, x0:x1]
        if sub.size == 0:
            return
        rows = np.where(sub.mean(1) > 0.012)[0]
        cols = np.where(sub.mean(0) > 0.012)[0]
        if len(rows) == 0 or len(cols) == 0:
            return
        y0, y1 = y0 + int(rows[0]), y0 + int(rows[-1]) + 1
        x0, x1 = x0 + int(cols[0]), x0 + int(cols[-1]) + 1
        sub = ink[y0:y1, x0:x1]
        min_gap = max(3, int(0.006 * max(h, w)))
        if depth < 8:
            ys = gaps(sub, 0, min_gap)
            if ys:
                edges = [0] + ys + [y1 - y0]
                for a0, a1 in zip(edges, edges[1:]):
                    cut(x0, y0 + a0, x1, y0 + a1, depth + 1)
                return
            xs = gaps(sub, 1, min_gap)
            if xs:
                edges = [0] + xs + [x1 - x0]
                for a0, a1 in zip(edges, edges[1:]):
                    cut(x0 + a0, y0, x0 + a1, y1, depth + 1)
                return
        out.append((x0, y0, x1, y1))

    cut(0, 0, w, h, 0)
    page_area = float(w * h)
    boxes = []
    for (x0, y0, x1, y1) in out:
        bw, bh = x1 - x0, y1 - y0
        if bw * bh < page_area * 0.025 or min(bw, bh) < 60 or max(bw / bh, bh / bw) > 4.0:
            continue
        # 枠線が入らないよう少し内側を使う
        mx, my = int(bw * 0.015) + 1, int(bh * 0.015) + 1
        boxes.append((int((x0 + mx) / s), int((y0 + my) / s), int((x1 - mx) / s), int((y1 - my) / s)))
    if not boxes:  # コマに分けられない（1枚絵など）はページ全体
        boxes = [(0, 0, W, H)]
    return boxes


def is_mono(img: Image.Image) -> bool:
    import numpy as np
    hsv = np.asarray(img.convert("RGB").resize((96, 96)).convert("HSV"), dtype=np.float32)
    return float((hsv[..., 1] / 255.0).mean()) < 0.08


def lora_bucket(w: int, h: int, cap: int) -> tuple:
    """切り出した絵の大きさに合わせた学習サイズ（64の倍数）。小さい絵は大きく引き伸ばさない。"""
    area = min(cap * cap, max(640 * 640, w * h * 1.44))
    r = w / h
    bw = int(round(math.sqrt(area * r) / 64)) * 64
    bh = int(round(math.sqrt(area / r) / 64)) * 64
    return max(512, min(bw, 1536)), max(512, min(bh, 1536))


def fit_crop(img: Image.Image, bw: int, bh: int) -> Image.Image:
    """縦横比を合わせて中央を切り、学習サイズにする。"""
    w, h = img.size
    r = bw / bh
    if w / h > r:
        nw = int(h * r)
        img = img.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    else:
        nh = int(w / r)
        img = img.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    return img.resize((bw, bh), Image.LANCZOS)


def choose_samples(items: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
    """顔を多めに（顔4・上半身3・全身2）、背景を1割ほど混ぜて選ぶ。"""
    want = {"face": 0.40, "upper": 0.30, "full": 0.20, "scene": 0.10}
    pools = {kd: [it for it in items if it["kind"] == kd] for kd in want}
    for p in pools.values():
        random.Random(7).shuffle(p)
    chosen: List[Dict[str, Any]] = []
    for kd, r in want.items():
        chosen += pools[kd][:int(round(k * r))]
    # 足りない分は残りの人物のコマで埋める
    rest = [it for kd in ("face", "upper", "full", "scene") for it in pools[kd] if it not in chosen]
    chosen += rest[:max(0, k - len(chosen))]
    return chosen[:k]


def thumb_b64(img: Image.Image, side: int = 200) -> str:
    return image_to_b64(shrink(img, side), "JPEG", 80)


def lora_prior(profile: str, n_crops: int, n_cap: int, steps: int, per_batch: int) -> Dict[str, float]:
    batches = math.ceil(n_cap / per_batch)
    return {
        "crop": 1 + n_crops * 0.004 + n_crops * sp("enc") * 0.5,
        "caption": MODELS.swap_cost("llm") + batches * (per_batch * sp("img_read") * 0.5 + 45 * per_batch / sp("tok")),
        "prep": MODELS.swap_cost("sd") + 6 + n_cap * 0.25,
        "train": steps * sp("lora_step"),
        "save": 4 + panel_seconds(),
    }


def run_lora_training(lid: str, data: List[Dict[str, Any]], steps: int, tr: Tracker,
                      check_cancel: Callable[[], None], state: Dict[str, Any], start_step: int = 0,
                      init_path: Optional[str] = None):
    """LoRAを学習する（途中経過をドライブに残す）。模擬では待つだけ。"""
    def ckpt(step, sd):
        work_checkpoint(lid, step, sd, state)

    if MOCK:
        mock_sleep(len(data) * 0.01 + 0.5, tr)
        tr.stage("train", f"画風を学習しています（{start_step}/{steps}）")
        for st in range(start_step, steps):
            if st % 10 == 0:
                check_cancel()
                time.sleep(sp("lora_step") * 10)
                tr.update((st + 1) / steps, f"画風を学習しています（{st + 1}/{steps}）")
            if (st + 1) % 200 == 0 and st + 1 < steps and lora_work_dir(lid) and os.path.isdir(lora_work_dir(lid)):
                with open(os.path.join(lora_work_dir(lid), "ckpt.safetensors"), "wb") as f:
                    f.write(b"mock")
                state["step"] = st + 1
                _write_json_drive(os.path.join(lora_work_dir(lid), "state.json"), state)
        mock_sleep(0.5, tr)
        os.makedirs(LORA_DIR, exist_ok=True)
        with open(os.path.join(LORA_DIR, f"{lid}.safetensors"), "wb") as f:
            f.write(b"mock")
        return
    try:
        MODELS.train_lora(lid, data, steps, tr, check_cancel, start_step=start_step, init_path=init_path, ckpt_cb=ckpt)
    except Exception as e:
        if "out of memory" not in str(e).lower():
            raise
        # GPUのメモリが足りなかったら、絵を小さくしてもう一度
        log("GPUのメモリが足りないので、絵を小さくして学習し直します")
        MODELS._empty()
        for d in data:
            d["bucket"] = lora_bucket(d["size"][0], d["size"][1], 704)
        MODELS.train_lora(lid, data, steps, tr, check_cancel, start_step=start_step, init_path=init_path, ckpt_cb=ckpt)


def finish_lora(lid: str, name: str, steps: int, info: Dict[str, Any], sample_cap: str,
                tr: Tracker, large: bool) -> Dict[str, Any]:
    """学習が終わった画風をドライブに保存し、試しに1コマ描く。保存できたら途中経過は消す。"""
    meta = {"id": lid, "name": name, "trigger": LORA_TRIGGER, "created": time.time(), "steps": steps, "base": SD_KEY,
            "samples": info.get("samples"), "pages": info.get("pages"), "panels": info.get("panels"),
            "counts": info.get("counts") or {}, "faces_found": info.get("faces_found"),
            "thumbs": info.get("thumbs") or [], "sample": ""}
    tr.stage("save", "ドライブに保存しています")
    saved = save_lora_to_drive(lid, meta)
    LORAS[lid] = {k: v for k, v in meta.items() if k not in ("thumbs", "sample")}
    LORAS[lid]["file"] = os.path.join(LORA_DIR, f"{lid}.safetensors")
    LORAS[lid]["_meta"] = meta  # あとで「ドライブに保存し直す」ときに使う
    if saved:
        work_remove(lid)  # 保存できたので、途中経過はもう要らない
    sample_b64 = ""
    if MOCK:
        sample_b64 = image_to_b64(shrink(mock_panel(sample_cap, 832, 1216, 1), 768), "JPEG", 88)
    else:
        try:
            tr.update(0.5, "学習した画風で試しに1コマ描いています")
            sample_img = MODELS.generate(sample_cap, BASE_NEG, 832, 1216, 1234, STATE["default_steps"], 5.0,
                                         None, "style", 0.0, None, lora_id=lid, lora_scale=1.0)
            sample_b64 = image_to_b64(shrink(sample_img, 768), "JPEG", 88)
        except Exception as e:
            log(f"試し描きはできませんでした（学習した画風はそのまま使えます）: {type(e).__name__}: {e}")
            traceback.print_exc()
        if not large:
            try:
                tr.stage("reload", "言語モデルを戻しています")
                MODELS.reload_llm()
            except Exception as e:
                log(f"言語モデルを戻せませんでした（次に使うときに読み直します）: {e}")
    if sample_b64:  # 試し描きの絵を一覧用に小さくして残す
        meta["sample"] = image_to_b64(shrink(b64_to_image(sample_b64), 384), "JPEG", 82)
        if saved:
            try:
                _write_json_drive(lora_meta_path(lid), meta)
            except Exception as e:
                log(f"試し描きの絵をドライブに書けませんでした: {e}")
    tr.close("完了")
    return {"lora_id": lid, "name": name, "trigger": LORA_TRIGGER, "steps": steps, "base": SD_KEY,
            "samples": info.get("samples"), "pages": info.get("pages"), "panels": info.get("panels"),
            "counts": info.get("counts") or {}, "faces_found": info.get("faces_found"),
            "thumbs": info.get("thumbs") or [], "saved": saved, "save_error": LORA_SAVE_ERR.get(lid, ""),
            "sample": sample_b64}


class LoraResumeReq(BaseModel):
    lora_id: str


@app.post("/lora/resume")
def lora_resume(req: LoraResumeReq):
    """Colabが切れて途中で止まった学習を、ドライブに残した途中経過から続ける。"""
    require_ready()
    lid = req.lora_id
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", lid) or not lora_work_dir(lid) or not os.path.isdir(lora_work_dir(lid)):
        raise HTTPException(410, "途中の学習が見つかりません（ドライブから消えた可能性があります）")
    for j in JOBS.values():
        if j["kind"] == "lora" and j["status"] in ("queued", "running"):
            raise HTTPException(409, "画風の学習はすでに進んでいます")
    large = (STATE["profile"] == "large") or MOCK
    job = new_job("lora")
    job["lora_id"] = lid

    def fn(job):
        tr = job_tracker(job)
        job["_tracker"] = tr
        tr.add("load", 20, timed=True)
        tr.stage("load", "ドライブから学習の途中経過を読み出しています")
        try:
            state, data, ck = work_load(lid)
        except Exception as e:
            raise RuntimeError(f"途中の学習を読み出せませんでした（{type(e).__name__}: {e}）")
        steps = int(state.get("steps") or 1000)
        start = int(state.get("step") or 0) if ck else 0
        tr.add("prep", 6 + len(data) * 0.25)
        tr.add("train", (steps - start) * sp("lora_step"))
        tr.add("save", 4 + panel_seconds())
        job["partial"] = {"counts": state.get("counts") or {}, "thumbs": state.get("thumbs") or [],
                          "samples": state.get("samples"), "pages": state.get("pages"),
                          "panels": state.get("panels"), "faces_found": state.get("faces_found")}
        tr.stage("prep", f"続きから学習する準備をしています（{start}/{steps}ステップから）")
        mm_log(f"画風 {lid} の学習を {start}/{steps} ステップから続けます")

        def check_cancel():
            if job.get("cancel"):
                raise RuntimeError("学習を止めました")

        run_lora_training(lid, data, steps, tr, check_cancel, state, start_step=start, init_path=ck)
        info = {k: state.get(k) for k in ("samples", "pages", "panels", "counts", "faces_found", "thumbs")}
        return finish_lora(lid, state.get("name") or "画風", steps, info,
                           state.get("sample_caption") or f"{LORA_TRIGGER}, 1girl, upper body", tr, large)

    run_job(job, fn)
    return {"job_id": job["id"], "estimate": 60}


@app.post("/lora/work/{lora_id}/delete")
def lora_work_delete(lora_id: str):
    """途中で止まった学習を消す（続きからはできなくなる）。"""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", lora_id):
        raise HTTPException(400, "名前が正しくありません")
    work_remove(lora_id)
    return {"ok": True}


@app.post("/lora/train")
def lora_train(req: LoraReq):
    """参考画像（漫画のページ）から画風を学習する。"""
    require_ready()
    require_ref(req.ref_id)
    rid = req.ref_id
    n_pages = len(REFS[rid]["jpegs"])
    if n_pages == 0:
        raise HTTPException(400, "参考画像がありません")
    for j in JOBS.values():
        if j["kind"] == "lora" and j["status"] in ("queued", "running"):
            raise HTTPException(409, "画風の学習はすでに進んでいます")
    large = (STATE["profile"] == "large") or MOCK
    cap_side = 1024 if large else 832
    # 説明を付ける候補の数（コマ全体・顔のアップ・顔から切った上半身）
    k = max(40, min(300, int(req.max_samples or 0))) if req.max_samples else (160 if large else 110)
    # 選ぶ枚数より多めに候補を作る（説明を付けたあと、文字だけのコマや見間違いの顔は外すため）
    cap_n = {"panel": int(k * 0.65) + 10, "face": int(k * 0.75) + 10, "upper": int(k * 0.3) + 5}
    n_cap = sum(cap_n.values())
    per = 6 if large else 4
    lim_panels, lim_faces = (1500, 2500) if large else (900, 1200)
    if k > 160:  # 枚数を増やすときは、候補を探す範囲も広げる
        lim_panels, lim_faces = int(lim_panels * k / 160), int(lim_faces * k / 160)
    job = new_job("lora")
    lid = "s" + uuid.uuid4().hex[:8]
    job["lora_id"] = lid

    def fn(job):
        try:
            return fn_inner(job)
        except Exception as e:
            msg = str(e)
            if "止めました" in msg or "少なすぎます" in msg:
                raise
            stage = (job.get("message") or "").split("（")[0]
            if "out of memory" in msg.lower():
                raise RuntimeError(f"「{stage}」の途中で、GPUのメモリが足りなくなりました。Colabを起動し直してもう一度試してください")
            raise RuntimeError(f"「{stage}」の途中で止まりました（{type(e).__name__}: {msg[:200]}）")

    def fn_inner(job):
        tr = job_tracker(job)
        job["_tracker"] = tr
        est_crops = n_pages * 7
        steps0 = req.steps or (min(3000, k * 12) if large else min(2000, k * 10))
        pri = lora_prior(STATE["profile"] or "small", est_crops, n_cap, steps0, per)
        for key in ("crop", "caption", "prep", "train", "save"):
            tr.add(key, pri[key])
        if not large:
            tr.add("reload", sp("load_llm"), timed=True)

        def check_cancel():
            if job.get("cancel"):
                raise RuntimeError("学習を止めました")

        # 1) コマを切り出す
        tr.stage("crop", f"ページ {n_pages}枚からコマを切り出しています")
        boxes = []  # コマ全体
        fboxes = {"face": [], "upper": []}  # 顔のまわり・顔から下の上半身
        for pi in range(n_pages):
            page = ref_image(rid, pi)
            panels = find_panels(page)
            for b in panels:
                boxes.append((pi, b))
            if not MOCK:
                for kd, b in face_boxes(page, panels):
                    fboxes[kd].append((pi, b))
            if pi % 4 == 0:
                tr.update(0.45 * (pi + 1) / n_pages, f"コマと顔を切り出しています（{pi + 1}/{n_pages}ページ・"
                          f"{len(boxes)}コマ・顔{len(fboxes['face'])}）")
            check_cancel()
        if MOCK:  # 模擬：コマの左上を顔として扱う
            fboxes["face"] = [(pi, (b[0], b[1], b[0] + (b[2] - b[0]) // 2, b[1] + (b[3] - b[1]) // 2)) for pi, b in boxes]
            fboxes["upper"] = boxes[::3]
        log(f"LoRA: {n_pages}ページ → {len(boxes)}コマ・顔{len(fboxes['face'])}・上半身{len(fboxes['upper'])}")
        n_found_faces = len(fboxes["face"])
        pools = {"panel": boxes, "face": fboxes["face"], "upper": fboxes["upper"]}
        lims = {"panel": lim_panels, "face": lim_faces, "upper": lim_faces // 2}
        for key in pools:  # 多すぎるときは全体から均等に
            if len(pools[key]) > lims[key]:
                pools[key] = [pools[key][i] for i in even_pick(len(pools[key]), lims[key])]

        def crop_of(item):
            pi, (x0, y0, x1, y1) = item
            return ref_image(rid, pi).crop((x0, y0, x1, y1))

        # 似たもの（同じ絵の使い回しなど）を除き、いろいろな絵を候補に残す
        total_n = sum(len(v) for v in pools.values())
        tr.update(0.45, f"{total_n}枚から、似たものを除いています")
        cand = []  # (枠, 種類の見込み)
        done_n = 0
        if MOCK:
            mock_sleep(total_n * sp("enc") * 0.5, None)
            for key, items_ in pools.items():
                cand += [(items_[i], key) for i in even_pick(len(items_), cap_n[key])]
        else:
            import torch
            MODELS.use_sd()
            for key, items_ in pools.items():
                if not items_:
                    continue
                feats = []
                for s in range(0, len(items_), 24):
                    imgs = [crop_of(b) for b in items_[s:s + 24]]
                    feats.append(MODELS.image_feats(imgs))
                    done_n += len(imgs)
                    tr.update(0.45 + 0.55 * min(1, done_n / max(1, total_n)))
                    check_cancel()
                f = torch.cat(feats)
                keep = []
                for i in range(f.shape[0]):
                    # 同じ人物の顔はよく似るので、顔は「ほぼ同じ絵（使い回し）」だけを除く
                    if keep and float((f[keep] @ f[i]).max()) > (0.99 if key == "face" else 0.96):
                        continue
                    keep.append(i)
                pick = farthest_points(f[keep], cap_n[key])
                cand += [(items_[keep[i]], key) for i in sorted(pick)]
        log(f"LoRA: 候補 {len(cand)}枚（" + "・".join(f"{k_}{sum(1 for _, h in cand if h == k_)}" for k_ in cap_n) + "）")

        # 2) 人物の写り方を見分けて説明を付ける
        tr.set_prior("caption", lora_prior(STATE["profile"] or "small", 0, len(cand), steps0, per)["caption"])
        tr.stage("caption", f"{len(cand)}コマの人物の写り方（顔・上半身・全身）を見分けています")
        items = []
        groups = [[b for b, _ in cand[i:i + per]] for i in range(0, len(cand), per)]
        hints = [h for _, h in cand]
        for gi, grp in enumerate(groups):
            check_cancel()
            done_n = gi * per
            if MOCK:
                mock_sleep(per * sp("img_read") * 0.5 + 45 * per / sp("tok"), None)
                rnd = random.Random(gi)
                res = {"items": [{"i": j + 1, "kind": ("face" if hints[gi * per + j] == "face" and rnd.random() < 0.85 else
                                                      rnd.choice(["face", "upper", "upper", "full", "scene", "text"])),
                                  "tags": "1girl, short hair, school uniform, smile"} for j in range(len(grp))]}
            else:
                imgs = [crop_of(b) for b in grp]
                try:
                    res = MODELS.chat_json(LORA_CAPTION_PROMPT.format(n=len(imgs)), imgs,
                                           max_new_tokens=70 * len(imgs) + 60, max_side=512, retries=1,
                                           on_tokens=lambda t: tr.update(min(0.999, (done_n + min(per, t / 45)) / len(cand))))
                except Exception as e:
                    log(f"説明付けに失敗（{gi + 1}組目）: {e}")
                    continue
            got = {}
            for it in (res.get("items") if isinstance(res, dict) else res) or []:
                try:
                    got[int(it.get("i"))] = it
                except Exception:
                    pass
            for j, b in enumerate(grp):
                it = got.get(j + 1)
                if not it:
                    continue
                kind = str(it.get("kind", "")).strip().lower()
                if kind not in ("face", "upper", "full", "scene"):
                    continue
                if hints[gi * per + j] != "panel" and kind == "scene":
                    continue  # 顔ではなかった（見間違い）
                if hints[gi * per + j] == "face" and kind == "upper":
                    kind = "face"  # 顔のまわりを切ったものは、首や肩が写っていても顔として扱う
                tags = re.sub(r"\s+", " ", str(it.get("tags", ""))).strip(" ,")
                items.append({"box": b, "kind": kind, "tags": tags})
            tr.update(min(1.0, (gi + 1) / len(groups)),
                      f"人物の写り方を見分けています（{min(len(cand), (gi + 1) * per)}/{len(cand)}コマ）")
        samples = choose_samples(items, k)
        counts = {kd: sum(1 for s in samples if s["kind"] == kd) for kd in ("face", "upper", "full", "scene")}
        if len(samples) < 10:
            raise RuntimeError(f"学習に使える人物のコマが少なすぎます（{len(samples)}コマ）。もっと多くのページを入れてください")
        if req.steps:
            steps = req.steps
        elif large:
            steps = int(max(800, min(3000, len(samples) * 12)))
        else:
            steps = int(max(600, min(2000, len(samples) * 10)))
        tr.set_prior("train", steps * sp("lora_step"))
        thumbs = []
        for kd, m in (("face", 4), ("upper", 4), ("full", 4), ("scene", 2)):
            for s in [s for s in samples if s["kind"] == kd][:m]:
                thumbs.append({"kind": kd, "image": thumb_b64(crop_of(s["box"]))})
        job["partial"] = {"counts": counts, "thumbs": thumbs, "samples": len(samples), "pages": n_pages,
                          "panels": len(boxes), "faces_found": n_found_faces}

        # 3) 学習の準備（絵と説明を数値にしておく）
        tr.stage("prep", f"学習の準備をしています（{len(samples)}コマ）")
        data = []
        for si, s in enumerate(samples):
            img = crop_of(s["box"])
            w, h = img.size
            bw, bh = lora_bucket(w, h, cap_side)
            cap = f"{LORA_TRIGGER}, " + s["tags"]
            cap += (", monochrome, greyscale" if is_mono(img) else ", color")
            data.append({"img": img, "size": (w, h), "bucket": (bw, bh), "caption": cap})
        name0 = (req.name or "").strip()[:40] or time.strftime("%m/%d %H:%M の画風", time.localtime(time.time() + 9 * 3600))
        ex = next((x for x in samples if x["kind"] == "upper"), samples[0])
        sample_cap = f"{LORA_TRIGGER}, {ex['tags']}, " + ("monochrome, greyscale" if is_mono(crop_of(ex['box'])) else "color")
        state = {"id": lid, "name": name0, "steps": steps, "step": 0, "created": time.time(), "base": SD_KEY,
                 "samples": len(samples), "pages": n_pages, "panels": len(boxes), "counts": counts,
                 "faces_found": n_found_faces, "thumbs": thumbs, "sample_caption": sample_cap}
        tr.update(0.6, "続きから学習できるように、学習の材料をドライブに残しています")
        work_save_data(lid, data, state, tr)
        run_lora_training(lid, data, steps, tr, check_cancel, state)
        # 4) 保存と試し描き
        info = {"samples": len(samples), "pages": n_pages, "panels": len(boxes), "counts": counts,
                "faces_found": n_found_faces, "thumbs": thumbs}
        return finish_lora(lid, name0, steps, info, sample_cap, tr, large)

    run_job(job, fn)
    total = sum(lora_prior(STATE["profile"] or "small", n_pages * 7, n_cap,
                           (min(3000, k * 12) if large else min(2000, k * 10)), per).values())
    return {"job_id": job["id"], "estimate": round(total + (0 if large else sp("load_llm")), 1)}


@app.get("/lora")
def lora_list():
    """読み込み済みの画風と、ドライブに残してある画風の一覧（新しい順）。"""
    out = {}
    for lid in lora_saved_ids():
        m = lora_saved_meta(lid)
        if m:
            m.pop("thumbs", None)
            m["saved"] = True
            out[lid] = m
    for lid, L in LORAS.items():
        m = out.get(lid) or {k: v for k, v in L.items() if k not in ("file", "_meta")}
        m["loaded"] = True
        out[lid] = m
    items = sorted(out.values(), key=lambda m: -float(m.get("created") or 0))
    return {"loras": items, "drive": bool(LORA_DRIVE)}


@app.post("/lora/{lora_id}/save")
def lora_resave(lora_id: str):
    """ドライブに保存できなかった画風を、もう一度保存する。"""
    L = LORAS.get(lora_id)
    if not L:
        raise HTTPException(410, "この画風はもうColabにありません（Colabを止めると消えます）。もう一度学習してください")
    meta = L.get("_meta") or {k: v for k, v in L.items() if k not in ("file", "_meta")}
    if MOCK and not os.path.exists(os.path.join(LORA_DIR, f"{lora_id}.safetensors")):
        raise HTTPException(410, "この画風のファイルが見つかりません")
    ok = save_lora_to_drive(lora_id, meta)
    if not ok:
        raise HTTPException(500, LORA_SAVE_ERR.get(lora_id, "ドライブに保存できませんでした"))
    return {"saved": True}


@app.post("/lora/load")
def lora_load(req: LoraLoadReq):
    """ドライブに残した画風を読み込む。"""
    require_ready()
    lid = req.lora_id
    meta = lora_saved_meta(lid)
    if lid not in LORAS and not meta:
        raise HTTPException(410, "この画風はドライブに見つかりません")
    job = new_job("lora_load")

    def fn(job):
        tr = job_tracker(job)
        job["_tracker"] = tr
        tr.add("load", 8, timed=True)
        tr.stage("load", "ドライブから画風を読み出しています")
        if MOCK:
            mock_sleep(1.0, tr)
        ensure_lora(lid)
        tr.close("完了")
        m = dict(meta or {k: v for k, v in LORAS[lid].items() if k != "file"})
        m["lora_id"] = lid
        return m

    run_job(job, fn)
    return {"job_id": job["id"], "estimate": 8}


@app.post("/lora/{lora_id}/delete")
def lora_delete(lora_id: str):
    """ドライブに残した画風を消す（この Colab で読み込み済みのものは、止めるまで使える）。"""
    if not lora_saved_meta(lora_id):
        raise HTTPException(404, "この画風はドライブに見つかりません")
    for ext in (".json", ".safetensors"):
        try:
            os.remove(os.path.join(LORA_DRIVE, lora_id + ext))
        except FileNotFoundError:
            pass
    return {"ok": True}


@app.post("/job/{job_id}/cancel")
def job_cancel(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "ジョブが見つかりません")
    if job["status"] == "queued":
        job["status"] = "cancelled"
        if job_id in QUEUE:
            QUEUE.remove(job_id)
    else:
        job["cancel"] = True
    return {"ok": True}


def farthest_points(feats, k: int) -> List[int]:
    """互いに違うものを順に選ぶ（コマの種類を広く拾う）。"""
    import torch
    n = feats.shape[0]
    if n <= k:
        return list(range(n))
    center = torch.nn.functional.normalize(feats.mean(0), dim=-1)
    first = int((feats @ center).argmax())
    chosen = [first]
    dist = 1 - feats @ feats[first]
    dist[first] = -1
    while len(chosen) < k:
        j = int(dist.argmax())
        chosen.append(j)
        dist = torch.minimum(dist, 1 - feats @ feats[j])
        dist[chosen] = -1
    return chosen


# ---------------------------------------------------------------- 起動
def load_models_bg():
    def emit(p, eta, msg):
        STATE["load_progress"] = p
        STATE["load_eta"] = eta
        if msg:
            STATE["load_message"] = msg

    tr = Tracker(emit)
    # 目安（GPUが分かった時点で直す）
    tr.add("gpu", 3, timed=True).add("plan", 3, timed=True).add("dl", 60)
    tr.add("load_sd", 40, timed=True).add("load_ipa", 8, timed=True)
    tr.add("load_llm", 60, timed=True).add("to_gpu", 10, timed=True)
    try:
        if MOCK:
            STATE["gpu"] = "MOCK"
            STATE["profile"] = "large"
            tr.stage("gpu", "GPUを確認しています")
            mock_sleep(0.3)
            tr.set_prior("dl", 4 * MOCK_SPEED)
            for key, msg, sec in [("dl", "モデルをダウンロード中（デモ）", 4.0),
                                  ("load_sd", "画像モデルを読み込み中（デモ）", 1.5),
                                  ("load_ipa", "画風参照モデルを読み込み中（デモ）", 0.5),
                                  ("load_llm", "言語モデルを読み込み中（デモ）", 1.5),
                                  ("to_gpu", "GPUに載せています（デモ）", 0.5)]:
                tr.stage(key, msg)
                mock_sleep(sec, tr if key == "dl" else None)
        else:
            MODELS.load(tr)
        tr.close("準備完了")
        STATE["load_message"] = "準備完了"
    except Exception as e:
        traceback.print_exc()
        tr.close("読み込み失敗")
        STATE["load_error"] = str(e)
        STATE["load_message"] = "読み込み失敗"
    finally:
        STATE["loading"] = False
        log(STATE["load_message"])


def start_loading():
    threading.Thread(target=load_models_bg, daemon=True).start()


def _startup_diag():
    d = drive_check()
    STATE["drive"] = d
    mm_log(f"サーバー {VERSION} を起動しました。画風の保存先: {d['lora_drive'] or '（なし）'}／"
           f"ドライブ: {'つながっている' if d['drive_mounted'] else 'つながっていない'}／"
           f"保存先フォルダ: {'OK' if d['lora_dir_ok'] else 'NG ' + d['drive_error']}")


if __name__ == "__main__":
    _startup_diag()
    import uvicorn
    start_loading()
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))
