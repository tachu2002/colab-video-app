"""manga_server.py を埋め込んだ Colab ノートブックを作る。"""
import json
import sys

server_path, out_path = sys.argv[1], sys.argv[2]
server_code = open(server_path, encoding="utf-8").read()


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text, form=False):
    meta = {"cellView": "form"} if form else {}
    return {"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


cells = [
    md("""
# 📖 漫画メーカー サーバー（Colab）

スマホの「漫画メーカー」アプリから使う、絵を描く側のサーバーです。

**使い方**
1. メニューの「ランタイム」→「ランタイムのタイプを変更」で **L4 GPU** か **T4 GPU** を選ぶ
2. 「ランタイム」→「すべてのセルを実行」
3. 最後のセルに出る `https://〜.trycloudflare.com` のアドレスをコピーする
4. アプリの「接続」画面で「貼り付け」を押して「接続する」

- 初回はモデルのダウンロードに 5〜10分ほどかかります（L4 の方が速いです）。
- 使っている間はこのページを開いたままにしてください。スマホだけで使うときは、Chrome とアプリを **2画面分割** で並べると切れにくくなります。
- GPU に合わせて自動で設定を変えます（L4：大きい言語モデル、T4：小さい言語モデル＋省メモリ）。
"""),
    code("""
#@title ① 設定（ふつうは変更不要）
SD_MODEL = "cagliostrolab/animagine-xl-4.0"  #@param {type:"string"}
#@markdown 空欄のままなら GPU に合わせて自動で選びます（L4: Qwen3-VL-8B／T4: Qwen3-VL-4B）
LLM_MODEL = ""  #@param {type:"string"}
import os
os.environ["MANGA_SD_ID"] = SD_MODEL
os.environ["MANGA_LLM_ID"] = LLM_MODEL
!nvidia-smi --query-gpu=name,memory.total --format=csv
""", form=True),
    code("""
#@title ② 必要なものを入れる（2〜3分）
!pip install -q -U diffusers transformers accelerate safetensors bitsandbytes compel fastapi "uvicorn[standard]" pillow
!wget -q -O /content/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x /content/cloudflared
print("✅ 完了")
""", form=True),
    code("%%writefile /content/manga_server.py\n" + server_code),
    code(r'''
#@title ③ サーバーを起動してアドレスを表示（このセルは動かしたままにします）
import subprocess, time, re, json, urllib.request, os
from IPython.display import display, HTML, clear_output

subprocess.run("pkill -f manga_server.py; pkill -f cloudflared", shell=True)
env = dict(os.environ, PORT="7860")
server = subprocess.Popen(["python", "/content/manga_server.py"], env=env,
                          stdout=open("/content/server.log", "w"), stderr=subprocess.STDOUT)
cf = subprocess.Popen(["/content/cloudflared", "tunnel", "--no-autoupdate", "--url", "http://localhost:7860"],
                      stdout=open("/content/cf.log", "w"), stderr=subprocess.STDOUT)

url = None
for _ in range(90):
    time.sleep(1)
    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open("/content/cf.log").read())
    if m:
        url = m.group(0)
        break
if not url:
    print("❌ アドレスを取得できませんでした。このセルをもう一度実行してください。")
    print(open("/content/cf.log").read()[-2000:])
else:
    box = f"""
    <div style="font-family:sans-serif;padding:14px;border:2px solid #444;border-radius:12px;max-width:640px">
      <div style="font-size:15px;margin-bottom:6px">アプリの「接続」画面に貼り付けるアドレス</div>
      <input id="mmurl" value="{url}" readonly onclick="this.select()"
        style="width:100%;font-size:17px;padding:8px;box-sizing:border-box">
      <button onclick="navigator.clipboard.writeText('{url}').then(()=>this.textContent='コピーしました')"
        style="margin-top:8px;font-size:16px;padding:8px 18px">コピー</button>
    </div>"""

    def status():
        try:
            with urllib.request.urlopen("http://localhost:7860/health", timeout=5) as r:
                return json.load(r)
        except Exception:
            return None

    last = ""
    while True:
        h = status()
        if server.poll() is not None:
            clear_output(wait=True)
            print("❌ サーバーが止まりました。ログ：")
            print(open("/content/server.log").read()[-3000:])
            break
        if h is None:
            line = "起動中…"
        elif h.get("error"):
            line = "❌ " + h["message"] + "：" + str(h["error"])
        elif h.get("loading"):
            line = "⏳ " + h["message"]
        else:
            line = "✅ 準備完了（" + str(h.get("gpu")) + "）" + ("　描画中…" if h.get("busy") else "")
        if line != last:
            clear_output(wait=True)
            display(HTML(box))
            print(line)
            print(time.strftime("最終確認 %H:%M:%S"))
            last = line
        time.sleep(15)
''', form=True),
    md("""
### うまくいかないとき
- 「❌ サーバーが止まりました」と出たら、ログの最後の数行を見せてください。
- アドレスは起動のたびに変わります。アプリには毎回新しいアドレスを貼り付けてください。
- 描いた絵はアプリ側に保存されるので、途中で切れても、つなぎ直せば続きから描けます。
"""),
]

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("written", out_path)
