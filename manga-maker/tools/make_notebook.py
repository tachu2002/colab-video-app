"""manga_server.py を埋め込んだ Colab ノートブックを作る。

状態はGoogleドライブの MangaMaker/status.json に書き出し、アプリはそれを読んで
Colab の様子（準備中・接続できる・止まっている）とサーバーのアドレスを自動で知る。
"""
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


CELL1 = r'''
#@title ① 設定とGoogleドライブ（アプリに状態を知らせる準備）
#@markdown 空欄のままなら GPU に合わせて自動で選びます（画像を読むモデル L4: Qwen3-VL-8B／T4: Qwen3-VL-4B。お話を考えるモデル L4: Qwen3-14B／T4: Qwen3-8B）
LLM_MODEL = ""  #@param {type:"string"}
import os, json, time, threading, datetime, subprocess
from IPython.display import display, HTML
os.environ["MANGA_LLM_ID"] = LLM_MODEL

from google.colab import drive
drive.mount("/content/drive")
MM_DIR = "/content/drive/MyDrive/MangaMaker"
os.makedirs(MM_DIR, exist_ok=True)
MM_STATUS = MM_DIR + "/status.json"
MM_CONF = MM_DIR + "/config.json"

try:
    _gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()
except Exception:
    _gpu = ""

# アプリに見せる状態（このセル以降のセルが書き換える）
MM = {"app": "manga-maker", "format": 1, "state": "setup", "step": 1, "steps": 3,
      "message": "Colabを準備しています", "progress": 0.0, "eta": None, "url": None,
      "gpu": _gpu or None, "profile": None, "busy": False, "interval": 10}
MM_LOCK = threading.Lock()


def mm_write():
    """status.json を上書きする（ファイルを作り直さないので、共有リンクは変わらない）。"""
    with MM_LOCK:
        data = dict(MM)
        data["updated_at"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            with open(MM_STATUS, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
        except Exception as e:
            print("状態の書き込みに失敗:", e)


def mm_set(**kw):
    MM.update(kw)
    mm_write()


if not globals().get("MM_WRITER_STARTED"):
    def _mm_loop():
        while True:
            time.sleep(MM.get("interval", 10))
            mm_write()
    threading.Thread(target=_mm_loop, daemon=True).start()
    MM_WRITER_STARTED = True

mm_write()

# 初回だけ：status.json を「リンクを知っている人は閲覧可」にして、ファイルIDを覚える
conf = {}
if os.path.exists(MM_CONF):
    try:
        conf = json.load(open(MM_CONF))
    except Exception:
        conf = {}
fid = None
try:
    fid = os.getxattr(MM_STATUS, "user.drive.id").decode()
except Exception:
    pass
if not conf.get("file_id") or not conf.get("shared") or (fid and fid != conf.get("file_id")):
    print("初回の設定：Googleドライブの共有のため、もう一度許可を求められます。")
    from google.colab import auth
    auth.authenticate_user()
    from googleapiclient.discovery import build
    svc = build("drive", "v3")
    if not fid:
        folder = None
        for _ in range(36):  # ドライブへの反映を待つ（最大3分）
            res = svc.files().list(q="name='MangaMaker' and mimeType='application/vnd.google-apps.folder' "
                                     "and 'root' in parents and trashed=false",
                                   fields="files(id)").execute().get("files", [])
            if res:
                folder = res[0]["id"]
                res = svc.files().list(q=f"name='status.json' and '{folder}' in parents and trashed=false",
                                       fields="files(id)").execute().get("files", [])
                if res:
                    fid = res[0]["id"]
                    break
            time.sleep(5)
    if not fid:
        raise RuntimeError("status.json がドライブに見つかりませんでした。少し待ってからこのセルをもう一度実行してください。")
    svc.permissions().create(fileId=fid, body={"type": "anyone", "role": "reader"}).execute()
    conf = {"file_id": fid, "shared": True}
    json.dump(conf, open(MM_CONF, "w"))
MM_FILE_ID = conf["file_id"]

_link = f"intent://connect?id={MM_FILE_ID}#Intent;scheme=mangamaker;package=com.tachu.mangamaker;end"
display(HTML(f"""
<div style="font-family:sans-serif;padding:14px;border:2px solid #444;border-radius:12px;max-width:640px">
  <div style="font-size:15px;margin-bottom:8px">アプリとのつなぎ方（最初の1回だけ）</div>
  <a href="{_link}" target="_blank" style="display:inline-block;font-size:17px;padding:10px 16px;
     background:#222;color:#fff;border-radius:10px;text-decoration:none">📱 漫画メーカーアプリにつなぐ</a>
  <div style="font-size:13px;margin:10px 0 4px">スマホでこのページを開いていないときは、下の「つなぎ番号」をアプリの「接続」画面に貼り付けてください。</div>
  <input value="{MM_FILE_ID}" readonly onclick="this.select()" style="width:100%;font-size:15px;padding:8px;box-sizing:border-box">
  <button onclick="navigator.clipboard.writeText('{MM_FILE_ID}').then(()=>this.textContent='コピーしました')"
    style="margin-top:8px;font-size:15px;padding:6px 16px">つなぎ番号をコピー</button>
  <div style="font-size:12px;color:#666;margin-top:8px">この番号は次回からも同じです。アプリが覚えるので、2回目からは何もしなくてもつながります。</div>
</div>"""))
print("✅ ①完了（GPU：" + (_gpu or "なし") + "）")
'''

CELL2 = r'''
#@title ② 必要なものを入れる（2〜3分）
import subprocess, time, json, os
MM_INSTALL_SEC = float(json.load(open(MM_CONF)).get("install_sec", 120)) if os.path.exists(MM_CONF) else 120.0
mm_set(state="installing", step=1, message="必要な部品を入れています", progress=0.0, eta=MM_INSTALL_SEC)
_t0 = time.time()
_cmd = ('pip install -q -U diffusers transformers accelerate safetensors bitsandbytes compel peft fastapi '
        '"uvicorn[standard]" pillow huggingface_hub && '
        'wget -q -O /content/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 '
        '&& chmod +x /content/cloudflared')
_p = subprocess.Popen(_cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
_last = 0
while _p.poll() is None:
    time.sleep(1)
    el = time.time() - _t0
    MM["progress"] = min(0.95, el / MM_INSTALL_SEC)
    MM["eta"] = max(5.0, MM_INSTALL_SEC - el)
    if time.time() - _last > 5:
        print(f"\r部品を入れています… {int(MM['progress'] * 100)}%（あと約{int(MM['eta'])}秒）", end="")
        _last = time.time()
_out = _p.stdout.read()
if _p.returncode != 0:
    mm_set(state="error", message="部品を入れられませんでした（Colabの画面を確認してください）", eta=None)
    print(_out[-3000:])
    raise RuntimeError("インストールに失敗しました")
try:
    c = json.load(open(MM_CONF))
    c["install_sec"] = round(time.time() - _t0)
    json.dump(c, open(MM_CONF, "w"))
except Exception:
    pass
mm_set(progress=1.0, eta=0.0, message="部品を入れました")
print("\n✅ ②完了")
'''

CELL3 = r'''
#@title ③ サーバーを起動する（このセルは動かしたままにします）
import subprocess, time, re, json, urllib.request, os
from IPython.display import display, HTML, clear_output

subprocess.run("pkill -f manga_server.py; pkill -f cloudflared", shell=True)
mm_set(state="starting", step=2, message="サーバーを起動しています", progress=0.0, eta=20.0, url=None)
env = dict(os.environ, PORT="7860", MANGA_LORA_DRIVE=MM_DIR + "/lora", MANGA_LOG_DIR=MM_DIR)  # 学習した画風はドライブの MangaMaker/lora に残す（共有しない）
server = subprocess.Popen(["python", "/content/manga_server.py"], env=env,
                          stdout=open("/content/server.log", "w"), stderr=subprocess.STDOUT)


def start_tunnel():
    cf = subprocess.Popen(["/content/cloudflared", "tunnel", "--no-autoupdate", "--url", "http://localhost:7860"],
                          stdout=open("/content/cf.log", "w"), stderr=subprocess.STDOUT)
    url = None
    for i in range(90):
        time.sleep(1)
        MM["progress"] = min(0.95, (i + 1) / 20)
        MM["eta"] = max(2.0, 20 - i)
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open("/content/cf.log").read())
        if m:
            url = m.group(0)
            break
    return cf, url


def health():
    try:
        with urllib.request.urlopen("http://localhost:7860/health", timeout=5) as r:
            return json.load(r)
    except Exception:
        return None


cf, url = start_tunnel()
if not url:
    mm_set(state="error", message="インターネット経由の入口を作れませんでした。③をもう一度実行してください", eta=None)
    print(open("/content/cf.log").read()[-2000:])
    raise RuntimeError("アドレスを取得できませんでした")
mm_set(url=url, step=3, state="loading", message="モデルを読み込む準備をしています", progress=0.0, eta=None)

box = lambda u: f"""
<div style="font-family:sans-serif;padding:14px;border:2px solid #444;border-radius:12px;max-width:640px">
  <div style="font-size:15px;margin-bottom:6px">アプリが自動でつながります。つながらないときは、このアドレスを貼り付けてください。</div>
  <input value="{u}" readonly onclick="this.select()" style="width:100%;font-size:16px;padding:8px;box-sizing:border-box">
</div>"""

last = ""
try:
    while True:
        if server.poll() is not None:
            tail = open("/content/server.log").read()[-3000:]
            mm_set(state="error", message="サーバーが止まりました（Colabの画面にログがあります）", eta=None)
            clear_output(wait=True)
            print("❌ サーバーが止まりました。ログ：")
            print(tail)
            break
        if cf.poll() is not None:  # 入口が切れたら作り直す（アプリは新しいアドレスを自動で読みます）
            mm_set(state="starting", message="入口を作り直しています", url=None)
            cf, url = start_tunnel()
            if url:
                mm_set(url=url)
        h = health()
        if h is None:
            MM.update(state="loading", message="サーバーを起動しています")
            line = "⏳ サーバーを起動しています…"
        elif h.get("error"):
            MM.update(state="error", message="モデルの読み込みに失敗しました：" + str(h["error"])[:200],
                      progress=h.get("progress", 0), eta=None, gpu=h.get("gpu"))
            line = "❌ " + MM["message"]
        elif h.get("loading"):
            MM.update(state="loading", message=h.get("message"), progress=h.get("progress", 0),
                      eta=h.get("eta"), gpu=h.get("gpu"), profile=h.get("profile"))
            eta = h.get("eta")
            line = f"⏳ {h.get('message')}　{int((h.get('progress') or 0) * 100)}%" + (f"（あと約{int(eta)}秒）" if eta else "")
        else:
            busy = bool(h.get("busy"))
            if MM.get("state") != "ready":
                MM.update(state="ready", message="接続できます", progress=1.0, eta=0.0,
                          gpu=h.get("gpu"), profile=h.get("profile"))
                mm_write()
            MM["busy"] = busy
            # 調べやすいように、サーバーの版・保存先・最後のエラーも状態に入れる
            MM["version"] = h.get("version")
            MM["drive"] = h.get("drive")
            MM["last_error"] = h.get("last_error")
            line = "✅ 準備完了（" + str(h.get("gpu")) + "）" + ("　描いています…" if busy else "")
        if line != last:
            clear_output(wait=True)
            display(HTML(box(url)))
            print(line)
            last = line
        time.sleep(3)
finally:
    # セルを止めたとき
    mm_set(state="stopped", message="Colabが止まっています", url=None, busy=False, eta=None)
    subprocess.run("pkill -f cloudflared", shell=True)
'''

cells = [
    md("""
# 📖 漫画メーカー サーバー（Colab）

スマホの「漫画メーカー」アプリから使う、絵を描く側のサーバーです。

**使い方**
1. メニューの「ランタイム」→「ランタイムのタイプを変更」で **L4 GPU** か **T4 GPU** を選ぶ
2. 「ランタイム」→「すべてのセルを実行」
3. Googleドライブの許可を求められたら「許可」を押す（初回は2回）
4. ①の「📱 漫画メーカーアプリにつなぐ」を押す（スマホで開いていないときは、つなぎ番号をアプリに貼り付ける）

- アプリはGoogleドライブの `MangaMaker/status.json` を読んで、準備の進み具合とサーバーのアドレスを自動で知ります。アドレスの貼り付けは要りません。
- 初回はモデルのダウンロードに 5〜10分ほどかかります（アプリに残り時間が出ます）。
- 使っている間はこのページを開いたままにしてください。
- GPU に合わせて自動で設定を変えます（L4：大きい言語モデル、T4：小さい言語モデル＋省メモリ）。
- アプリで学習した画風は、ドライブの `MangaMaker/lora` に保存されます（共有はしません）。次に起動したときは、アプリの一覧から選ぶだけで使えます。
"""),
    code(CELL1, form=True),
    code(CELL2, form=True),
    code("%%writefile /content/manga_server.py\n" + server_code),
    code(CELL3, form=True),
    md("""
### うまくいかないとき
- 「❌ サーバーが止まりました」と出たら、ログの最後の数行を見せてください。
- アプリが「止まっています」のままなら、③のセルが動いているか確かめてください。
- 描いた絵はアプリ側に保存されるので、途中で切れても、つなぎ直せば続きから描けます。
- ドライブの `MangaMaker` フォルダを消した場合は、①でもう一度共有の許可を求められます。アプリには新しいつなぎ番号を入れてください。
"""),
]

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("written", out_path)
