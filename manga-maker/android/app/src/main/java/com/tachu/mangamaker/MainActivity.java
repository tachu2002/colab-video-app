package com.tachu.mangamaker;

import android.app.Activity;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.ContentResolver;
import android.content.ContentValues;
import android.content.Context;
import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.os.Environment;
import android.provider.MediaStore;
import android.util.Base64;
import android.view.WindowManager;
import android.webkit.JavascriptInterface;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;

import androidx.webkit.WebViewAssetLoader;

import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;

/**
 * 漫画メーカー：同梱した画面（assets/index.html）を WebView で表示するだけの殻。
 * 画像・zipの選択、端末への保存、クリップボードの読み取り、画面の点灯維持、
 * Googleドライブの状態ファイルの読み取り（ブラウザの制限を避けるため）、
 * Colab からのリンク（mangamaker://connect?id=…）の受け取りをアプリ側で受け持つ。
 */
public class MainActivity extends Activity {
    private static final String START_URL = "https://appassets.androidplatform.net/assets/index.html";
    private static final int REQ_FILE = 1001;

    private WebView web;
    private ValueCallback<Uri[]> fileCallback;
    private String pendingLink;
    private boolean pageReady;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        pendingLink = linkOf(getIntent());
        web = new WebView(this);
        setContentView(web);

        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setDatabaseEnabled(true);
        s.setAllowFileAccess(false);
        s.setAllowContentAccess(true);
        s.setMediaPlaybackRequiresUserGesture(true);
        s.setTextZoom(100);

        final WebViewAssetLoader loader = new WebViewAssetLoader.Builder()
                .addPathHandler("/assets/", new WebViewAssetLoader.AssetsPathHandler(this))
                .build();

        web.setWebViewClient(new WebViewClient() {
            @Override
            public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest req) {
                return loader.shouldInterceptRequest(req.getUrl());
            }

            @Override
            public void onPageFinished(WebView view, String url) {
                pageReady = true;
            }

            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest req) {
                Uri u = req.getUrl();
                if ("appassets.androidplatform.net".equals(u.getHost())) return false;
                // それ以外のリンクは外部ブラウザで開く
                try { startActivity(new Intent(Intent.ACTION_VIEW, u)); } catch (Exception ignored) { }
                return true;
            }
        });

        web.setWebChromeClient(new WebChromeClient() {
            @Override
            public boolean onShowFileChooser(WebView view, ValueCallback<Uri[]> callback, FileChooserParams params) {
                if (fileCallback != null) fileCallback.onReceiveValue(null);
                fileCallback = callback;
                Intent pick = new Intent(Intent.ACTION_GET_CONTENT);
                pick.addCategory(Intent.CATEGORY_OPENABLE);
                pick.setType("*/*");
                pick.putExtra(Intent.EXTRA_MIME_TYPES, new String[]{
                        "image/*", "application/zip", "application/x-zip-compressed",
                        "application/x-zip", "application/octet-stream"});
                pick.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
                try {
                    startActivityForResult(Intent.createChooser(pick, "参考画像（画像・zip）を選ぶ"), REQ_FILE);
                } catch (Exception e) {
                    fileCallback = null;
                    return false;
                }
                return true;
            }
        });

        web.addJavascriptInterface(new Bridge(), "Android");
        if (savedInstanceState != null) web.restoreState(savedInstanceState);
        else web.loadUrl(START_URL);
    }

    /** Colab の「アプリにつなぐ」リンクから開かれたとき、その中身を取り出す。 */
    private static String linkOf(Intent it) {
        if (it == null || it.getData() == null) return null;
        Uri u = it.getData();
        if (!"mangamaker".equals(u.getScheme())) return null;
        return u.toString();
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        String link = linkOf(intent);
        if (link == null) return;
        if (pageReady) {
            web.evaluateJavascript("window.onDeepLink && window.onDeepLink(" + JSONObject.quote(link) + ")", null);
        } else {
            pendingLink = link;
        }
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode != REQ_FILE || fileCallback == null) return;
        Uri[] result = null;
        if (resultCode == RESULT_OK && data != null) {
            ClipData clip = data.getClipData();
            if (clip != null && clip.getItemCount() > 0) {
                result = new Uri[clip.getItemCount()];
                for (int i = 0; i < clip.getItemCount(); i++) result[i] = clip.getItemAt(i).getUri();
            } else if (data.getData() != null) {
                result = new Uri[]{data.getData()};
            }
        }
        fileCallback.onReceiveValue(result);
        fileCallback = null;
    }

    @Override
    protected void onSaveInstanceState(Bundle outState) {
        super.onSaveInstanceState(outState);
        web.saveState(outState);
    }

    @Override
    public void onBackPressed() {
        if (web.canGoBack()) web.goBack();
        else super.onBackPressed();
    }

    /** 画面（JavaScript）から呼ぶ機能。window.Android.xxx() で使う。 */
    private class Bridge {
        /** PNG を「ダウンロード/MangaMaker」に保存する。成功なら "ok"。 */
        @JavascriptInterface
        public String saveImage(String base64, String fileName) {
            try {
                byte[] bytes = Base64.decode(base64, Base64.DEFAULT);
                ContentValues v = new ContentValues();
                v.put(MediaStore.MediaColumns.DISPLAY_NAME, fileName);
                v.put(MediaStore.MediaColumns.MIME_TYPE, "image/png");
                v.put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS + "/MangaMaker");
                ContentResolver r = getContentResolver();
                Uri uri = r.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, v);
                if (uri == null) return "保存先を作れませんでした";
                try (OutputStream os = r.openOutputStream(uri)) {
                    if (os == null) return "保存先を開けませんでした";
                    os.write(bytes);
                }
                return "ok";
            } catch (Exception e) {
                return String.valueOf(e.getMessage());
            }
        }

        /** 大きなファイル（zip など）を少しずつ「ダウンロード/MangaMaker」に書く。 */
        private final Map<String, Uri> openUris = new HashMap<>();
        private final Map<String, OutputStream> openStreams = new HashMap<>();
        private int fileSeq = 0;

        /** 書き始める。成功ならハンドル文字列、失敗なら "ERR:理由"。 */
        @JavascriptInterface
        public synchronized String fileOpen(String fileName, String mime) {
            try {
                ContentValues v = new ContentValues();
                v.put(MediaStore.MediaColumns.DISPLAY_NAME, fileName);
                v.put(MediaStore.MediaColumns.MIME_TYPE, mime == null || mime.isEmpty() ? "application/octet-stream" : mime);
                v.put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS + "/MangaMaker");
                v.put(MediaStore.MediaColumns.IS_PENDING, 1);
                ContentResolver r = getContentResolver();
                Uri uri = r.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, v);
                if (uri == null) return "ERR:保存先を作れませんでした";
                OutputStream os = r.openOutputStream(uri);
                if (os == null) { r.delete(uri, null, null); return "ERR:保存先を開けませんでした"; }
                String id = "f" + (++fileSeq);
                openUris.put(id, uri);
                openStreams.put(id, os);
                return id;
            } catch (Exception e) {
                return "ERR:" + e.getMessage();
            }
        }

        /** 続きを書く（base64）。成功なら "ok"。 */
        @JavascriptInterface
        public synchronized String fileWrite(String id, String base64) {
            OutputStream os = openStreams.get(id);
            if (os == null) return "書き込み先がありません";
            try {
                os.write(Base64.decode(base64, Base64.DEFAULT));
                return "ok";
            } catch (Exception e) {
                return String.valueOf(e.getMessage());
            }
        }

        /** 書き終える。keep が false なら途中のファイルを消す。成功なら "ok"。 */
        @JavascriptInterface
        public synchronized String fileClose(String id, boolean keep) {
            OutputStream os = openStreams.remove(id);
            Uri uri = openUris.remove(id);
            if (uri == null) return "書き込み先がありません";
            ContentResolver r = getContentResolver();
            try {
                if (os != null) os.close();
                if (!keep) { r.delete(uri, null, null); return "ok"; }
                ContentValues v = new ContentValues();
                v.put(MediaStore.MediaColumns.IS_PENDING, 0);
                r.update(uri, v, null, null);
                return "ok";
            } catch (Exception e) {
                try { r.delete(uri, null, null); } catch (Exception ignored) {}
                return String.valueOf(e.getMessage());
            }
        }

        /** 文字をクリップボードに入れる（エラーの文をコピーする用）。 */
        @JavascriptInterface
        public String writeClipboard(final String text) {
            runOnUiThread(() -> {
                try {
                    ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
                    if (cm != null) cm.setPrimaryClip(ClipData.newPlainText("漫画メーカー", text));
                } catch (Exception ignored) { }
            });
            return "ok";
        }

        /** クリップボードの文字を返す（Colab のアドレスの貼り付け用）。 */
        @JavascriptInterface
        public String readClipboard() {
            final String[] out = {""};
            final CountDownLatch latch = new CountDownLatch(1);
            runOnUiThread(() -> {
                try {
                    ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
                    if (cm != null && cm.hasPrimaryClip() && cm.getPrimaryClip().getItemCount() > 0) {
                        CharSequence t = cm.getPrimaryClip().getItemAt(0).coerceToText(MainActivity.this);
                        out[0] = t == null ? "" : t.toString();
                    }
                } catch (Exception ignored) { }
                latch.countDown();
            });
            try { latch.await(2, TimeUnit.SECONDS); } catch (InterruptedException ignored) { }
            return out[0];
        }

        /** Colab からのリンクで開かれていれば、その中身を1回だけ返す。 */
        @JavascriptInterface
        public String takeDeepLink() {
            String l = pendingLink;
            pendingLink = null;
            return l == null ? "" : l;
        }

        /**
         * Googleドライブの状態ファイルを読む（WebView からは直接読めないため）。
         * 結果は window.__httpDone(id, 状態コード, 本文) で返す。
         */
        @JavascriptInterface
        public void httpGet(final String url, final String id) {
            new Thread(() -> {
                int code = 0;
                String body = "";
                try {
                    Uri u = Uri.parse(url);
                    String host = u.getHost() == null ? "" : u.getHost();
                    if (!"https".equals(u.getScheme()) || !(host.equals("drive.google.com")
                            || host.equals("drive.usercontent.google.com") || host.equals("docs.google.com"))) {
                        throw new IllegalArgumentException("このアドレスは読めません");
                    }
                    HttpURLConnection c = (HttpURLConnection) new URL(url).openConnection();
                    c.setConnectTimeout(15000);
                    c.setReadTimeout(15000);
                    c.setInstanceFollowRedirects(true);
                    c.setUseCaches(false);
                    c.setRequestProperty("Cache-Control", "no-cache");
                    code = c.getResponseCode();
                    InputStream in = code >= 400 ? c.getErrorStream() : c.getInputStream();
                    if (in != null) {
                        ByteArrayOutputStream bo = new ByteArrayOutputStream();
                        byte[] buf = new byte[8192];
                        int n, total = 0;
                        while ((n = in.read(buf)) > 0 && total < 512 * 1024) {
                            bo.write(buf, 0, n);
                            total += n;
                        }
                        in.close();
                        body = bo.toString("UTF-8");
                    }
                    c.disconnect();
                } catch (Exception e) {
                    code = 0;
                    body = String.valueOf(e.getMessage());
                }
                final String js = "window.__httpDone && window.__httpDone(" + JSONObject.quote(id) + "," + code
                        + "," + JSONObject.quote(body) + ")";
                runOnUiThread(() -> web.evaluateJavascript(js, null));
            }).start();
        }

        /** https のページを外部ブラウザ（Colab など）で開く。 */
        @JavascriptInterface
        public void openUrl(final String url) {
            runOnUiThread(() -> {
                try {
                    Uri u = Uri.parse(url);
                    if (!"https".equals(u.getScheme())) return;
                    startActivity(new Intent(Intent.ACTION_VIEW, u));
                } catch (Exception ignored) { }
            });
        }

        /** 長い描画の間、画面を消さない。 */
        @JavascriptInterface
        public void keepScreenOn(final boolean on) {
            runOnUiThread(() -> {
                if (on) getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
                else getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
            });
        }
    }
}
