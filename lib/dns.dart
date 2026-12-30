import 'dart:convert';
import 'dart:io';

/// Colabの中継(trycloudflare.com)は起動のたびに新しい名前になり、スマホのDNSではしばらく引けないことがある。
/// その時だけ、CloudflareやGoogleのDNSへ直接問い合わせて接続する（ほかの通信は通常どおり）。
class DnsFallbackOverrides extends HttpOverrides {
  @override
  HttpClient createHttpClient(SecurityContext? context) {
    final client = super.createHttpClient(context);
    client.connectionFactory = (Uri url, String? proxyHost, int? proxyPort) async {
      if (proxyHost != null) return Socket.startConnect(proxyHost, proxyPort!);
      final secure = url.scheme == 'https' || url.scheme == 'wss';
      if (!secure) return Socket.startConnect(url.host, url.port);
      if (!url.host.endsWith('.trycloudflare.com')) {
        return SecureSocket.startConnect(url.host, url.port, context: context);
      }
      Socket? raw;
      var cancelled = false;
      Future<SecureSocket> open() async {
        Object? last;
        for (final ip in await _resolve(url.host)) {
          if (cancelled) break;
          try {
            raw = await Socket.connect(ip, url.port, timeout: const Duration(seconds: 8));
            // 証明書の確認は、IPアドレスではなく元の名前で行う
            return await SecureSocket.secure(raw!, host: url.host, context: context);
          } catch (e) {
            raw?.destroy();
            last = e;
          }
        }
        throw last ?? SocketException('接続できません: ${url.host}');
      }
      return ConnectionTask.fromSocket(open(), () { cancelled = true; raw?.destroy(); });
    };
    return client;
  }

  static final _cache = <String, List<InternetAddress>>{};

  Future<List<InternetAddress>> _resolve(String host) async {
    try {
      return await InternetAddress.lookup(host);
    } on SocketException catch (e) {
      final hit = _cache[host];
      if (hit != null) return hit;
      for (final server in const ['https://1.1.1.1/dns-query', 'https://8.8.8.8/resolve']) {
        final c = HttpClient()..connectionTimeout = const Duration(seconds: 6);
        try {
          final req = await c.getUrl(Uri.parse('$server?name=$host&type=A'));
          req.headers.set('accept', 'application/dns-json');
          final res = await req.close().timeout(const Duration(seconds: 6));
          final j = jsonDecode(await res.transform(utf8.decoder).join()) as Map<String, dynamic>;
          final ips = [
            for (final a in (j['Answer'] ?? []) as List)
              if (a['type'] == 1) InternetAddress(a['data'] as String)
          ];
          if (ips.isNotEmpty) return _cache[host] = ips;
        } catch (_) {
        } finally {
          c.close(force: true);
        }
      }
      throw SocketException('名前を引けません（予備のDNSでも失敗）: $host', osError: e.osError);
    }
  }
}
