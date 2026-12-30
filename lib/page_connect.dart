import 'dart:async';
import 'package:flutter/material.dart';
import 'package:url_launcher/url_launcher.dart';
import 'api.dart';
import 'store.dart';

const colabUrl = 'https://colab.research.google.com/github/tachu2002/colab-video-app/blob/main/notebook/colab_video_app_server.ipynb';

class ConnectPage extends StatefulWidget {
  final AppState state;
  const ConnectPage({super.key, required this.state});
  @override
  State<ConnectPage> createState() => _ConnectPageState();
}

class _ConnectPageState extends State<ConnectPage> {
  Timer? _timer;
  bool? _healthy;
  String? _healthError;
  bool _testing = false;

  @override
  void initState() {
    super.initState();
    widget.state.addListener(_rebuild);
    widget.state.refreshFromDrive();
    _timer = Timer.periodic(const Duration(seconds: 30), (_) => widget.state.refreshFromDrive());
  }

  void _rebuild() { if (mounted) setState(() {}); }

  @override
  void dispose() {
    _timer?.cancel();
    widget.state.removeListener(_rebuild);
    super.dispose();
  }

  Future<void> _test() async {
    final st = widget.state.status;
    if (st == null) return;
    setState(() { _testing = true; _healthy = null; _healthError = null; });
    final err = await HelperApi(st).health();
    if (mounted) setState(() { _testing = false; _healthy = err == null; _healthError = err; });
  }

  Future<void> _manual() async {
    final c = TextEditingController();
    String? err;
    await showDialog<void>(
      context: context,
      builder: (ctx) => StatefulBuilder(builder: (ctx, setD) => AlertDialog(
        title: const Text('接続情報を貼り付け'),
        content: SingleChildScrollView(
          child: Column(mainAxisSize: MainAxisSize.min, children: [
            const Text('Drive の status.json の中身、または comfy_url / helper_url / helper_token を書いたJSONを、そのまま貼り付けてください。', style: TextStyle(fontSize: 12)),
            const SizedBox(height: 8),
            TextField(controller: c, minLines: 4, maxLines: 8, decoration: InputDecoration(border: const OutlineInputBorder(), errorText: err)),
          ]),
        ),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx), child: const Text('やめる')),
          FilledButton(onPressed: () {
            final e = widget.state.setFromText(c.text);
            if (e == null) { Navigator.pop(ctx); } else { setD(() => err = e); }
          }, child: const Text('保存')),
        ],
      )),
    );
  }

  Future<void> _askUnits(BuildContext context) async {
    final s = widget.state;
    final rem = TextEditingController(text: s.unitsBase?.toStringAsFixed(1) ?? '');
    final rate = TextEditingController(text: (s.unitsRate ?? s.status?.unitsPerHour)?.toString() ?? '');
    final ok = await showDialog<bool>(context: context, builder: (ctx) => AlertDialog(
      title: const Text('残りユニットを入力'),
      content: Column(mainAxisSize: MainAxisSize.min, children: [
        const Text('Colabの「ランタイム → リソースを表示」に出ている数字を入れてください。', style: TextStyle(fontSize: 12)),
        const SizedBox(height: 12),
        TextField(controller: rem, keyboardType: const TextInputType.numberWithOptions(decimal: true), decoration: const InputDecoration(labelText: '残りのユニット数', border: OutlineInputBorder())),
        const SizedBox(height: 12),
        TextField(controller: rate, keyboardType: const TextInputType.numberWithOptions(decimal: true), decoration: const InputDecoration(labelText: '1時間あたりの消費（任意）', border: OutlineInputBorder())),
      ]),
      actions: [TextButton(onPressed: () => Navigator.pop(ctx, false), child: const Text('やめる')), FilledButton(onPressed: () => Navigator.pop(ctx, true), child: const Text('保存'))],
    ));
    if (ok == true) {
      final r = double.tryParse(rem.text.trim());
      if (r != null) s.setUnits(r, double.tryParse(rate.text.trim()));
    }
  }

  @override
  Widget build(BuildContext context) {
    final s = widget.state;
    final st = s.status;
    final cs = Theme.of(context).colorScheme;
    String badge; Color color;
    if (st == null) { badge = '未接続'; color = Colors.grey; }
    else if (st.isRunning) { badge = '接続できます'; color = Colors.greenAccent; }
    else { badge = '停止中（Colab側が止まっています）'; color = Colors.orangeAccent; }

    return ListView(padding: const EdgeInsets.all(16), children: [
      Text('接続', style: Theme.of(context).textTheme.headlineSmall),
      const SizedBox(height: 12),
      Card(child: Padding(padding: const EdgeInsets.all(16), child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        Row(children: [Icon(Icons.circle, size: 14, color: color), const SizedBox(width: 8), Expanded(child: Text(badge, style: const TextStyle(fontWeight: FontWeight.bold)))]),
        if (st != null) ...[
          const SizedBox(height: 12),
          _row('現在のGPU', st.gpuName.isEmpty ? '-' : st.gpuName),
          _row('最終更新', st.updatedAt == null ? '-' : _ago(st.updatedAt!)),
          _row('消費ペース', st.unitsPerHour == null ? '未設定' : '${st.unitsPerHour} ユニット/時'),
        ],
      ]))),
      if (st != null) Card(child: Padding(padding: const EdgeInsets.all(16), child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        const Text('Colabの使用状況', style: TextStyle(fontWeight: FontWeight.bold)),
        const SizedBox(height: 8),
        Builder(builder: (context) {
          final est = st.unitsRemaining ?? s.estimatedUnits(st.isRunning);
          return Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            Text(est == null ? '残りユニット: 未入力' : '残りユニット: ${est.toStringAsFixed(1)}',
                style: TextStyle(fontSize: 28, color: cs.primary, fontWeight: FontWeight.bold)),
            const SizedBox(height: 4),
            Text(
              est == null
                  ? 'Colabの画面「ランタイム → リソースを表示」に出ている値を、一度入れてください。'
                  : (st.unitsRemaining != null ? '（ノートブックの設定からの概算）' : '（入力した値と、Colabが動いていた時間からの概算）'),
              style: const TextStyle(fontSize: 12, color: Colors.grey),
            ),
            const SizedBox(height: 8),
            OutlinedButton.icon(
              onPressed: () => _askUnits(context),
              icon: const Icon(Icons.edit, size: 18),
              label: const Text('残りユニットを入力する'),
            ),
          ]);
        }),
      ]))),
      const SizedBox(height: 8),
      FilledButton.icon(
        onPressed: () async {
          final ok = await launchUrl(Uri.parse(colabUrl), mode: LaunchMode.externalApplication);
          if (!ok && mounted) ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text('Colabを開けませんでした')));
        },
        icon: const Icon(Icons.rocket_launch),
        label: const Text('Colabを開いて起動する'),
      ),
      const Padding(padding: EdgeInsets.only(top: 4, bottom: 4), child: Text(
          '開いたら「ランタイム → すべてのセルを実行」を押してください（初回だけDriveの許可も必要）。1〜2分で上の表示が「接続できます」に変わります。',
          style: TextStyle(fontSize: 12, color: Colors.grey))),
      FilledButton.tonalIcon(
        onPressed: s.busy ? null : () { setState(() { _healthy = null; _healthError = null; }); s.refreshFromDrive(); },
        icon: s.busy ? const SizedBox(width: 16, height: 16, child: CircularProgressIndicator(strokeWidth: 2)) : const Icon(Icons.refresh),
        label: const Text('今すぐ読み直す'),
      ),
      if (s.driveError != null) Padding(padding: const EdgeInsets.only(top: 8), child: Text(s.driveError!, style: const TextStyle(color: Colors.orangeAccent))),
      const SizedBox(height: 8),
      OutlinedButton.icon(onPressed: st == null || _testing ? null : _test, icon: const Icon(Icons.wifi_tethering), label: const Text('接続テスト')),
      if (_healthy != null) Padding(padding: const EdgeInsets.only(top: 8), child: Text(_healthy! ? '応答しました' : '応答がありません。\n理由: $_healthError\n接続先: ${st?.helperUrl ?? '-'}', style: TextStyle(color: _healthy! ? Colors.greenAccent : Colors.orangeAccent))),
      const SizedBox(height: 8),
      FilledButton.tonalIcon(onPressed: _manual, icon: const Icon(Icons.content_paste), label: const Text('うまくいかない時は貼り付ける')),
      const SizedBox(height: 16),
      const Text('使い方: PCやスマホでColabのノートブックを「すべてのセルを実行」→ 最後のセルが動いている間だけ、このアプリから生成できます。止めるとここが「停止中」になります。',
          style: TextStyle(fontSize: 12, color: Colors.grey)),
    ]);
  }

  Widget _row(String k, String v) => Padding(padding: const EdgeInsets.symmetric(vertical: 3), child: Row(mainAxisAlignment: MainAxisAlignment.spaceBetween, children: [Text(k, style: const TextStyle(color: Colors.grey)), Text(v)]));

  String _ago(DateTime t) {
    final d = DateTime.now().toUtc().difference(t.toUtc());
    if (d.inSeconds < 60) return '${d.inSeconds}秒前';
    if (d.inMinutes < 60) return '${d.inMinutes}分前';
    return '${d.inHours}時間前';
  }
}
