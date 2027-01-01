"""从 reports/latest.json 生成 GitHub Pages 静态日报 docs/index.html。

无第三方依赖；页面自带样式、数据与交互脚本，可离线打开。
用法：python build_site.py
"""
from __future__ import annotations

import json

import config as cfg
import timefmt

CSS = """
:root { --bg:#f4f6fa; --card:#fff; --ink:#17233c; --muted:#6b7a94; --line:#e5eaf2;
        --blue:#1f5fd0; --green:#12876f; --red:#c34545; --accent:#eaf1ff; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
       font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
       line-height:1.55; }
.wrap { max-width:1180px; margin:0 auto; padding:32px 20px 60px; }
header { display:flex; justify-content:space-between; align-items:flex-end; gap:20px; margin-bottom:22px; }
.eyebrow { margin:0; font-size:12px; letter-spacing:.18em; color:var(--blue); font-weight:700; }
h1 { margin:6px 0 4px; font-size:28px; letter-spacing:-.02em; }
.sub { margin:0; color:var(--muted); font-size:14px; }
.stamp { text-align:right; background:var(--card); border:1px solid var(--line); border-radius:14px;
         padding:12px 18px; box-shadow:0 2px 10px rgba(23,35,60,.05); white-space:nowrap; }
.stamp span { display:block; font-size:20px; font-weight:700; font-variant-numeric:tabular-nums; }
.stamp small { color:var(--muted); }
.card { background:var(--card); border:1px solid var(--line); border-radius:16px; padding:22px;
        box-shadow:0 2px 12px rgba(23,35,60,.05); margin-bottom:20px; }
.card-head { display:flex; align-items:center; justify-content:space-between; gap:14px; flex-wrap:wrap; }
h2 { margin:0; font-size:18px; } h3 { margin:20px 0 8px; font-size:14px; }
.hint, .foot { color:var(--muted); font-size:12.5px; margin:8px 0 14px; }
.switch { display:flex; gap:6px; background:var(--bg); padding:4px; border-radius:10px; }
.switch button, select { font:inherit; font-size:13px; }
.switch button { border:0; background:transparent; color:var(--muted); padding:6px 14px;
                 border-radius:8px; cursor:pointer; }
.switch button.on { background:var(--card); color:var(--blue); font-weight:600;
                    box-shadow:0 1px 4px rgba(23,35,60,.12); }
select { border:1px solid var(--line); border-radius:8px; padding:7px 10px; background:var(--card);
         color:var(--ink); max-width:100%; }
.table-scroll { overflow-x:auto; }
table { width:100%; border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums; }
th, td { padding:10px 12px; text-align:right; border-bottom:1px solid var(--line); white-space:nowrap; }
th { color:var(--muted); font-weight:600; font-size:12px; background:#fafbfe; }
th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align:left; }
tbody tr:hover { background:var(--accent); }
tbody tr:last-child td { border-bottom:0; }
.pos { color:var(--green); } .neg { color:var(--red); }
.badge { display:inline-block; padding:2px 8px; border-radius:6px; background:var(--accent);
         color:var(--blue); font-size:11px; font-weight:600; }
.grid { display:grid; grid-template-columns:1.25fr 1fr; gap:20px; }
.grid .card { margin-bottom:0; }
.kv { display:flex; justify-content:space-between; gap:12px; padding:8px 0; border-bottom:1px solid var(--line);
      font-size:13px; }
.kv:last-child { border-bottom:0; } .kv span { color:var(--muted); } .kv b { font-variant-numeric:tabular-nums; }
.status { border-radius:12px; padding:12px 16px; font-size:13px; margin-bottom:20px; }
.status.ok { background:#e8f6f1; color:#0d6d59; } .status.warn { background:#fff3e6; color:#96591a; }
footer { color:var(--muted); font-size:12px; text-align:center; margin-top:28px; }
@media (max-width:860px) { .grid { grid-template-columns:1fr; } header { align-items:flex-start; flex-direction:column; } }
"""

JS = """
const R = JSON.parse(document.getElementById('report').textContent);
const fmtPct = v => v == null ? '—' : (100 * v).toFixed(2) + '%';
const fmtUsd = v => v == null ? '—' : '$' + Number(v).toLocaleString('en-US', {maximumFractionDigits:0});
const fmtNum = (v, d=2) => v == null ? '—' : Number(v).toFixed(d);
const cls = v => v == null ? '' : (v >= 0 ? 'pos' : 'neg');
const esc = s => String(s == null ? '' : s).replace(/[&<>"]/g, c =>
  ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const freqLabel = f => f === '2W' ? '双周' : '月度';
let scene = 'strategies';

const SCENES = [['strategies', '不追加入金'], ['monthly_contribution_strategies', '每月追加 $1,000']];
document.getElementById('subtitle').textContent =
  '最新行情日 ' + (R.panel_date || '—') + ' ｜ 上次更新 ' + (R.display?.generated_at || '—') +
  ' ｜ ETF 股票池 ' + (R.universe_size || 0) + ' 只 ｜ 回测起点 ' + (R.default_start || '—');
document.getElementById('panelDate').textContent = R.panel_date || '—';

const status = document.getElementById('status');
const up = R.update || {}, failed = R.failed || [];
status.className = 'status ' + (failed.length ? 'warn' : 'ok');
status.textContent = '本次行情更新：成功 ' + (up.ok == null ? '—' : up.ok) + ' / ' +
  (up.symbols == null ? '—' : up.symbols) + ' 只，完成于 ' + (R.display?.finished || '—') +
  (failed.length ? '；失败标的：' + failed.map(f => f.ticker).join('、') : '；无失败标的') +
  '。休市与周末无新交易日时，最新行情日不会变化；完成时间才是最后一次抓取时间。';

function renderMetrics() {
  const rows = Object.entries(R[scene] || {}).map(([key, s]) => {
    const m = s.metrics || {};
    const ratio = m.cagr != null && m.max_drawdown ? m.cagr / Math.abs(m.max_drawdown) : null;
    return '<tr><td><span class="badge">' + esc(s.name) + '</span></td><td>' + freqLabel(s.rebalance) + '</td>' +
      '<td class="' + cls(m.cagr) + '">' + fmtPct(m.cagr) + '</td>' +
      '<td class="' + cls(m.max_drawdown) + '">' + fmtPct(m.max_drawdown) + '</td>' +
      '<td>' + fmtNum(ratio) + '</td><td>' + fmtNum(m.sharpe) + '</td><td>' + fmtNum(m.calmar) + '</td>' +
      '<td>' + fmtPct(m.ann_vol) + '</td><td>' + (m.trade_count == null ? '—' : m.trade_count) + '</td>' +
      '<td>' + fmtUsd(m.transaction_cost_usd) + '</td><td>' + fmtUsd(m.final_value) + '</td></tr>';
  }).join('');
  document.getElementById('metricsTable').innerHTML =
    '<thead><tr><th>策略</th><th>频率</th><th>年化收益</th><th>最大回撤</th><th>收益/回撤</th>' +
    '<th>Sharpe</th><th>Calmar</th><th>年化波动</th><th>成交笔数</th><th>总费用</th><th>期末资产</th>' +
    '</tr></thead><tbody>' + rows + '</tbody>';
  const amount = (R.backtest_assumptions?.monthly_contribution_usd || {})[scene] || 0;
  document.getElementById('sceneHint').textContent = amount > 0
    ? '每月首个交易日收盘入金 $1,000；收益率、回撤基于剔除外部入金的时间加权净值（TWR），期末资产含入金。'
    : '以初始本金现金起步；收益与回撤均已扣除每笔 $2 固定费与 0.10% 滑点，T+1 收盘成交。';
  document.getElementById('metricsFoot').textContent =
    '基准 ' + (Object.values(R[scene] || {})[0]?.params?.benchmark || 'QQQ') +
    ' 买入持有；完整口径见仓库 README.md 与 reports/latest.json。';
}

const sel = document.getElementById('holdingSelect');
sel.innerHTML = Object.entries(R.strategies || {}).map(([key, s]) =>
  '<option value="' + esc(key) + '">' + esc(s.name) + ' · ' + freqLabel(s.rebalance) + '</option>').join('');
if ([...sel.options].some(o => o.value === 'vol_target_alpha|ME')) sel.value = 'vol_target_alpha|ME';
function renderHoldings() {
  const s = (R[scene] || {})[sel.value] || {};
  const rows = (s.holdings || []).map(h => '<tr><td>' + esc(h.ticker) + '</td><td>' + fmtPct(h.weight) +
    '</td><td>' + fmtUsd(h.amount) + '</td><td>' + fmtNum(h.price) + '</td><td>' + fmtNum(h.shares, 0) + '</td></tr>').join('');
  document.getElementById('holdingsTable').innerHTML =
    '<thead><tr><th>代码</th><th>目标权重</th><th>参考金额</th><th>参考价</th><th>参考股数</th></tr></thead><tbody>' +
    (rows || '<tr><td colspan="5">暂无持仓数据</td></tr>') + '</tbody>';
}

function kv(label, value, c) {
  return '<div class="kv"><span>' + label + '</span><b class="' + (c || '') + '">' + value + '</b></div>';
}
function renderPaper() {
  const s = (R.paper || {}).summary || {};
  document.getElementById('paper').innerHTML = Object.keys(s).length
    ? kv('总资产', fmtUsd(s.nav)) + kv('累计收益', fmtPct(s.total_return), cls(s.total_return)) +
      kv('相对 QQQ', fmtPct(s.excess_vs_qqq), cls(s.excess_vs_qqq)) +
      kv('运行交易日', (s.days == null ? '—' : s.days) + ' 天（至 ' + (s.last_date || '—') + '）') +
      kv('交易 / 累计成本', (s.trades == null ? '—' : s.trades) + ' 笔 / ' + fmtUsd(s.cost_total)) +
      kv('策略 · 频率', esc(s.strategy_key || '—') + ' · ' + freqLabel(s.rebalance_freq))
    : '<p class="hint">尚无模拟盘数据。</p>';
  const src = Object.entries(up.sources || {}).map(([k, v]) => k + ' ' + v).join('，') || '—';
  document.getElementById('update').innerHTML =
    kv('成功 / 总数', (up.ok == null ? '—' : up.ok) + ' / ' + (up.symbols == null ? '—' : up.symbols)) +
    kv('新增标的', up.new == null ? '—' : up.new) + kv('行情来源', esc(src)) +
    kv('失败标的', failed.length ? esc(failed.map(f => f.ticker).join('、')) : '无');
}

const sw = document.getElementById('sceneSwitch');
sw.innerHTML = SCENES.map(([k, label]) => '<button data-scene="' + k + '"' +
  (k === scene ? ' class="on"' : '') + '>' + label + '</button>').join('');
sw.addEventListener('click', e => {
  const b = e.target.closest('button[data-scene]'); if (!b) return;
  scene = b.dataset.scene;
  [...sw.children].forEach(x => x.classList.toggle('on', x === b));
  renderMetrics(); renderHoldings();
});
sel.addEventListener('change', renderHoldings);
renderMetrics(); renderHoldings(); renderPaper();
"""

HEAD = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>美股 ETF 选股策略日报</title>
<style>
"""

BODY = """</style>
</head>
<body>
<div class="wrap">
  <header>
    <div><p class="eyebrow">ETF STRATEGY DAILY</p><h1>美股 ETF 选股策略日报</h1>
      <p class="sub" id="subtitle"></p></div>
    <div class="stamp"><span id="panelDate"></span><small>最新行情日（交易日）</small></div>
  </header>
  <div class="status" id="status"></div>
  <section class="card">
    <div class="card-head"><h2>策略绩效</h2><div class="switch" id="sceneSwitch"></div></div>
    <p class="hint" id="sceneHint"></p>
    <div class="table-scroll"><table id="metricsTable"></table></div>
    <p class="foot" id="metricsFoot"></p>
  </section>
  <div class="grid">
    <section class="card">
      <div class="card-head"><h2>当期目标持仓</h2><select id="holdingSelect"></select></div>
      <p class="hint">按初始本金折算的最新目标组合，不是模拟盘实际成交持仓；选择策略与频率查看。</p>
      <div class="table-scroll"><table id="holdingsTable"></table></div>
    </section>
    <section class="card">
      <div class="card-head"><h2>模拟交易盘</h2></div>
      <div id="paper"></div><h3>数据更新</h3><div id="update"></div>
    </section>
  </div>
  <footer>行情来源 StockAnalysis（备用 Yahoo）｜历史回测不代表未来收益，本页仅供研究，不构成投资建议。</footer>
</div>
<script id="report" type="application/json">"""

TAIL = """</script>
<script>
"""

END = """</script>
</body>
</html>
"""


def build() -> tuple[int, str]:
    report = json.loads(cfg.LATEST_REPORT.read_text(encoding="utf-8"))
    view = {**report, "display": {
        "generated_at": timefmt.beijing(report.get("generated_at")),
        "finished": timefmt.beijing((report.get("update") or {}).get("finished")),
    }}
    payload = json.dumps(view, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    html = HEAD + CSS + BODY + payload + TAIL + JS + END
    out = cfg.ROOT / "docs" / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return len(html.encode("utf-8")), str(out)


if __name__ == "__main__":
    size, path = build()
    print(f"静态日报已生成：{path}（{size / 1024:.1f} KB）")
