"""生成 BTC/ETH 双币模拟盘 HTML 看板（单文件、零外部依赖，可直接双击打开）。

数据源：
  outputs/paper/state.json    当前持仓/现金/上次周期
  outputs/paper/equity.csv    每周期权益曲线
  outputs/paper/trades.csv    已平仓交易
  outputs/paper/signals.csv   每周期信号
  outputs/paper/reference.json 回测基准（可选）
  OKX 公共接口（ticker/4H K线/资金费率；失败时用 state 里缓存）
输出：
  deliverables/live_dashboard.html
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timedelta, timezone
from html import escape
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "outputs", "paper")
OUT = os.path.join(ROOT, "deliverables", "live_dashboard.html")
CST = timezone(timedelta(hours=8))

EXIT_PLAN = {
    "S1": "止损3ATR / 移动止损5ATR",
    "S2": "止损2.5ATR / 时间止盈24根(4天) / 跌破EMA20离场",
    "S3": "止损3ATR / 移动止损5ATR",
    "S4": "止损3.5ATR / 移动止损8ATR / 动量轮出",
}
TP_TXT = {"S1": "移动止损", "S2": "时间止盈(4天)", "S3": "移动止损", "S4": "移动止损(8ATR)"}

COLORS = dict(up="#e5484d", down="#2f9e6e", blue="#3b82f6", gray="#8b949e",
              bg="#0f1420", panel="#171e2e", line="#252d40", text="#e6edf3", muted="#9aa4b2")


def _read_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _load_json(path: str, default):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return default
    return default


def fetch_market(symbols: List[str]) -> Dict[str, dict]:
    """OKX 公共行情；失败返回 {}（调用方用缓存兜底）。"""
    out = {}
    try:
        import urllib.request
        def get(path, params=""):
            url = f"https://www.okx.com{path}{params}"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as r:
                return json.loads(r.read().decode())
        for s in symbols:
            t = get("/api/v5/market/ticker", f"?instId={s}-USDT")["data"][0]
            fr = get("/api/v5/public/funding-rate", f"?instId={s}-USDT-SWAP").get("data", [{}])[0]
            ks = get("/api/v5/market/candles", f"?instId={s}-USDT&bar=4H&limit=120").get("data", [])
            closes = [float(k[4]) for k in ks if k[8] == "1"][::-1]
            out[s] = dict(last=float(t["last"]), open24h=float(t["open24h"]),
                          high24h=float(t["high24h"]), low24h=float(t["low24h"]),
                          vol24h=float(t.get("volCcy24h") or 0),
                          funding=float(fr.get("fundingRate") or 0.0),
                          closes=closes[-60:])
    except Exception as e:  # noqa: BLE001
        print(f"[dashboard] OKX 行情获取失败，用缓存: {e}")
    return out


# ---------------------------------------------------------------- SVG 图


def signal_levels(symbols: List[str]) -> Dict[str, dict]:
    """计算 S2 4H 的下一个信号触发价位（基于已收盘 4H K 线，前 40 根高低点）。"""
    import urllib.request

    def candles(sym):
        url = f"https://www.okx.com/api/v5/market/candles?instId={sym}-USDT&bar=4H&limit=300"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read().decode())["data"]
        rows = [x for x in data if x[8] == "1"]
        rows.sort(key=lambda x: int(x[0]))
        return pd.DataFrame([dict(high=float(x[2]), low=float(x[3]), close=float(x[4])) for x in rows])

    out = {}
    try:
        frames = {s: candles(s) for s in symbols}
        btc = frames.get("BTC")
        if btc is None or len(btc) < 120:
            return {}
        bull = bool(btc["close"].iloc[-1] > btc["close"].ewm(span=100, adjust=False).mean().iloc[-1])
        for sym in symbols:
            df = frames.get(sym)
            if df is None or len(df) < 60:
                continue
            c = df["close"]
            e20 = c.ewm(span=20, adjust=False).mean().iloc[-1]
            e60 = c.ewm(span=60, adjust=False).mean().iloc[-1]
            e100 = c.ewm(span=100, adjust=False).mean().iloc[-1]
            hi40 = float(df["high"].rolling(40).max().iloc[-1])
            lo40 = float(df["low"].rolling(40).min().iloc[-1])
            price = float(c.iloc[-1])
            trend_up = bool(e20 > e60)
            out[sym] = dict(price=price, close=price, e20=float(e20), e60=float(e60), e100=float(e100),
                            trend_up=trend_up, bull=bull,
                            long_trig=hi40, short_trig=lo40,
                            long_dist=hi40 / price - 1, short_dist=lo40 / price - 1,
                            long_ok=bool(trend_up and bull), short_ok=bool((not trend_up) and (not bull)))
    except Exception as e:  # noqa: BLE001
        print(f"[dashboard] 信号价位计算失败: {e}")
        return {}
    return out


def svg_equity_and_dd(eq: pd.DataFrame, width: int = 1180) -> str:
    if eq.empty or len(eq) < 2:
        return '<div class="empty">暂无权益数据（模拟盘运行满 2 个周期后显示）</div>'
    eq = eq.reset_index(drop=True)
    equity = eq["equity"].astype(float).values
    peak = np.maximum.accumulate(equity)
    dd = (equity / peak - 1.0) * 100.0
    n = len(equity)
    h1, h2 = 300, 130
    ml, mr, mt, mb = 66, 16, 18, 26

    def x(i):
        return ml + (width - ml - mr) * (i / max(n - 1, 1))

    lo, hi = float(equity.min()), float(equity.max())
    pad = (hi - lo) * 0.08 or 1.0
    lo, hi = lo - pad, hi + pad

    def y1(v):
        return mt + (h1 - mt - mb) * (1 - (v - lo) / (hi - lo))

    pts = " ".join(f"{x(i):.1f},{y1(v):.1f}" for i, v in enumerate(equity))
    area = f"{ml},{h1-mb} " + pts + f" {x(n-1):.1f},{h1-mb}"
    grid = []
    for g in range(1, 5):
        v = lo + (hi - lo) * g / 5
        yy = y1(v)
        grid.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{width-mr}" y2="{yy:.1f}" stroke="{COLORS["line"]}" stroke-width="1"/>'
                    f'<text x="{ml-8}" y="{yy+4:.1f}" fill="{COLORS["muted"]}" font-size="11" text-anchor="end">{v:,.0f}</text>')
    # 回撤
    lo2, hi2 = float(dd.min()), 0.0
    pad2 = (hi2 - lo2) * 0.12 or 1.0
    lo2 -= pad2

    def y2(v):
        return h1 + mt + (h2 - 2 * mb) * (1 - (v - lo2) / (hi2 - lo2))

    dpts = " ".join(f"{x(i):.1f},{y2(v):.1f}" for i, v in enumerate(dd))
    darea = f"{ml},{y2(0):.1f} " + dpts + f" {x(n-1):.1f},{y2(0):.1f}"
    g2 = []
    for frac in (0.25, 0.5, 0.75, 1.0):
        v = lo2 * frac
        yy = y2(v)
        g2.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{width-mr}" y2="{yy:.1f}" stroke="{COLORS["line"]}" stroke-width="1"/>'
                  f'<text x="{ml-8}" y="{yy+4:.1f}" fill="{COLORS["muted"]}" font-size="11" text-anchor="end">{v:.0f}%</text>')
    start_lbl = str(eq["time_utc"].iloc[0])[:16].replace("T", " ")
    end_lbl = str(eq["time_utc"].iloc[-1])[:16].replace("T", " ")
    return f'''<svg viewBox="0 0 {width} {h1 + h2 + 8}" width="100%" xmlns="http://www.w3.org/2000/svg">
  {''.join(grid)}
  <polygon points="{area}" fill="{COLORS['blue']}22"/>
  <polyline points="{pts}" fill="none" stroke="{COLORS['blue']}" stroke-width="2.2"/>
  <text x="{ml}" y="12" fill="{COLORS['muted']}" font-size="12">组合权益（USDT）</text>
  <text x="{ml}" y="{h1 + mt + 2}" fill="{COLORS['muted']}" font-size="12">回撤（%）</text>
  {''.join(g2)}
  <polygon points="{darea}" fill="{COLORS['up']}22"/>
  <polyline points="{dpts}" fill="none" stroke="{COLORS['up']}" stroke-width="1.6"/>
  <text x="{ml}" y="{h1 + h2 + 2}" fill="{COLORS['muted']}" font-size="11">{start_lbl} UTC</text>
  <text x="{width-mr}" y="{h1 + h2 + 2}" fill="{COLORS['muted']}" font-size="11" text-anchor="end">{end_lbl} UTC</text>
</svg>'''


def svg_log_curve(df: pd.DataFrame, width: int = 1180, height: int = 300) -> str:
    """回测参考曲线（对数坐标）。df 首列为时间（可解析），含 equity 列。"""
    if df is None or df.empty:
        return '<div class="empty">暂无回测参考数据</div>'
    d = df.copy()
    tcol = None
    for c in d.columns:
        if c.lower() in ("datetime", "time_utc", "dt", "unnamed: 0", "index"):
            tcol = c
            break
    if tcol is None:
        tcol = d.columns[0]
    d[tcol] = pd.to_datetime(d[tcol], errors="coerce", utc=True)
    d = d.dropna(subset=[tcol]).set_index(tcol)
    v = d["equity"].astype(float).values
    if len(v) < 2:
        return '<div class="empty">暂无回测参考数据</div>'
    lv = np.log10(np.maximum(v, 1e-6))
    n = len(lv)
    ml, mr, mt, mb = 66, 16, 16, 26

    def x(i):
        return ml + (width - ml - mr) * (i / max(n - 1, 1))

    lo, hi = float(lv.min()), float(lv.max())
    pad = (hi - lo) * 0.06 or 0.1
    lo, hi = lo - pad, hi + pad

    def y(val):
        return mt + (height - mt - mb) * (1 - (val - lo) / (hi - lo))

    pts = " ".join(f"{x(i):.1f},{y(val):.1f}" for i, val in enumerate(lv))
    grid = []
    for g in range(1, 5):
        val = lo + (hi - lo) * g / 5
        yy = y(val)
        grid.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{width-mr}" y2="{yy:.1f}" stroke="{COLORS["line"]}"/>'
                    f'<text x="{ml-8}" y="{yy+4:.1f}" fill="{COLORS["muted"]}" font-size="11" text-anchor="end">{10**val:,.0f}</text>')
    t0 = d.index[0].strftime("%Y-%m")
    t1 = d.index[-1].strftime("%Y-%m")
    return f'''<svg viewBox="0 0 {width} {height}" width="100%" xmlns="http://www.w3.org/2000/svg">
  {''.join(grid)}<polyline points="{pts}" fill="none" stroke="#a78bfa" stroke-width="1.8"/>
  <text x="{ml}" y="{height-6}" fill="{COLORS['muted']}" font-size="11">{t0}</text>
  <text x="{width-mr}" y="{height-6}" fill="{COLORS['muted']}" font-size="11" text-anchor="end">{t1}</text>
</svg>'''


def svg_monthly_bars(monthly: pd.DataFrame, width: int = 560) -> str:
    if monthly.empty:
        return '<div class="empty">暂无月度数据</div>'
    vals = monthly["ret"].astype(float).values * 100
    labels = monthly["month"].tolist()
    n = len(vals)
    h, ml, mr, mt, mb = 240, 48, 12, 20, 40
    lo, hi = min(vals.min(), 0), max(vals.max(), 0)
    rng = (hi - lo) or 1
    bw = (width - ml - mr) / max(n, 1) * 0.62

    def y(v):
        return mt + (h - mt - mb) * (1 - (v - lo) / rng)

    parts = [f'<line x1="{ml}" y1="{y(0):.1f}" x2="{width-mr}" y2="{y(0):.1f}" stroke="{COLORS["line"]}"/>']
    for g in range(1, 4):
        v = lo + rng * g / 4
        parts.append(f'<line x1="{ml}" y1="{y(v):.1f}" x2="{width-mr}" y2="{y(v):.1f}" stroke="{COLORS["line"]}" stroke-width="0.6"/>'
                     f'<text x="{ml-6}" y="{y(v)+4:.1f}" fill="{COLORS["muted"]}" font-size="10" text-anchor="end">{v:.0f}%</text>')
    for i, (v, lb) in enumerate(zip(vals, labels)):
        cx = ml + (width - ml - mr) * (i + 0.5) / n
        top = min(y(v), y(0))
        hh = max(abs(y(v) - y(0)), 1)
        color = COLORS["up"] if v >= 0 else COLORS["down"]
        parts.append(f'<rect x="{cx-bw/2:.1f}" y="{top:.1f}" width="{bw:.1f}" height="{hh:.1f}" rx="2" fill="{color}"/>')
        if n <= 14 or i % max(n // 12, 1) == 0:
            parts.append(f'<text x="{cx:.1f}" y="{h-12}" fill="{COLORS["muted"]}" font-size="9" text-anchor="middle">{lb[2:]}</text>')
    return f'<svg viewBox="0 0 {width} {h}" width="100%" xmlns="http://www.w3.org/2000/svg">{"".join(parts)}</svg>'


def svg_spark(closes: List[float], width=250, height=54, color=None) -> str:
    if not closes or len(closes) < 2:
        return ""
    v = np.asarray(closes, dtype=float)
    lo, hi = float(v.min()), float(v.max())
    rng = (hi - lo) or 1
    pts = " ".join(f"{8 + (width-16)*i/(len(v)-1):.1f},{height-6-(height-12)*(x-lo)/rng:.1f}"
                   for i, x in enumerate(v))
    c = color or (COLORS["up"] if v[-1] >= v[0] else COLORS["down"])
    return f'<svg viewBox="0 0 {width} {height}" width="100%" xmlns="http://www.w3.org/2000/svg"><polyline points="{pts}" fill="none" stroke="{c}" stroke-width="1.8"/></svg>'


# ---------------------------------------------------------------- HTML
def _fmt(v, nd=2, suffix=""):
    try:
        return f"{float(v):,.{nd}f}{suffix}"
    except Exception:
        return "-"


def build() -> str:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    state = _load_json(os.path.join(PAPER, "state.json"), {})
    eq = _read_csv(os.path.join(PAPER, "equity.csv"))
    trades = _read_csv(os.path.join(PAPER, "trades.csv"))
    signals = _read_csv(os.path.join(PAPER, "signals.csv"))
    bt_eq = _read_csv(os.path.join(PAPER, "backtest_equity.csv"))
    bt_m = _read_csv(os.path.join(PAPER, "backtest_monthly.csv"))
    ref = _load_json(os.path.join(PAPER, "reference.json"), {})
    symbols = state.get("symbols", ["BTC", "ETH"])
    mkt = fetch_market(symbols)

    # ---- 基础数字
    init_total = 5000.0
    equity_now = float(eq["equity"].iloc[-1]) if len(eq) else init_total
    cash = state.get("cash", {"4h": 3000.0, "1d": 2000.0})
    positions = state.get("positions", {})
    prices = {s: (mkt.get(s, {}).get("last") or state.get("last_market", {}).get(s, {}).get("price", 0.0))
              for s in symbols}
    total_ret = equity_now / init_total - 1.0
    peak = float(state.get("peak_equity") or max(equity_now, init_total))
    live_dd = equity_now / peak - 1.0 if peak > 0 else 0.0
    today_pnl = 0.0
    if len(eq) >= 2:
        today_pnl = float(eq["equity"].iloc[-1]) - float(eq["equity"].iloc[-2])
    # 月度
    monthly = pd.DataFrame()
    if len(eq) >= 2:
        d = eq.copy()
        d["dt"] = pd.to_datetime(d["time_utc"], utc=True)
        m = d.set_index("dt")["equity"].resample("ME").last()
        ret = m.pct_change().dropna()
        monthly = pd.DataFrame({"month": [x.strftime("%Y-%m") for x in ret.index], "ret": ret.values})
    # 昨日权益
    last_cycle = state.get("last_cycle_utc") or "—"
    last_cycle_cst = "—"
    if last_cycle not in ("—", None):
        try:
            last_cycle_cst = pd.Timestamp(last_cycle).tz_convert("Asia/Shanghai").strftime("%Y-%m-%d %H:%M")
        except Exception:
            last_cycle_cst = str(last_cycle)[:16]
    nxt = datetime.now(CST)
    hours = [0, 4, 8, 12, 16, 20]
    nxt = nxt.replace(minute=5, second=0, microsecond=0)
    while nxt.hour not in hours or nxt <= datetime.now(CST):
        nxt += timedelta(hours=1)
    nxt = nxt.replace(hour=(nxt.hour // 4) * 4)

    # ---- 卡片
    def card(label, value, sub="", tone=""):
        return f'''<div class="card {tone}"><div class="k">{escape(label)}</div>
        <div class="v">{value}</div><div class="s">{escape(sub)}</div></div>'''

    cards = [
        card("总权益 (USDT)", _fmt(equity_now), f"初始 {init_total:,.0f} · 累计 {total_ret*100:+.2f}%", "big"),
        card("最近一周期盈亏", f"{today_pnl:+,.2f} U", "按最新一根 4H K 线计算"),
        card("实盘最大回撤", f"{live_dd*100:.2f}%", f"峰值 {peak:,.0f} U", "warn" if live_dd < -0.2 else ""),
        card("持仓数", str(len(positions)), f"4h子账户现金 {cash.get('4h',0):,.0f} · 1d {cash.get('1d',0):,.0f}"),
        card("运行周期", str(state.get("cycle_count", 0)), f"上次更新 {last_cycle_cst} (UTC+8)", ""),
        card("模式 / 参数档", f"模拟盘 · {escape(str(state.get('profile',' — ')))}", "真实 OKX 行情 + 本地撮合"),
    ]

    # ---- 持仓表（含开单名义价值/保证金/风险，方便按 U 换算）
    if positions:
        rows = []
        for k, p in positions.items():
            px = prices.get(p["symbol"], p.get("entry_price", 0))
            qty = float(p.get("qty", 0) or 0)
            entry = float(p.get("entry_price", 0) or 0)
            lev = float(p.get("leverage", 0) or 0)
            notional = qty * entry
            margin = notional / lev if lev else 0.0
            risk_amt = float(p.get("risk_amount", 0) or 0)
            upnl = (px - p["entry_price"]) * p["qty"] * p["direction"] if px else 0
            tp = float(p.get("tp", 0) or 0)
            strat = str(p.get("strategy", ""))
            hold_max = int(p.get("hold_max", 0) or 0)
            bars_held = int(p.get("bars_held", 0) or 0)
            if tp:
                tp_txt = _fmt(tp, 6)
            elif strat == "S2" and hold_max:
                tp_txt = f"时间止盈(剩{max(hold_max - bars_held, 0)}根)"
            elif float(p.get("trail_dist", 0) or 0) > 0:
                tp_txt = "移动止损"
            else:
                tp_txt = TP_TXT.get(strat, "—")
            exit_plan = EXIT_PLAN.get(strat, "—")
            rows.append(f'''<tr><td>{escape(k)}</td><td>{escape(p["symbol"])}</td>
            <td class="{'up' if p['direction']>0 else 'down'}">{'多' if p['direction']>0 else '空'}</td>
            <td>{_fmt(qty,4)}</td><td>{_fmt(entry,6)}</td><td>{_fmt(px,6)}</td>
            <td>{_fmt(p['stop'],6)}</td><td>{tp_txt}</td><td class="sub">{escape(exit_plan)}</td>
            <td><b>{notional:,.0f}</b></td><td>{margin:,.0f}</td><td>{risk_amt:,.0f}</td>
            <td class="{'up' if upnl>=0 else 'down'}">{upnl:+,.2f}</td><td>{_fmt(lev,0)}x</td>
            <td>{escape(str(p.get('entry_time',''))[:16])}</td></tr>''')
        pos_html = ('<table><thead><tr><th>仓位</th><th>币</th><th>方向</th><th>数量</th><th>开仓价</th><th>现价</th>'
                    '<th>止损</th><th>止盈</th><th>离场规则</th><th>开单名义(U)</th><th>保证金(U)</th><th>风险(U)</th>'
                    '<th>浮盈(U)</th><th>杠杆</th><th>开仓时间</th></tr></thead><tbody>' + "".join(rows) + '</tbody></table>'
                    '<div class="sub" style="margin-top:6px">名义价值 = 数量 × 开仓价；保证金 = 名义价值 ÷ 杠杆；风险 = 触发止损的亏损额。'
                    '若只想看 BTC/ETH 的 U 敞口，直接看「开单名义(U)」列即可。</div>')
    else:
        pos_html = '<div class="empty">当前无持仓（等待信号）</div>'

    # ---- 最近成交
    if len(trades):
        t = trades.tail(15).iloc[::-1]
        rows = []
        for _, r in t.iterrows():
            pnl = float(r.get("net_pnl", 0) or 0)
            rows.append(f'''<tr><td>{escape(str(r.get('exit_time',''))[:16])}</td><td>{escape(str(r.get('strategy','')))}</td>
            <td>{escape(str(r.get('symbol','')))}</td><td class="{'up' if int(r.get('direction',1))>0 else 'down'}">{'多' if int(r.get('direction',1))>0 else '空'}</td>
            <td>{_fmt(r.get('qty'),4)}</td><td>{_fmt(r.get('entry_price'),6)}</td><td>{_fmt(r.get('exit_price'),6)}</td>
            <td class="{'up' if pnl>=0 else 'down'}">{pnl:+,.2f}</td><td>{escape(str(r.get('reason','')))}</td></tr>''')
        trade_html = '<table><thead><tr><th>平仓时间</th><th>策略</th><th>币</th><th>方向</th><th>数量</th><th>开仓价</th><th>平仓价</th><th>净盈亏(U)</th><th>原因</th></tr></thead><tbody>' + "".join(rows) + '</tbody></table>'
    else:
        trade_html = '<div class="empty">暂无已平仓交易</div>'

    # ---- 最新信号
    if len(signals):
        s = signals.tail(12).iloc[::-1]
        rows = []
        for _, r in s.iterrows():
            rows.append(f'''<tr><td>{escape(str(r.get('timeframe','')))}</td><td>{escape(str(r.get('strategy','')))}</td>
            <td>{escape(str(r.get('symbol','')))}</td><td>{escape(str(r.get('action','')))}</td>
            <td>{_fmt(r.get('ref_price'),6)}</td><td>{_fmt(r.get('stop'),6) if r.get('stop')==r.get('stop') else '-'}</td>
            <td>{_fmt(r.get('tp'),6) if str(r.get('tp','')) not in ('','nan') else '-'}</td>
            <td>{escape(str(r.get('note','')))}</td></tr>''')
        sig_html = '<table><thead><tr><th>周期</th><th>策略</th><th>币</th><th>动作</th><th>参考价</th><th>止损</th><th>止盈</th><th>备注</th></tr></thead><tbody>' + "".join(rows) + '</tbody></table>'
    else:
        sig_html = '<div class="empty">暂无信号记录</div>'

    # ---- 参考币种（不下单）
    watch = state.get("watch", []) or []
    if watch:
        rows = []
        for w in watch:
            sig = str(w.get("signal", "无"))
            cls = "up" if "多" in sig else ("down" if "空" in sig else "")
            rows.append(f'''<tr><td><b>{escape(str(w.get("symbol")))}</b></td>
            <td>{_fmt(w.get("price"),4)}</td><td class="{"up" if (w.get("chg24_pct") or 0)>=0 else "down"}">{_fmt(w.get("chg24_pct"),2,"%")}</td>
            <td>{escape(str(w.get("state_4h","")))} <span class="tag">({w.get("score_4h","")})</span></td>
            <td>{escape(str(w.get("state_1d","")))} <span class="tag">({w.get("score_1d","")})</span></td>
            <td>{_fmt(w.get("adx14"),1)}</td><td>{_fmt(w.get("atr_pct"),2)}%</td>
            <td>{_fmt((w.get("funding_8h") or 0)*100,4)}%</td>
            <td class="{cls}">{escape(sig)}</td></tr>''')
        watch_html = ('<table><thead><tr><th>币种</th><th>现价</th><th>24h</th><th>4H 状态(评分)</th><th>1D 状态(评分)</th>'
                      '<th>ADX14</th><th>ATR%</th><th>资金费/8h</th><th>策略参考信号（仅参考）</th></tr></thead><tbody>'
                      + "".join(rows) + '</tbody></table>')
    else:
        watch_html = '<div class="empty">参考币种数据将在下一次 4H 周期（自动任务）后出现</div>'

    # ---- 行情卡
    mkt_cards = []
    for s in symbols:
        m = mkt.get(s, {})
        lm = state.get("last_market", {}).get(s, {})
        px = m.get("last") or lm.get("price")
        chg = (m["last"] / m["open24h"] - 1) * 100 if m.get("open24h") else (lm.get("chg24") or 0)
        fund = m.get("funding", lm.get("funding_8h", 0)) * 100
        spark = svg_spark(m.get("closes", []))
        mkt_cards.append(f'''<div class="mkt"><div class="mkt-h"><b>{escape(s)}/USDT</b>
        <span class="{'up' if chg>=0 else 'down'}">{_fmt(px,2)} ({chg:+.2f}%)</span></div>
        {spark}<div class="mkt-f">资金费/8h：{fund:+.4f}% · 24h量：{_fmt(m.get('vol24h',0)/1e6,1)}M USDT</div></div>''')

    # ---- 开单记录（含止盈止损；来自 signals.csv + 当前持仓状态）
    def _sig_num(note, key):
        m = re.search(key + r"=([0-9.,]+)", note)
        return float(m.group(1).replace(",", "")) if m else None

    if len(signals):
        open_keys = set(positions.keys())
        rows = []
        for _, r in signals.tail(80).iloc[::-1].iterrows():
            if "开" not in str(r.get("action", "")):
                continue  # 开单记录只列开仓（开多/开空），离场记录见「最新信号」/「已平仓交易」
            note = str(r.get("note", ""))
            qty = _sig_num(note, "qty")
            notional = _sig_num(note, "名义")
            lev = _sig_num(note, "杠杆")
            risk = _sig_num(note, "风险")
            margin = notional / lev if (notional and lev) else None
            ts = r.get("cycle_ts")
            try:
                tstr = datetime.fromtimestamp(int(ts) / 1000, CST).strftime("%Y-%m-%d %H:%M")
            except Exception:
                tstr = str(ts)
            key = f"{r.get('strategy')}|{r.get('symbol')}"
            status = "持仓中" if key in open_keys else "已结束/未成交"
            tp = r.get("tp")
            strat_r = str(r.get("strategy", ""))
            tp_txt = TP_TXT.get(strat_r, "移动止损") if (tp is None or str(tp) in ("", "nan")) else _fmt(float(tp), 6)
            stop = r.get("stop")
            stop_txt = "-" if (stop is None or str(stop) in ("", "nan")) else _fmt(float(stop), 6)
            d = int(r.get("direction", 0) or 0)
            rows.append(f'''<tr><td>{escape(tstr)}</td><td>{escape(str(r.get("timeframe","")))}</td>
            <td>{escape(str(r.get("strategy","")))}</td><td>{escape(str(r.get("symbol","")))}</td>
            <td class="{'up' if d>0 else 'down'}">{'多' if d>0 else '空'}</td>
            <td>{_fmt(r.get("ref_price"),6)}</td><td>{stop_txt}</td><td>{tp_txt}</td>
            <td>{(f"{qty:.4f}" if qty is not None else "-")}</td>
            <td>{(f"{notional:,.0f}" if notional is not None else "-")}</td>
            <td>{(f"{lev:.0f}x" if lev is not None else "-")}</td>
            <td>{(f"{margin:,.0f}" if margin is not None else "-")}</td>
            <td>{(f"{risk:,.0f}" if risk is not None else "-")}</td>
            <td>{escape(status)}</td></tr>''')
        orders_html = ('<table><thead><tr><th>开单时间</th><th>周期</th><th>策略</th><th>币</th><th>动作</th><th>开单价</th>'
                       '<th>止损</th><th>止盈</th><th>数量</th><th>名义价值(U)</th><th>杠杆</th><th>保证金(U)</th><th>风险(U)</th><th>状态</th>'
                       '</tr></thead><tbody>' + "".join(rows) + '</tbody></table>'
                       '<div class="sub" style="margin-top:6px">记录每次开单的止盈止损与 U 口径仓位；已平仓明细见下方「最近已平仓交易」。止损=触发价，止盈列显示各策略的实际离场方式（S2 时间止盈/EMA20 离场，S4 移动止损/动量轮出）。</div>')
    else:
        orders_html = '<div class="empty">暂无开单记录（下一个信号后出现）</div>'

    # ---- 基准卡
    bt = ref.get("backtest", {})
    annual = bt.get("annual", {}) or {}
    annual_rows = "".join(
        f'<tr><td>{escape(str(k))}</td><td>{escape(str(v))}</td></tr>' for k, v in annual.items())
    ref_html = f'''<table><thead><tr><th>回测基准（{escape(str(ref.get('label','双币激进档')))}）</th><th>数值</th></tr></thead>
    <tbody>
    <tr><td>回测区间 / 标的</td><td>{escape(str(bt.get('period','—')))} · BTC+ETH</td></tr>
    <tr><td>月均收益（算术 / 复利）</td><td>{bt.get('monthly_mean','—')} / {bt.get('monthly_compound','—')}</td></tr>
    <tr><td>最大回撤 / Sharpe</td><td>{bt.get('max_drawdown','—')} / {bt.get('sharpe','—')}</td></tr>
    <tr><td>单笔风险（4h / 1d 子账户）</td><td>{bt.get('risk_4h','—')} U / {bt.get('risk_1d','—')} U</td></tr>
    <tr><td>杠杆上限 / 实际动态杠杆</td><td>15x / 2–13x（按止损距离）</td></tr>
    <tr><td>最近 24 个月警示</td><td>{escape(str(bt.get('recent_warning','—')))}</td></tr>
    </tbody></table>'''

    # ---- 因子面板（只观测，不参与下单；2026-12-03 起观察 5 周）
    factor_html = ""
    try:
        import glob as _glob
        _snaps = sorted(_glob.glob(os.path.join(ROOT, "outputs", "factors", "snapshot_*.json")))
        if _snaps:
            fac = _load_json(_snaps[-1], {})
            comp = float(fac.get("composite", 0) or 0)
            reg = fac.get("regime", {}) or {}
            groups = fac.get("groups", {}) or {}
            factors = fac.get("factors", []) or []
            gcards = []
            for gname, g in groups.items():
                gs = float(g.get("score", 0) or 0)
                gcards.append('<div class="card"><div class="k">' + escape(str(gname)) +
                              '</div><div class="v ' + ("up" if gs >= 0 else "down") + '" style="font-size:18px">' +
                              f"{gs:+.2f}" + '</div><div class="s">权重 ' + str(g.get("weight", "")) + '</div></div>')
            grid = "".join(gcards)
            top = sorted(factors, key=lambda x: -abs(float(x.get("weight", 0) or 0) * float(x.get("score", 0) or 0)))[:6]
            rows = []
            for t in top:
                sc = float(t.get("score", 0) or 0)
                det = t.get("detail") or {}
                note = det.get("note") or det.get("source") or det.get("error") or ""
                rows.append('<tr><td>' + escape(str(t.get("name"))) + '</td><td>' + str(t.get("weight", "")) +
                            '</td><td class="' + ("up" if sc > 0 else "down") + '">' + f"{sc:+.1f}" +
                            '</td><td>' + escape(str(note))[:36] + '</td></tr>')
            generated = str(fac.get("generated_at", ""))[:16].replace("T", " ")
            factor_html = (
                '<div class="panel"><h2>因子面板（只观测 · 不影响下单 · 观察 5 周后接入风控与推送）</h2>'
                '<div class="grid" style="grid-template-columns:repeat(4,1fr);margin-bottom:12px">'
                '<div class="card big"><div class="k">因子综合评分</div><div class="v ' +
                ("up" if comp >= 0 else "down") + f'">{comp:+.3f}</div><div class="s">区间 -1 ~ +1</div></div>'
                '<div class="card"><div class="k">市场状态</div><div class="v" style="font-size:18px">' +
                escape(str(reg.get("state", "-"))) + '</div><div class="s">5 档风险状态</div></div>'
                '<div class="card"><div class="k">建议风险系数</div><div class="v" style="font-size:18px">' +
                str(reg.get("risk_multiplier", "-")) + '</div><div class="s">第二阶段才接入</div></div>'
                '<div class="card"><div class="k">快照时间</div><div class="v" style="font-size:15px">' +
                escape(generated) + '</div><div class="s">UTC+8 · 5 周后参与风控</div></div></div>'
                '<div class="grid" style="grid-template-columns:repeat(6,1fr);margin-bottom:12px">' + grid + '</div>'
                '<div class="row2"><div class="panel"><h2>影响最大的 6 个因子（|权重×分数|）</h2>'
                '<table><thead><tr><th>因子</th><th>权重</th><th>分数</th><th>读数/备注</th></tr></thead><tbody>' +
                "".join(rows) + '</tbody></table></div>'
                '<div class="panel"><h2>说明</h2><div style="font-size:12px;line-height:1.7;color:#9aa4b2">'
                '本面板来自 <code>code/factor_snapshot.py</code> 的每日因子快照（6 组 23 因子，权重合计 100）。<br/>'
                '当前阶段：<b>只观测</b>，不修改策略参数、不影响任何下单。<br/>'
                '2026-12-03 起观察 <b>5 周</b>（约 2027-01-07），届时按计划接入：<br/>'
                '① 日报/看板推送因子面板；② 单笔风险 × 风险系数（下限 0.5）；③ FOMC/CPI/NFP 事件窗口闸门。<br/>'
                '详见 <code>deliverables/因子研究报告.md</code>。</div></div></div>'
                '<div class="sub">因子快照文件：outputs/factors/' + escape(os.path.basename(_snaps[-1])) + '</div></div>')
    except Exception as e:  # noqa: BLE001
        factor_html = '<div class="panel"><h2>因子面板</h2><div class="empty">因子快照暂不可用：' + escape(str(e)) + '</div></div>'


    # ---- 信号图例 + 当前触发价位
    signal_html = ""
    try:
        lv = signal_levels(symbols)
        if lv:
            srows = []
            for sym in symbols:
                d = lv.get(sym)
                if not d:
                    continue
                live = (mkt.get(sym) or {}).get("last") or d["price"]
                lp = (d["long_trig"] / live - 1) * 100
                sp = (d["short_trig"] / live - 1) * 100
                trend_txt = "多头排列" if d["trend_up"] else "空头排列"
                filt_txt = "多头市场" if d["bull"] else "空头市场"
                allow = []
                if d["long_ok"]:
                    allow.append("可做多（需 4H 收盘上破多头触发价）")
                if d["short_ok"]:
                    allow.append("可做空（需 4H 收盘下破空头触发价）")
                allow_txt = " / ".join(allow) if allow else "条件不满足，等待"
                srows.append(
                    f'<tr><td><b>{escape(sym)}</b></td><td>{live:,.2f}</td>'
                    f'<td class="{"up" if d["trend_up"] else "down"}">{trend_txt}</td><td>{filt_txt}</td>'
                    f'<td class="up">{d["long_trig"]:,.0f}<br><span class="tag">距 {lp:+.2f}%</span></td>'
                    f'<td class="down">{d["short_trig"]:,.0f}<br><span class="tag">距 {sp:+.2f}%</span></td>'
                    f'<td>{allow_txt}</td></tr>')
            _now = datetime.now(timezone.utc)
            _next_ts = (int(_now.timestamp() // 14400) + 1) * 14400
            nxt4 = datetime.fromtimestamp(_next_ts, tz=timezone.utc)
            nxt_txt = (nxt4 + timedelta(hours=8)).strftime("%m-%d %H:%M")
            signal_html = (
                '<div class="panel"><h2>信号图例 + 当前触发价位（S2 4H · 收盘确认后才算信号）</h2>'
                '<div style="font-size:12px;line-height:1.8;color:#9aa4b2;margin-bottom:8px">'
                '<b class="up">多头信号</b>：4H 收盘 &gt; 前 40 根最高价（多头触发价）且 EMA20&gt;EMA60 且 BTC&gt;EMA100；'
                '<b class="down">空头信号</b>：4H 收盘 &lt; 前 40 根最低价（空头触发价）且 EMA20&lt;EMA60 且 BTC&lt;EMA100。'
                'S4（1D）：30 日动量排名第一且动量&gt;0，只开多。信号确认后下一根开盘成交；盘中价格穿过不算。'
                '</div>'
                '<table><thead><tr><th>币</th><th>现价</th><th>4H 趋势</th><th>大盘过滤</th>'
                '<th>多头触发价（距现价）</th><th>空头触发价（距现价）</th><th>当前可触发方向</th></tr></thead>'
                '<tbody>' + "".join(srows) + '</tbody></table>'
                f'<div class="foot">下次 4H 收盘评估：约 {nxt_txt}（UTC+8）｜数据：OKX 已收盘 4H K 线（前 40 根高低点）+ 实时价</div></div>')
    except Exception as e:  # noqa: BLE001
        print(f"[dashboard] 信号面板生成失败: {e}")

    html = f'''<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"/>
<meta http-equiv="refresh" content="600"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>BTC/ETH 主交易 + 参考币监测 · 量化模拟盘看板</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;background:#0f1420;color:#e6edf3;
font-family:"Microsoft YaHei","PingFang SC",system-ui,-apple-system,sans-serif}}
.wrap{{max-width:1240px;margin:0 auto;padding:22px 20px 40px}}
h1{{font-size:22px;margin:0 0 4px}} .sub{{color:#9aa4b2;font-size:12px;margin-bottom:16px}}
.badge{{display:inline-block;padding:2px 10px;border-radius:999px;background:#1d4ed8;color:#fff;font-size:12px;margin-left:8px}}
.grid{{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin-bottom:14px}}
@media(max-width:1000px){{.grid{{grid-template-columns:repeat(3,1fr)}}}} @media(max-width:640px){{.grid{{grid-template-columns:repeat(2,1fr)}}}}
.card{{background:#171e2e;border:1px solid #252d40;border-radius:12px;padding:12px 14px}}
.card .k{{color:#9aa4b2;font-size:12px}} .card .v{{font-size:20px;font-weight:700;margin:4px 0}}
.card .s{{color:#9aa4b2;font-size:11px}} .card.big .v{{font-size:26px;color:#7dd3fc}}
.card.warn .v{{color:#e5484d}}
.panel{{background:#171e2e;border:1px solid #252d40;border-radius:12px;padding:14px 16px;margin-bottom:14px}}
.panel h2{{font-size:14px;margin:0 0 10px;color:#cbd5e1;font-weight:600}}
.row{{display:grid;grid-template-columns:2.05fr 1fr;gap:14px}} @media(max-width:1000px){{.row{{grid-template-columns:1fr}}}}
.row2{{display:grid;grid-template-columns:1fr 1fr;gap:14px}} @media(max-width:1000px){{.row2{{grid-template-columns:1fr}}}}
table{{width:100%;border-collapse:collapse;font-size:12px}} th{{color:#9aa4b2;text-align:left;padding:6px 8px;border-bottom:1px solid #252d40;font-weight:500;white-space:nowrap}}
td{{padding:6px 8px;border-bottom:1px solid #1c2333;white-space:nowrap}} tr:hover td{{background:#1b2233}}
.up{{color:#e5484d}} .down{{color:#2f9e6e}}
.empty{{color:#9aa4b2;font-size:12px;padding:14px;text-align:center}}
.mkt{{display:grid;grid-template-columns:1fr 1fr;gap:12px}} .mkt-h{{display:flex;justify-content:space-between;font-size:13px}}
.mkt-f{{color:#9aa4b2;font-size:11px;margin-top:2px}}
.foot{{color:#9aa4b2;font-size:11px;line-height:1.7;margin-top:8px}}
.tag{{font-size:11px;color:#9aa4b2}} code{{color:#93c5fd}}
</style></head><body><div class="wrap">
<h1>BTC/ETH 主交易 · 4 币种监测 · 量化模拟盘<span class="badge">PAPER 模拟盘</span></h1>
<div class="sub">交易标的：BTC、ETH（开仓）｜ 参考标的：BNB、OKB、SOL（仅趋势监测，不开仓）· 真实 OKX 行情 + 本地撮合 · 每 4 小时自动更新 · 上次更新：{last_cycle_cst}（UTC+8）｜ 下次计划：{nxt.strftime('%Y-%m-%d %H:%M')}（UTC+8）</div>
<div class="grid">{''.join(cards)}</div>
{signal_html}
<div class="panel"><h2>模拟盘实时权益曲线与回撤（自 2026-12-02 起）</h2>{svg_equity_and_dd(eq)}</div>
<div class="panel"><h2>回测参考：BTC/ETH 双币档权益曲线（2019–2026，对数轴；用于对照，非实盘收益）</h2>{svg_log_curve(bt_eq)}</div>
<div class="row">
  <div class="panel"><h2>模拟盘月度收益（%）</h2>{svg_monthly_bars(monthly)}</div>
  <div class="panel"><h2>回测月度收益（%，参考）</h2>{svg_monthly_bars(bt_m)}</div>
</div>
<div class="row">
  <div class="panel"><h2>BTC / ETH 行情（OKX）</h2><div class="mkt">{''.join(mkt_cards)}</div>
  <div class="foot">行情卡数据来自 OKX 公共接口；4H 迷你图为最近 60 根收盘价。</div></div>
  <div class="panel"><h2>双币档回测年度收益</h2>
  <table><thead><tr><th>年份</th><th>收益</th></tr></thead><tbody>{annual_rows}</tbody></table>
  <div class="foot">月均算术 {ref.get('backtest',{}).get('monthly_mean','-')} / 复利 {ref.get('backtest',{}).get('monthly_compound','-')}；
  回撤 {ref.get('backtest',{}).get('max_drawdown','-')}（{ref.get('backtest',{}).get('dd_start','')}→{ref.get('backtest',{}).get('dd_end','')}）。</div></div>
</div>
<div class="panel"><h2>当前持仓（含浮盈）</h2>{pos_html}</div>
<div class="panel"><h2>最新信号（每周期记录）</h2>{sig_html}</div>
<div class="panel"><h2>开单记录（含止盈止损 · U 口径仓位）</h2>{orders_html}</div>
<div class="panel"><h2>最近已平仓交易</h2>{trade_html}</div>
<div class="panel"><h2>参考币种监测（BNB / OKB / SOL —— 仅参考趋势与策略信号，<b>不下单</b>）</h2>{watch_html}</div>
{factor_html}
<div class="row">
  <div class="panel"><h2>回测基准与参数</h2>{ref_html}</div>
  <div class="panel"><h2>模拟盘规则</h2>
    <table><tbody>
    <tr><td>分仓</td><td>4h 子账户 3,000U（<b>S2 波段突破</b>）· 1d 子账户 2,000U（<b>S4 动量轮动</b>）</td></tr>
    <tr><td>单笔风险</td><td>子账户权益 × 1% × risk_mult（激进档 2.8）</td></tr>
    <tr><td>执行规则</td><td>T 根收盘出信号 → <b>下一根 K 线开盘价成交</b>（与回测一致）；若开盘后 30 分钟内未运行则用市价兜底并在备注标注 market</td></tr>    <tr><td>定时节奏</td><td>每 4H 收盘后 5 分钟（UTC+8 00:05 / 04:05 / 08:05 / 12:05 / 16:05 / 20:05）</td></tr>
    <tr><td>止损/止盈</td><td>按 ATR 倍数；止损优先、移动止损按 bar 内高低点</td></tr>
    <tr><td>熔断</td><td>日亏 10% / 周亏 25% / 月回撤 45% 停止开新仓</td></tr>
    <tr><td>标的</td><td><b>交易：仅 BTC、ETH</b>；参考监测：BNB、OKB、SOL（不开仓）</td></tr><tr><td>策略</td><td>回测选型后的<b>波段组</b>：S2（4h 突破+时间止盈）+ S4（1d 双币动量轮动）；S1/S3 趋势组经对比后停止实盘（保留代码）</td></tr>
    </tbody></table></div>
</div>
<div class="panel foot">
⚠️ 风险提示：本页为模拟盘（paper trading）跟踪，不构成投资建议。历史回测与模拟盘业绩不代表未来；激进档回测最大回撤曾达 -60% 以上，
且最近 24 个月该策略族整体亏损。真实资金务必先小仓位、0.5x 风险运行。数据文件：<code>outputs/paper/</code>；引擎：<code>code/paper_trader.py</code>。
</div>
</div></body></html>'''
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(html)
    return OUT


if __name__ == "__main__":
    p = build()
    print(f"[dashboard] 已生成 {p} ({os.path.getsize(p)/1024:.1f} KB)")
