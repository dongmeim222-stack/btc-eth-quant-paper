"""模拟盘回放引擎：用与回测完全相同的引擎，从模拟盘起点（2026-12-02）滚动回放到当前。

为什么这样改（2026-12-21）：
  旧版 paper_trader.run_cycle 只在"运行那一刻最新一根已收盘 K 线"上评估开仓信号；
  GitHub 定时任务延迟时，中间 bar 的信号会被跳过（12-04/14/15/16 的空头信号全部漏掉）。
  改为"从起点回放"：每次运行重算 2026-12-02 至今的完整交易（含 T+1 开盘成交、费用、资金费、
  止损/时间止盈/移动止损），历史永远不会漏，且与回测口径完全一致。
最后再附加"当前正在形成的一根 K 线"，用于按实时价计算浮盈和当前状态。
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, "code"))
sys.path.insert(0, os.path.join(_ROOT, "config"))

import settings as S
from backtest import Backtester
from strategies import build_strategy

PAPER_DIR = os.path.join(_ROOT, "outputs", "paper")
STATE_PATH = os.path.join(PAPER_DIR, "state.json")
EQUITY_PATH = os.path.join(PAPER_DIR, "equity.csv")
TRADES_PATH = os.path.join(PAPER_DIR, "trades.csv")
SIGNALS_PATH = os.path.join(PAPER_DIR, "signals.csv")

LIVE_SYMBOLS = ["BTC", "ETH"]
PROFILE = os.environ.get("PAPER_PROFILE", "激进10%双币")
INIT_SLEEVE = {"4h": 3000.0, "1d": 2000.0}
PAPER_START = "2026-12-02"
LIVE_STRATEGIES = {"S2": "4h", "S4": "1d"}
STRAT_OVERRIDES = {"S4": dict(top_n=1, total=2)}
UA = {"User-Agent": "Mozilla/5.0"}
OKX = "https://www.okx.com"


def _get_json(url: str, timeout: int = 20):
    import urllib.request
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def _okx_candles_paged(inst: str, bar: str, start_ms: int) -> pd.DataFrame:
    """OKX 历史 K 线分页（market/candles + history-candles），返回升序 DataFrame。"""
    rows: Dict[int, list] = {}

    def add(data):
        for x in data or []:
            if x[8] == "1":
                rows[int(x[0])] = x

    add(_get_json(f"{OKX}/api/v5/market/candles?instId={inst}&bar={bar}&limit=300").get("data", []))
    earliest = min(rows) if rows else int(pd.Timestamp.now("UTC").timestamp() * 1000)
    after = earliest
    for _ in range(20):
        d = _get_json(f"{OKX}/api/v5/market/history-candles?instId={inst}&bar={bar}&after={after}&limit=100")
        data = d.get("data", [])
        if not data:
            break
        add(data)
        oldest = min(int(x[0]) for x in data)
        if oldest <= start_ms or oldest >= after:
            break
        after = oldest
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame([dict(ts=int(x[0]), open=float(x[1]), high=float(x[2]), low=float(x[3]),
                            close=float(x[4]), volume=float(x[5]), quote_volume=float(x[7]))
                       for x in rows.values()]).sort_values("ts").set_index("ts")
    return df


def _binance_candles(inst: str, bar: str, start_ms: int) -> pd.DataFrame:
    rows = []
    start = start_ms
    now_ms = int(pd.Timestamp.now("UTC").timestamp() * 1000)
    for _ in range(6):
        url = (f"https://data-api.binance.vision/api/v3/klines?symbol={inst}&interval={bar}"
               f"&startTime={start}&limit=1000")
        data = _get_json(url)
        if not data:
            break
        rows += data
        if len(data) < 1000:
            break
        start = int(data[-1][6]) + 1
        if start > now_ms:
            break
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame([dict(ts=int(x[0]), open=float(x[1]), high=float(x[2]), low=float(x[3]),
                            close=float(x[4]), volume=float(x[5]), quote_volume=float(x[7]))
                       for x in rows])
    df = df.drop_duplicates("ts").sort_values("ts").set_index("ts")
    return df


def fetch_bars(sym: str, tf: str, start_ms: int) -> pd.DataFrame:
    """优先 OKX 分页（与模拟盘历史数据源一致；云端可达），失败切 Binance 公共数据。"""
    bar_b = "4h" if tf == "4h" else "1d"
    bar_o = "4H" if tf == "4h" else "1D"
    try:
        df = _okx_candles_paged(f"{sym}-USDT", bar_o, start_ms)
        if len(df) >= 120:
            return df
    except Exception as e:  # noqa: BLE001
        print(f"[replay] OKX {sym} {tf} 失败: {e}")
    try:
        df = _binance_candles(sym + "USDT", bar_b, start_ms)
        if len(df) >= 120:
            return df
    except Exception as e:  # noqa: BLE001
        print(f"[replay] Binance {sym} {tf} 失败: {e}")
    raise RuntimeError(f"{sym} {tf} 历史K线获取失败")


def fetch_forming(sym: str, tf: str) -> Optional[dict]:
    """当前正在形成的 K 线（用于按实时价估值 / T+1 开盘成交）。"""
    bar = "4H" if tf == "4h" else "1D"
    try:
        data = _get_json(f"{OKX}/api/v5/market/candles?instId={sym}-USDT&bar={bar}&limit=6").get("data", [])
        for x in data:
            if x[8] == "0":
                return dict(ts=int(x[0]), open=float(x[1]), high=float(x[2]), low=float(x[3]),
                            close=float(x[4]), volume=float(x[5]), quote_volume=float(x[7]))
    except Exception as e:  # noqa: BLE001
        print(f"[replay] 形成中K线 {sym} {tf} 失败: {e}")
    try:
        t = _get_json(f"{OKX}/api/v5/market/ticker?instId={sym}-USDT")["data"][0]
        px = float(t["last"])
        ts = int(pd.Timestamp.now("UTC").floor("4h" if tf == "4h" else "1D").timestamp() * 1000)
        return dict(ts=ts, open=px, high=px, low=px, close=px, volume=0.0, quote_volume=0.0)
    except Exception:  # noqa: BLE001
        return None


def fetch_funding(start_ms: int) -> Dict[str, pd.Series]:
    out: Dict[str, pd.Series] = {}
    for sym in LIVE_SYMBOLS:
        rows: Dict[int, float] = {}
        after = None
        for _ in range(8):
            url = (f"{OKX}/api/v5/public/funding-rate-history?instId={sym}-USDT-SWAP&limit=100"
                   + (f"&after={after}" if after else ""))
            try:
                data = _get_json(url).get("data", [])
            except Exception as e:  # noqa: BLE001
                print(f"[replay] funding {sym} 失败: {e}")
                break
            if not data:
                break
            for x in data:
                rows[int(x["fundingTime"])] = float(x["realizedRate"])
            oldest = min(int(x["fundingTime"]) for x in data)
            if oldest <= start_ms or oldest == after:
                break
            after = oldest
        out[sym] = pd.Series(rows).sort_index() if rows else pd.Series(dtype=float)
    return out




def _build_watch() -> list:
    """参考币（BNB/OKB/SOL）趋势监测，沿用旧版逻辑。"""
    try:
        import paper_trader as PT
        from strategies import build_strategy as _bs, market_regime as _regime
        watch_syms = ["BNB", "OKB", "SOL"]
        w4 = {s: PT.market_candles(s, "4H", 300) for s in watch_syms}
        w1 = {s: PT.market_candles(s, "1D", 300) for s in watch_syms}
        b4_btc = PT.market_candles("BTC", "4H", 300)
        b1_btc = PT.market_candles("BTC", "1D", 300)
        tickers = PT.market_tickers(watch_syms)
        fw = PT.market_funding(watch_syms)
        f1 = _bs("S1").compute({"BTC": b4_btc, **w4})
        f2 = _bs("S2").compute({"BTC": b4_btc, **w4})
        f3 = _bs("S3").compute({"BTC": b1_btc, **w1})
        rows = []
        for s in watch_syms:
            try:
                r1 = _regime(w1[s]) if len(w1[s]) >= 220 else {}
                r4 = _regime(w4[s]) if len(w4[s]) >= 220 else {}
                sigs = []
                for key, frames in (("S1", f1), ("S2", f2), ("S3", f3)):
                    fr = frames.get(s)
                    if fr is None or not len(fr):
                        continue
                    last = fr.iloc[-1]
                    if bool(last["open_long"]):
                        sigs.append(f"{key}多")
                    elif bool(last["open_short"]):
                        sigs.append(f"{key}空")
                t = tickers.get(s, {})
                chg = (t.get("last", 0) / t.get("open24h", 1) - 1) * 100 if t.get("open24h") else 0.0
                rows.append(dict(symbol=s, price=t.get("last"), chg24_pct=round(chg, 2),
                                 state_4h=r4.get("state", "数据不足"), score_4h=r4.get("score"),
                                 state_1d=r1.get("state", "数据不足"), score_1d=r1.get("score"),
                                 adx14=r4.get("adx14"), atr_pct=r1.get("atr_pct"), rsi14=r4.get("rsi14"),
                                 funding_8h=fw.get(s, 0.0), signal=" / ".join(sigs) if sigs else "无"))
            except Exception as e:  # noqa: BLE001
                print(f"[replay] watch {s} 失败: {e}")
        return rows
    except Exception as e:  # noqa: BLE001
        print(f"[replay] watch 构建失败: {e}")
        return []

def _sell_side_rows(run, tf: str, sleeve: str) -> List[dict]:
    """把回测成交记录转换/补充为模拟盘字段。"""
    rows = []
    if run.trades is None or not len(run.trades):
        return rows
    interval = 4 * 3600 * 1000 if tf == "4h" else 24 * 3600 * 1000
    for _, t in run.trades.iterrows():
        entry_ms = int(t["entry_time"].timestamp() * 1000)
        exit_ms = int(t["exit_time"].timestamp() * 1000)
        entry_px = float(t["entry_price"])
        stop_dist = float(t.get("stop_dist", 0) or 0)
        rows.append(dict(
            strategy=str(t["strategy"]), symbol=str(t["symbol"]), direction=int(t["direction"]),
            entry_ms=entry_ms, exit_ms=exit_ms, entry_price=entry_px, exit_price=float(t["exit_price"]),
            qty=float(t["qty"]), notional=float(t["notional"]), leverage=float(t["leverage"]),
            stop=entry_px - int(t["direction"]) * stop_dist, tp=0.0,
            fees=float(t["fees"]), funding=float(t["funding"]), net_pnl=float(t["net_pnl"]),
            r_multiple=float(t["r_multiple"]), bars_held=int(t["bars_held"]), reason=str(t["reason"]),
            entry_fee=float(t["fees"]) - float(t["qty"]) * float(t["exit_price"]) * S.FEES["swap_taker"],  # 近似拆分
            signal_ts=entry_ms - interval, sleeve=sleeve))
    return rows


def run_replay(verbose: bool = True) -> dict:
    os.makedirs(PAPER_DIR, exist_ok=True)
    now = pd.Timestamp.now("UTC")
    start_ms = int(pd.Timestamp("2026-09-01", tz="UTC").timestamp() * 1000)
    funding_start = int(pd.Timestamp("2026-11-01", tz="UTC").timestamp() * 1000)

    bars4: Dict[str, pd.DataFrame] = {}
    bars1: Dict[str, pd.DataFrame] = {}
    form4: Dict[str, dict] = {}
    form1: Dict[str, dict] = {}
    for sym in LIVE_SYMBOLS:
        d4 = fetch_bars(sym, "4h", start_ms)
        d1 = fetch_bars(sym, "1d", start_ms)
        f4 = fetch_forming(sym, "4h")
        f1 = fetch_forming(sym, "1d")
        if f4:
            form4[sym] = f4
        if f1:
            form1[sym] = f1
        bars4[sym] = d4
        bars1[sym] = d1
    funding = fetch_funding(funding_start)

    # 在 K 线末尾附加"正在形成"的一根（回测引擎会用它：T+1 开盘成交 + 实时估值）
    def with_forming(bars: Dict[str, pd.DataFrame], forming: Dict[str, dict]) -> Dict[str, pd.DataFrame]:
        out = {}
        for sym, df in bars.items():
            df = df.copy()
            f = forming.get(sym)
            if f and (len(df) == 0 or f["ts"] > int(df.index[-1])):
                df.loc[f["ts"]] = dict(open=f["open"], high=f["high"], low=f["low"],
                                       close=f["close"], volume=f["volume"], quote_volume=f["quote_volume"])
                df = df.sort_index()
            out[sym] = df
        return out

    b4 = with_forming(bars4, form4)
    b1 = with_forming(bars1, form1)

    end_str = str((now + pd.Timedelta(days=2)).date())
    r2 = Backtester(INIT_SLEEVE["4h"], b4, "4h", [build_strategy("S2")], profile=PROFILE,
                    funding=funding, name="replay_S2", start="2026-09-01", end=end_str,
                    trade_start=PAPER_START, close_at_end=False).run()
    r4 = Backtester(INIT_SLEEVE["1d"], b1, "1d",
                    [build_strategy("S4", overrides=STRAT_OVERRIDES.get("S4"))], profile=PROFILE,
                    funding=funding, name="replay_S4", start="2026-09-01", end=end_str,
                    trade_start=PAPER_START, close_at_end=False).run()

    # 旧状态（保留 created_at / peak / watch / cycle_count / 上次游标）
    old = {}
    if os.path.exists(STATE_PATH):
        try:
            old = json.load(open(STATE_PATH, encoding="utf-8"))
        except Exception:
            old = {}
    prev_peak = float(old.get("peak_equity") or 5000)
    cycle_count = int(old.get("cycle_count", 0)) + 1

    # 合并权益曲线（4H 时间轴；S4 按日 ffill）
    eq2 = r2.equity["equity"].astype(float)
    eq1 = r4.equity["equity"].astype(float).reindex(eq2.index, method="ffill")
    cash2 = r2.equity["cash"].astype(float)
    cash1 = r4.equity["cash"].astype(float).reindex(eq2.index, method="ffill")
    eq = pd.DataFrame(index=eq2.index)
    eq["equity"] = eq2 + eq1.fillna(INIT_SLEEVE["1d"])
    eq["cash"] = cash2 + cash1.fillna(INIT_SLEEVE["1d"])
    eq["equity_4h"] = eq2
    eq["equity_1d"] = eq1.fillna(INIT_SLEEVE["1d"])
    eq["cash_4h"] = cash2
    eq["cash_1d"] = cash1.fillna(INIT_SLEEVE["1d"])
    eq = eq.reset_index().rename(columns={"index": "datetime"})
    eq["ts"] = (eq["datetime"].astype("int64") // 10**6).astype("int64")
    eq["time_utc"] = eq["datetime"].dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
    n_pos = len(r2.open_positions) + len(r4.open_positions)
    gross = sum(float(v["qty"]) * float(v["entry_price"]) for v in
                list(r2.open_positions.values()) + list(r4.open_positions.values()))
    eq_out = eq[["ts", "time_utc", "equity", "equity_4h", "equity_1d", "cash_4h", "cash_1d"]].copy()
    eq_out["equity"] = eq_out["equity"].round(2)
    eq_out["equity_4h"] = eq_out["equity_4h"].round(2)
    eq_out["equity_1d"] = eq_out["equity_1d"].round(2)
    eq_out["cash_4h"] = eq_out["cash_4h"].round(2)
    eq_out["cash_1d"] = eq_out["cash_1d"].round(2)
    eq_out["n_positions"] = n_pos
    eq_out["gross"] = round(gross, 2)

    # 成交记录
    trades_s2 = _sell_side_rows(r2, "4h", "4h")
    trades_s4 = _sell_side_rows(r4, "1d", "1d")
    all_trades = sorted(trades_s2 + trades_s4, key=lambda x: x["exit_ms"])
    trows = []
    for t in all_trades:
        trows.append(dict(
            entry_time=pd.to_datetime(t["entry_ms"], unit="ms", utc=True).isoformat(),
            exit_time=pd.to_datetime(t["exit_ms"], unit="ms", utc=True).isoformat(),
            strategy=t["strategy"], symbol=t["symbol"], direction=t["direction"],
            qty=round(t["qty"], 8), entry_price=round(t["entry_price"], 8), exit_price=round(t["exit_price"], 8),
            notional=round(t["notional"], 2), leverage=t["leverage"], stop=round(t["stop"], 6),
            tp=t["tp"], fees=round(t["fees"], 4), funding=round(t["funding"], 4),
            net_pnl=round(t["net_pnl"], 4), r_multiple=round(t["r_multiple"], 4),
            bars_held=t["bars_held"], reason=t["reason"]))
    tdf = pd.DataFrame(trows)

    # 未平仓持仓
    positions = {}
    open_all = dict(r2.open_positions)
    open_all.update(r4.open_positions)
    for k, p in open_all.items():
        sleeve = "4h" if p["strategy"] == "S2" else "1d"
        positions[k] = dict(
            strategy=p["strategy"], symbol=p["symbol"], sleeve=sleeve, direction=int(p["direction"]),
            qty=round(float(p["qty"]), 8), entry_price=float(p["entry_price"]),
            entry_ts=int(p["entry_time"]), entry_time=pd.to_datetime(int(p["entry_time"]), unit="ms", utc=True).isoformat(),
            stop=float(p["stop"]), tp=float(p["tp"]), trail_dist=float(p["trail_dist"]),
            trail_stop=float(p["trail_stop"]), hold_max=int(p["hold_max"]),
            risk_amount=float(p["risk_amount"]), entry_fee=float(p["entry_fee"]), funding=float(p["funding"]),
            bars_held=int(p["bars_held"]), leverage=float(p["leverage"]), liq_price=float(p["liq_price"]),
            entry_atr=float(p["entry_atr"]))

    # 信号记录（开仓 + 离场），由成交/持仓推导
    sigs = []
    def add_rows(rows, tf):
        interval = 4 * 3600 * 1000 if tf == "4h" else 24 * 3600 * 1000
        for t in rows:
            qty = t["qty"]
            lev = t["leverage"]
            notional = t["notional"]
            risk = t.get("risk_amount") or (qty * abs(t["entry_price"] - t["stop"]))
            sigs.append(dict(cycle_ts=t["signal_ts"], timeframe=tf, strategy=t["strategy"], symbol=t["symbol"],
                             action=f"开{'多' if t['direction'] > 0 else '空'}", direction=t["direction"],
                             ref_price=round(t["entry_price"], 6), stop=round(t["stop"], 6),
                             tp="", atr="", note=(f"qty={qty:.4f} 名义={notional:.1f}U 杠杆={lev:.0f}x "
                                                  f"风险={risk:.1f}U 成交参考=next_open")))
            sigs.append(dict(cycle_ts=t["exit_ms"], timeframe=tf, strategy=t["strategy"], symbol=t["symbol"],
                             action="离场", direction=t["direction"], ref_price=round(t["exit_price"], 6),
                             stop="", tp="", atr="", note=f"离场原因={t['reason']}"))
    add_rows(trades_s2, "4h")
    add_rows(trades_s4, "1d")
    for k, p in positions.items():
        tf = "4h" if p["sleeve"] == "4h" else "1d"
        interval = 4 * 3600 * 1000 if tf == "4h" else 24 * 3600 * 1000
        risk = float(p["risk_amount"])
        sigs.append(dict(cycle_ts=int(p["entry_ts"]) - interval, timeframe=tf, strategy=p["strategy"],
                         symbol=p["symbol"], action=f"开{'多' if p['direction'] > 0 else '空'}",
                         direction=p["direction"], ref_price=round(p["entry_price"], 6),
                         stop=round(p["stop"], 6), tp="", atr="",
                         note=(f"qty={p['qty']:.4f} 名义={p['qty'] * p['entry_price']:.1f}U "
                               f"杠杆={p['leverage']:.0f}x 风险={risk:.1f}U 成交参考=next_open")))
    sdf = pd.DataFrame(sigs).sort_values(["cycle_ts", "action"]).reset_index(drop=True) if sigs else pd.DataFrame(
        columns=["cycle_ts", "timeframe", "strategy", "symbol", "action", "direction", "ref_price", "stop", "tp", "atr", "note"])

    # 状态
    last_closed_4h = int(bars4["BTC"].index[-1])
    last_closed_1d = int(bars1["BTC"].index[-1])
    tickers = {}
    for sym in LIVE_SYMBOLS:
        try:
            t = _get_json(f"{OKX}/api/v5/market/ticker?instId={sym}-USDT")["data"][0]
            tickers[sym] = dict(last=float(t["last"]), open24h=float(t["open24h"]), ts=int(t["ts"]))
        except Exception:  # noqa: BLE001
            tickers[sym] = dict(last=float(b4[sym]["close"].iloc[-1]), open24h=float(b4[sym]["open"].iloc[-1]),
                                ts=int(now.timestamp() * 1000))
    eq_last = float(eq_out["equity"].iloc[-1])
    state = dict(
        version=1, mode="paper", profile=PROFILE, symbols=LIVE_SYMBOLS,
        created_at=old.get("created_at") or now.isoformat(),
        cash={"4h": round(float(cash2.iloc[-1]), 4), "1d": round(float((cash1.fillna(INIT_SLEEVE["1d"])).iloc[-1]), 4)},
        positions=positions, last_4h_ts=last_closed_4h, last_1d_ts=last_closed_1d,
        last_funding_ts=0, cycle_count=cycle_count, last_cycle_utc=now.isoformat(),
        last_market={s: dict(price=tickers[s]["last"], chg24=(tickers[s]["last"] / tickers[s]["open24h"] - 1) * 100,
                             funding_8h=float(funding.get(s, pd.Series(dtype=float)).iloc[-1]) if len(funding.get(s, [])) else 0.0,
                             ts=tickers[s]["ts"]) for s in LIVE_SYMBOLS},
        peak_equity=round(max(prev_peak, float(eq_out["equity"].max())), 2),
        watch=(_build_watch() or old.get("watch", [])), last_data_sources=["replay:okx"],
    )

    # 写文件（先备份旧文件）
    backup = os.path.join(_ROOT, "outputs", "paper_backup_20261221")
    os.makedirs(backup, exist_ok=True)
    for f in ["state.json", "equity.csv", "trades.csv", "signals.csv"]:
        src = os.path.join(PAPER_DIR, f)
        if os.path.exists(src):
            import shutil
            shutil.copyfile(src, os.path.join(backup, f))
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=1, default=str)
    eq_out.to_csv(EQUITY_PATH, index=False, encoding="utf-8-sig")
    (tdf if len(tdf) else pd.DataFrame(columns=trows[0].keys() if trows else [])).to_csv(
        TRADES_PATH, index=False, encoding="utf-8-sig")
    sdf.to_csv(SIGNALS_PATH, index=False, encoding="utf-8-sig")

    if verbose:
        print(f"[replay] 回放完成：周期 {cycle_count}｜权益 {eq_last:,.2f}U（4h {eq_out['cash_4h'].iloc[-1]:,.2f} / 1d {eq_out['cash_1d'].iloc[-1]:,.2f}）")
        print(f"[replay] 已平仓交易 {len(tdf)} 笔｜持仓 {len(positions)} 个｜信号 {len(sdf)} 条")
        if len(tdf):
            print(tdf[["exit_time", "strategy", "symbol", "direction", "entry_price", "exit_price", "net_pnl", "reason"]].to_string(index=False))
        for k, p in positions.items():
            print("  持仓:", k, p["direction"], p["qty"], p["entry_price"], "stop", round(p["stop"], 2))
    return state


if __name__ == "__main__":
    run_replay(verbose=True)
