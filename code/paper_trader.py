"""一键式模拟盘（paper trading）引擎：真实 OKX 行情 + 本地撮合，无 API Key 也能跑。

用户要求：只做 BTC/ETH、每 4 小时拉一次数据、模拟盘由我自动运行、做收益图与 HTML 看板。
本脚本每次运行完成一个"4h 周期"：
  1. 从 OKX 公共接口拉 BTC/ETH 的 4H/1D K 线、ticker、资金费率（需联网/代理）；
  2. 用已收盘 K 线更新策略信号；
  3. 用最新一根 4H K 线的 high/low 处理持仓的止损/止盈/移动止损/时间止损/资金费；
  4. 处理新信号：T 根收盘信号 → 当前市价（≈T+1 开盘）成交，计入手续费+滑点；
  5. 更新子账户（4h 3000U / 1d 2000U）现金、权益，落盘 state/equity/trades/signals；
  6. 调用 build_dashboard 重新生成 deliverables/live_dashboard.html。

用法：
  python code/paper_trader.py --init        # 初始化 5000U 模拟盘（清空重置）
  python code/paper_trader.py --cycle       # 跑一个周期（建议每 4h 收盘后 5 分钟）
  python code/paper_trader.py --status      # 查看当前状态
  python code/paper_trader.py --history 24  # 最近 24 个周期的权益
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_ROOT, "config"))

import settings as S
from strategies import build_strategy

PAPER_DIR = os.path.join(_ROOT, "outputs", "paper")
STATE_PATH = os.path.join(PAPER_DIR, "state.json")
EQUITY_PATH = os.path.join(PAPER_DIR, "equity.csv")
TRADES_PATH = os.path.join(PAPER_DIR, "trades.csv")
SIGNALS_PATH = os.path.join(PAPER_DIR, "signals.csv")
OKX = "https://www.okx.com"

# ---------------------------------------------------------------- 模拟盘配置
LIVE_SYMBOLS = ["BTC", "ETH"]              # 只对这两个标的开仓
WATCH_SYMBOLS = ["BNB", "OKB", "SOL"]   # 仅作参考/趋势监测，不开仓（ANT 是 Anthropic 公司代称，不是币种）
ALL_SYMBOLS = LIVE_SYMBOLS + WATCH_SYMBOLS
PROFILE_NAME = os.environ.get("PAPER_PROFILE", "激进10%双币")
INIT_SLEEVE = {"4h": 3000.0, "1d": 2000.0}
SLIP_BPS = {"BTC": 1.0, "ETH": 1.0}
SLEEVE_OF = {"S1": "4h", "S2": "4h", "S3": "1d", "S4": "1d"}
LIVE_STRATEGIES = {"S2": "4h", "S4": "1d"}   # 回测选型：波段组（S2 波段突破 + S4 动量轮动）
STRAT_OVERRIDES = {"S4": dict(top_n=1, total=2)}   # 双币：只做动量更强者
FUNDING_8H_MS = 8 * 3600 * 1000


# ---------------------------------------------------------------- OKX 数据
def okx_get(path: str, params: str = "", retries: int = 3) -> dict:
    url = f"{OKX}{path}{params}"
    last = None
    for _ in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                d = json.loads(r.read().decode())
            if d.get("code") == "0":
                return d
            last = d.get("msg")
        except Exception as e:  # noqa: BLE001
            last = str(e)
        time.sleep(0.6)
    raise RuntimeError(f"OKX {path} 失败: {last}")


def okx_candles(sym: str, bar: str, limit: int = 300) -> pd.DataFrame:
    d = okx_get("/api/v5/market/candles", f"?instId={sym}-USDT&bar={bar}&limit={limit}")
    rows = [x for x in d["data"] if x[8] == "1"]   # 只要已收盘
    rows.sort(key=lambda x: int(x[0]))
    df = pd.DataFrame([dict(ts=int(x[0]), open=float(x[1]), high=float(x[2]), low=float(x[3]),
                            close=float(x[4]), volume=float(x[5]), quote_volume=float(x[7]))
                       for x in rows])
    df = df.drop_duplicates("ts").set_index("ts").sort_index()
    return df


def okx_tickers(symbols: List[str]) -> Dict[str, dict]:
    out = {}
    for s in symbols:
        try:
            d = okx_get("/api/v5/market/ticker", f"?instId={s}-USDT")["data"][0]
            out[s] = dict(last=float(d["last"]), open24h=float(d["open24h"]),
                          high24h=float(d["high24h"]), low24h=float(d["low24h"]),
                          vol24h_usd=float(d.get("volCcy24h") or 0), ts=int(d["ts"]))
        except Exception as e:  # noqa: BLE001
            print(f"[warn] ticker {s} 失败: {e}")
    return out


def okx_funding(symbols: List[str]) -> Dict[str, float]:
    out = {}
    for s in symbols:
        try:
            d = okx_get("/api/v5/public/funding-rate", f"?instId={s}-USDT-SWAP")["data"][0]
            out[s] = float(d["fundingRate"])
        except Exception as e:  # noqa: BLE001
            print(f"[warn] funding {s} 失败: {e}")
            out[s] = 0.0
    return out


GATE = "https://api.gateio.ws/api/v4"
DATA_SOURCE = os.environ.get("DATA_SOURCE", "auto")   # auto|okx|binance|gate
_SOURCE_USED: set = set()


def gate_get(path: str, params: str = "", retries: int = 2) -> object:
    url = f"{GATE}{path}{params}"
    last = None
    for _ in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read().decode())
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(0.5)
    raise RuntimeError(f"Gate {path} 失败: {last}")


def gate_candles(sym: str, bar: str, limit: int = 300) -> pd.DataFrame:
    iv = {"4H": "4h", "1D": "1d"}[bar]
    rows = gate_get("/spot/candlesticks",
                    f"?currency_pair={sym}_USDT&interval={iv}&limit={limit}")
    out = []
    for x in rows:
        if len(x) >= 8 and str(x[7]).lower() != "true":   # 只保留已收盘
            continue
        out.append(dict(ts=int(x[0]) * 1000, open=float(x[5]), high=float(x[3]),
                        low=float(x[4]), close=float(x[2]), volume=float(x[6]),
                        quote_volume=float(x[1])))
    df = pd.DataFrame(out)
    if len(df):
        df = df.drop_duplicates("ts").set_index("ts").sort_index()
    return df


def gate_tickers(symbols: List[str]) -> Dict[str, dict]:
    out = {}
    for s in symbols:
        try:
            rows = gate_get("/spot/tickers", f"?currency_pair={s}_USDT")
            if not rows:
                continue
            d = rows[0]
            last, prev = float(d["last"]), float(d.get("change_percentage") and 0 or 0)
            chg = float(d.get("change_percentage") or 0)
            open24 = last / (1 + chg / 100.0) if chg != -100 else last
            out[s] = dict(last=last, open24h=open24, high24h=float(d.get("high_24h") or last),
                          low24h=float(d.get("low_24h") or last),
                          vol24h_usd=float(d.get("quote_volume") or 0),
                          ts=int(pd.Timestamp.now("UTC").timestamp() * 1000))
        except Exception as e:  # noqa: BLE001
            print(f"[warn] Gate ticker {s} 失败: {e}")
    return out


def gate_funding(symbols: List[str]) -> Dict[str, float]:
    out = {}
    for s in symbols:
        try:
            rows = gate_get("/futures/usdt/funding_rate", f"?contract={s}_USDT&limit=1")
            out[s] = float(rows[0]["r"]) if rows else 0.0
        except Exception as e:  # noqa: BLE001
            print(f"[warn] Gate funding {s} 失败: {e}")
            out[s] = 0.0
    return out


def binance_candles(sym: str, bar: str, limit: int = 300) -> pd.DataFrame:
    """Binance 公共数据 API（data-api.binance.vision）：美国机房通常可达，作为 OKX/Gate 的备用源。"""
    interval = {"4H": "4h", "1D": "1d"}[bar]
    url = (f"https://data-api.binance.vision/api/v3/klines?symbol={sym}USDT"
           f"&interval={interval}&limit={limit}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        rows = json.loads(r.read().decode())
    now = time.time() * 1000
    out = []
    for k in rows:
        if int(k[6]) >= now:      # 只保留已收盘
            continue
        out.append(dict(ts=int(k[0]), open=float(k[1]), high=float(k[2]), low=float(k[3]),
                        close=float(k[4]), volume=float(k[5]), quote_volume=float(k[7])))
    df = pd.DataFrame(out)
    if len(df):
        df = df.drop_duplicates("ts").set_index("ts").sort_index()
    return df


def binance_tickers(symbols: List[str]) -> Dict[str, dict]:
    out = {}
    for s in symbols:
        if s == "OKB":            # Binance 无 OKB
            continue
        url = f"https://data-api.binance.vision/api/v3/ticker/24hr?symbol={s}USDT"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            d = json.loads(r.read().decode())
        last = float(d["lastPrice"])
        open24 = last - float(d.get("priceChange") or 0)
        out[s] = dict(last=last, open24h=open24, high24h=float(d["highPrice"]),
                      low24h=float(d["lowPrice"]), vol24h_usd=float(d.get("quoteVolume") or 0),
                      ts=int(time.time() * 1000))
    return out


def market_candles(sym: str, bar: str, limit: int = 300) -> pd.DataFrame:
    """统一行情入口：OKX → Binance 公共数据 → Gate（任一可用即可，记录实际数据源）。"""
    order = []
    if DATA_SOURCE in ("auto", "okx"):
        order.append("okx")
    if sym != "OKB" and DATA_SOURCE in ("auto", "binance"):
        order.append("binance")
    if DATA_SOURCE in ("auto", "gate"):
        order.append("gate")
    errs = []
    for src in order:
        try:
            if src == "okx":
                df = okx_candles(sym, bar, limit)
            elif src == "binance":
                df = binance_candles(sym, bar, limit)
            else:
                df = gate_candles(sym, bar, limit)
            if df is not None and len(df) >= 60:
                _SOURCE_USED.add(src)
                if src != "okx":
                    print(f"[info] {sym} {bar} 使用备用数据源 {src}")
                return df
            errs.append(f"{src}: rows={0 if df is None else len(df)}")
        except Exception as e:  # noqa: BLE001
            errs.append(f"{src}: {e}")
    raise RuntimeError(f"{sym} {bar} 所有数据源失败: " + "; ".join(str(x) for x in errs))


def market_tickers(symbols: List[str]) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    if DATA_SOURCE in ("auto", "okx"):
        try:
            out.update(okx_tickers(symbols))
            _SOURCE_USED.add("okx")
        except Exception as e:  # noqa: BLE001
            print(f"[warn] OKX tickers 失败: {e}")
    missing = [s for s in symbols if s not in out]
    if missing and DATA_SOURCE in ("auto", "binance"):
        try:
            b = binance_tickers(missing)
            out.update(b)
            if b:
                _SOURCE_USED.add("binance")
        except Exception as e:  # noqa: BLE001
            print(f"[warn] Binance tickers 失败: {e}")
    missing = [s for s in symbols if s not in out]
    if missing and DATA_SOURCE in ("auto", "gate"):
        try:
            g = gate_tickers(missing)
            out.update(g)
            if g:
                _SOURCE_USED.add("gate")
        except Exception as e:  # noqa: BLE001
            print(f"[warn] Gate tickers 失败: {e}")
    return out


def market_funding(symbols: List[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if DATA_SOURCE in ("auto", "okx"):
        try:
            out.update(okx_funding(symbols))
            _SOURCE_USED.add("okx")
        except Exception as e:  # noqa: BLE001
            print(f"[warn] OKX funding 失败: {e}")
    missing = [s for s in symbols if s not in out]
    if missing and DATA_SOURCE in ("auto", "gate"):
        try:
            g = gate_funding(missing)
            out.update(g)
            if g:
                _SOURCE_USED.add("gate")
        except Exception as e:  # noqa: BLE001
            print(f"[warn] Gate funding 失败: {e}")
    for s in symbols:
        out.setdefault(s, 0.0)
    return out


def okx_forming_open(sym: str, bar: str) -> Optional[tuple]:
    """取"正在形成"的那根 K 线的 (开盘时间, 开盘价)。

    用于模拟撮合：回测约定"T 收盘信号 → T+1 开盘成交"，T+1 开盘价正是
    新一根未收盘 K 线的 open。若当前仍在 T+1 的开头 30 分钟内，就用它成交；
    否则（任务延迟/错过窗口）退回市价，避免用历史价格"作弊"。
    """
    try:
        d = okx_get("/api/v5/market/candles", f"?instId={sym}-USDT&bar={bar}&limit=2")
        for x in d["data"]:
            if x[8] == "0":          # confirm=0 表示尚未收盘
                return int(x[0]), float(x[1])
    except Exception as e:  # noqa: BLE001
        print(f"[warn] 未收盘K线 {sym} {bar} 获取失败: {e}")
    return None


def fill_reference(sym: str, tf: str, latest_closed_ts: int, ticker_ts: int,
                   cache: Dict[tuple, Optional[tuple]]) -> tuple:
    """返回 (成交参考价, 成交类型)。next_open=下一根开盘价；market=当前市价（延迟兜底）。"""
    interval = 14_400_000 if tf == "4h" else 86_400_000
    expected = int(latest_closed_ts) + interval
    key = (sym, tf, expected)
    if key not in cache:
        cache[key] = okx_forming_open(sym, "4H" if tf == "4h" else "1D")
    forming = cache[key]
    late_ms = ticker_ts - expected
    if forming is not None and int(forming[0]) == expected and 0 <= late_ms <= 30 * 60 * 1000:
        return float(forming[1]), "next_open"
    return None, "market"


# ---------------------------------------------------------------- 状态
def load_state() -> dict:
    if os.path.exists(STATE_PATH):
        with open(STATE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return new_state()


def new_state() -> dict:
    return dict(version=1, mode="paper", profile=PROFILE_NAME, symbols=LIVE_SYMBOLS,
                created_at=pd.Timestamp.now("UTC").isoformat(),
                cash={k: v for k, v in INIT_SLEEVE.items()},
                positions={}, last_4h_ts=0, last_1d_ts=0, last_funding_ts=0,
                cycle_count=0, last_cycle_utc=None, last_market={}, peak_equity=5000.0)


def save_state(state: dict):
    os.makedirs(PAPER_DIR, exist_ok=True)
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=1, default=str)
    os.replace(tmp, STATE_PATH)


def append_csv(path: str, row: dict):
    df = pd.DataFrame([row])
    header = not os.path.exists(path)
    df.to_csv(path, mode="a", header=header, index=False, encoding="utf-8-sig")


# ---------------------------------------------------------------- 工具
def fee_rate() -> float:
    return S.FEES["swap_taker"]


def slippage(sym: str) -> float:
    return SLIP_BPS.get(sym, 3.0) / 10000.0


def leverage_safe(sym: str, stop_pct: float) -> float:
    cap = float(S.LEVERAGE.get(sym, 15))
    safe = 1.0 / (max(stop_pct, 0.001) + S.MAINT_MARGIN + 0.05)
    return float(max(1.0, min(cap, np.floor(safe))))


def sleeve_equity(state: dict, sleeve: str, prices: Dict[str, float]) -> float:
    eq = float(state["cash"].get(sleeve, INIT_SLEEVE[sleeve]))
    for p in state["positions"].values():
        if p["sleeve"] == sleeve:
            px = prices.get(p["symbol"], p["entry_price"])
            eq += (px - p["entry_price"]) * p["qty"] * p["direction"]
    return eq


def total_equity(state: dict, prices: Dict[str, float]) -> float:
    return sum(sleeve_equity(state, s, prices) for s in INIT_SLEEVE)


def profile() -> dict:
    if PROFILE_NAME in S.PROFILES:
        return S.PROFILES[PROFILE_NAME]
    return S.PROFILES.get("激进10%", S.PROFILES["标准"])


def _bars_for_engine(bars4: Dict[str, pd.DataFrame], bars1: Dict[str, pd.DataFrame]):
    """策略 compute 需要的是带 open/high/low/close/volume/quote_volume 的 dict。"""
    return bars4, bars1


def _build_frames(bars4, bars1):
    frames = {}
    for key, tf in LIVE_STRATEGIES.items():
        st = build_strategy(key, overrides=STRAT_OVERRIDES.get(key))
        frames[key] = st.compute(bars4 if tf == "4h" else bars1)
    return frames


# ---------------------------------------------------------------- 持仓管理
def _close_position(state: dict, key: str, pos: dict, price: float, reason: str,
                    ts: int, funding: float = 0.0) -> dict:
    slip = slippage(pos["symbol"])
    fill = price * (1 - pos["direction"] * slip)
    pnl = (fill - pos["entry_price"]) * pos["qty"] * pos["direction"]
    exit_fee = pos["qty"] * fill * fee_rate()
    net = pnl - pos["entry_fee"] - exit_fee - pos["funding"] - funding
    state["cash"][pos["sleeve"]] += pnl - exit_fee - funding
    risk = max(pos["risk_amount"], 1e-9)
    row = dict(entry_time=pd.to_datetime(pos["entry_ts"], unit="ms", utc=True).isoformat(),
               exit_time=pd.to_datetime(ts, unit="ms", utc=True).isoformat(),
               strategy=pos["strategy"], symbol=pos["symbol"], direction=pos["direction"],
               qty=round(pos["qty"], 8), entry_price=pos["entry_price"], exit_price=round(fill, 8),
               notional=round(pos["qty"] * pos["entry_price"], 2),
               leverage=pos.get("leverage"), stop=pos["stop"], tp=pos["tp"],
               fees=round(pos["entry_fee"] + exit_fee, 4), funding=round(pos["funding"] + funding, 4),
               net_pnl=round(net, 4), r_multiple=round(net / risk, 4), bars_held=pos.get("bars_held", 0),
               reason=reason)
    append_csv(TRADES_PATH, row)
    if pos["sleeve"] == "4h":
        state["cash"]["4h"] += 0.0
    del state["positions"][key]
    return row


def _manage_positions(state: dict, bars4: Dict[str, pd.DataFrame], funding_rates: Dict[str, float],
                      new_4h_ts: List[int], prices: Dict[str, float]):
    """用新出现的 4H K 线逐根管理持仓（止损/止盈/移动止损/时间止损/资金费/爆仓）。"""
    for bts in new_4h_ts:
        for key in list(state["positions"]):
            pos = state["positions"][key]
            bars = bars4.get(pos["symbol"])
            if bars is None or bts not in bars.index:
                continue
            row = bars.loc[bts]
            o, h, l, c = float(row.open), float(row.high), float(row.low), float(row.close)
            pos["bars_held"] = pos.get("bars_held", 0) + 1

            # 资金费（8h 边界：K 线开盘时间是 8h 整数倍）
            if bts % FUNDING_8H_MS == 0:
                rate = funding_rates.get(pos["symbol"], 0.0)
                fdelta = pos["direction"] * rate * pos["qty"] * pos["entry_price"]
                pos["funding"] += fdelta
                state["cash"][pos["sleeve"]] -= fdelta

            # 爆仓（极端）
            if pos["direction"] > 0 and l <= pos["liq_price"]:
                _close_position(state, key, pos, pos["liq_price"], "liquidation", bts)
                continue
            if pos["direction"] < 0 and h >= pos["liq_price"]:
                _close_position(state, key, pos, pos["liq_price"], "liquidation", bts)
                continue
            # 止损
            if pos["direction"] > 0 and l <= pos["stop"]:
                _close_position(state, key, pos, min(o, pos["stop"]), "stop_loss", bts)
                continue
            if pos["direction"] < 0 and h >= pos["stop"]:
                _close_position(state, key, pos, max(o, pos["stop"]), "stop_loss", bts)
                continue
            # 止盈
            if pos["tp"] > 0:
                if pos["direction"] > 0 and h >= pos["tp"]:
                    _close_position(state, key, pos, max(o, pos["tp"]), "take_profit", bts)
                    continue
                if pos["direction"] < 0 and l <= pos["tp"]:
                    _close_position(state, key, pos, min(o, pos["tp"]), "take_profit", bts)
                    continue
            # 移动止损
            if pos["trail_dist"] > 0:
                if pos["direction"] > 0:
                    pos["trail_stop"] = max(pos.get("trail_stop", -1e18), h - pos["trail_dist"])
                    pos["stop"] = max(pos["stop"], pos["trail_stop"])
                else:
                    pos["trail_stop"] = min(pos.get("trail_stop", 1e18), l + pos["trail_dist"])
                    pos["stop"] = min(pos["stop"], pos["trail_stop"])
            # 时间止损
            if pos["hold_max"] > 0 and pos["bars_held"] >= pos["hold_max"]:
                _close_position(state, key, pos, c, "time_stop", bts)


# ---------------------------------------------------------------- 周期主逻辑
def run_cycle_legacy(verbose: bool = True) -> dict:
    os.makedirs(PAPER_DIR, exist_ok=True)
    state = load_state()

    # 1) 拉数据
    bars4, bars1 = {}, {}
    for s in LIVE_SYMBOLS:
        b4 = market_candles(s, "4H", 300)
        b1 = market_candles(s, "1D", 300)
        if len(b4) < 60 or len(b1) < 60:
            raise RuntimeError(f"{s} K线不足: 4H={len(b4)} 1D={len(b1)}")
        bars4[s], bars1[s] = b4, b1
    tickers = market_tickers(ALL_SYMBOLS)
    funding = market_funding(LIVE_SYMBOLS)
    funding_watch = market_funding(WATCH_SYMBOLS)
    now_ms = int(pd.Timestamp.now("UTC").timestamp() * 1000)
    for s in LIVE_SYMBOLS:
        if s not in tickers:
            lm = state.get("last_market", {}).get(s, {})
            if lm.get("price"):
                tickers[s] = dict(last=lm["price"], open24h=lm["price"], high24h=lm["price"],
                                  low24h=lm["price"], vol24h_usd=0, ts=now_ms)
                print(f"[warn] {s} 实时行情不可用，沿用上次价格 {lm['price']}")
            else:
                raise RuntimeError(f"{s} 行情不可用（所有数据源失败）")
    prices = {s: t["last"] for s, t in tickers.items()}
    state["last_market"] = {s: dict(price=tickers[s]["last"], chg24=(tickers[s]["last"] / tickers[s]["open24h"] - 1) * 100,
                                    funding_8h=funding.get(s, 0.0), ts=tickers[s]["ts"]) for s in LIVE_SYMBOLS}
    state["last_data_sources"] = sorted(_SOURCE_USED)

    # 2.1) 参考币种（仅参考，不开仓）：拉 K 线 → 趋势状态 + 策略参考信号
    try:
        from strategies import build_strategy as _bs, market_regime as _regime
        w4 = {s: market_candles(s, "4H", 300) for s in WATCH_SYMBOLS}
        w1 = {s: market_candles(s, "1D", 300) for s in WATCH_SYMBOLS}
        sig_bars4 = {"BTC": bars4["BTC"], **w4}
        sig_bars1 = {"BTC": bars1["BTC"], **w1}
        f1 = _bs("S1").compute(sig_bars4)
        f2 = _bs("S2").compute(sig_bars4)
        f3 = _bs("S3").compute(sig_bars1)
        watch_rows = []
        for s in WATCH_SYMBOLS:
            try:
                r1 = _regime(w1[s]) if len(w1[s]) >= 220 else {}
                r4 = _regime(w4[s]) if len(w4[s]) >= 220 else {}
                sigs = []
                for key, frames, tf in (("S1", f1, "4h"), ("S2", f2, "4h"), ("S3", f3, "1d")):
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
                watch_rows.append(dict(symbol=s, price=t.get("last"), chg24_pct=round(chg, 2),
                                       state_4h=r4.get("state", "数据不足"), score_4h=r4.get("score"),
                                       state_1d=r1.get("state", "数据不足"), score_1d=r1.get("score"),
                                       adx14=r4.get("adx14"), atr_pct=r1.get("atr_pct"),
                                       rsi14=r4.get("rsi14"),
                                       funding_8h=funding_watch.get(s, 0.0),
                                       signal=" / ".join(sigs) if sigs else "无"))
            except Exception as e:  # noqa: BLE001
                print(f"[warn] 参考币 {s} 处理失败: {e}")
        state["watch"] = watch_rows
    except Exception as e:  # noqa: BLE001
        print(f"[warn] 参考币种监测失败（不影响交易）: {e}")
        state["watch"] = state.get("watch", [])

    # 2) 新 bar 列表
    new_4h = [int(t) for t in bars4[LIVE_SYMBOLS[0]].index if int(t) > int(state["last_4h_ts"])]
    new_4h_all = sorted({int(t) for s in LIVE_SYMBOLS for t in bars4[s].index if int(t) > int(state["last_4h_ts"])})
    new_1d_all = sorted({int(t) for s in LIVE_SYMBOLS for t in bars1[s].index if int(t) > int(state["last_1d_ts"])})
    if not new_4h_all:
        if verbose:
            print("[cycle] 没有新的 4H 已收盘 K 线，跳过（下一根收盘后再跑）")
        return state

    # 3) 持仓管理（逐根 4H）
    _manage_positions(state, bars4, funding, new_4h_all, prices)

    # 4) 生成信号（用最新已收盘 K 线）
    frames = _build_frames(bars4, bars1)
    latest_4h = int(max(bars4[LIVE_SYMBOLS[0]].index))
    latest_1d = int(max(bars1[LIVE_SYMBOLS[0]].index))
    sig_rows = []
    prof = profile()
    sig_rows = []
    prof = profile()
    mult = float(prof["risk_mult"])
    fill_cache: Dict[tuple, Optional[tuple]] = {}

    # 离场信号（T 收盘 → 下一根开盘价成交；错过窗口用市价）
    for key in list(state["positions"]):
        pos = state["positions"][key]
        fr = frames[pos["strategy"]].get(pos["symbol"])
        if fr is None or latest_4h not in fr.index and latest_1d not in fr.index:
            continue
        idx = latest_4h if SLEEVE_OF[pos["strategy"]] == "4h" else latest_1d
        if idx not in fr.index:
            continue
        row = fr.loc[idx]
        out = (pos["direction"] > 0 and bool(row["close_long"])) or \
              (pos["direction"] < 0 and bool(row["close_short"]))
        if out:
            tf = S.SLEEVE_TIMEFRAMES[pos["strategy"]]
            raw, ftype = fill_reference(pos["symbol"], tf, idx, tickers[pos["symbol"]]["ts"], fill_cache)
            px_exit = raw if raw is not None else prices[pos["symbol"]]
            _close_position(state, key, pos, px_exit, "signal_exit", idx)
            sig_rows.append(dict(cycle_ts=latest_4h, timeframe=tf,
                                 strategy=pos["strategy"], symbol=pos["symbol"], action="离场",
                                 direction=pos["direction"], ref_price=px_exit,
                                 stop="", tp="", atr="", note=f"信号离场（{ftype}）"))

    # 入场信号（按 4h / 1d 分别处理；已在持仓的不重复开）
    for key, tf in LIVE_STRATEGIES.items():
        for sym in LIVE_SYMBOLS:
            fr = frames[key].get(sym)
            if fr is None or not len(fr):
                continue
            idx = latest_4h if tf == "4h" else latest_1d
            if idx not in fr.index:
                continue
            pkey = f"{key}|{sym}"
            if pkey in state["positions"]:
                continue
            row = fr.loc[idx]
            for direction, flag in ((1, "open_long"), (-1, "open_short")):
                if not bool(row[flag]):
                    continue
                sleeve = SLEEVE_OF[key]
                eq = sleeve_equity(state, sleeve, prices)
                if len([p for p in state["positions"].values() if p["sleeve"] == sleeve]) >= prof["max_positions"]:
                    break
                atr_v = float(row["atr"])
                if not np.isfinite(atr_v) or atr_v <= 0:
                    break
                stop_dist = float(row["stop_mult"]) * atr_v
                stop_pct = stop_dist / prices[sym]
                # 成交参考价：优先"下一根 K 线开盘价"（与回测 T+1 开盘成交一致）
                raw_px, fill_type = fill_reference(sym, tf, idx, tickers[sym]["ts"], fill_cache)
                ref_px = raw_px if raw_px is not None else prices[sym]
                stop_pct = stop_dist / ref_px
                risk = eq * S.BASE_RISK.get(key, 0.01) * mult
                qty = risk / stop_dist
                # 敞口/保证金上限
                lev = leverage_safe(sym, stop_pct)
                notional = qty * ref_px
                coin_cap = eq * prof["coin_notional_cap"]
                gross_cap = eq * prof["gross_cap"]
                gross = sum(p["qty"] * p["entry_price"] for p in state["positions"].values() if p["sleeve"] == sleeve)
                qty = min(qty, max(0.0, coin_cap) / ref_px, max(0.0, gross_cap - gross) / ref_px)
                if qty * ref_px < 5.0:
                    break
                entry = ref_px * (1 + direction * slippage(sym))
                notional = qty * entry
                fee = notional * fee_rate()
                tp_mult = float(row["tp_mult"])
                pos = dict(strategy=key, symbol=sym, sleeve=sleeve, direction=direction, qty=qty,
                           entry_price=entry, entry_ts=idx, stop=entry - direction * stop_dist,
                           tp=(entry + direction * tp_mult * atr_v) if tp_mult > 0 else 0.0,
                           trail_dist=(float(row["trail_mult"]) * atr_v) if float(row["trail_mult"]) > 0 else 0.0,
                           trail_stop=-1e18 if direction > 0 else 1e18,
                           hold_max=int(row["hold_max"]), risk_amount=qty * stop_dist,
                           entry_fee=fee, funding=0.0, bars_held=0, leverage=lev,
                           liq_price=entry * (1 - direction * (1.0 / lev - S.MAINT_MARGIN)),
                           entry_atr=atr_v, entry_time=pd.Timestamp.now("UTC").isoformat())
                state["cash"][sleeve] -= fee
                state["positions"][pkey] = pos
                sig_rows.append(dict(cycle_ts=latest_4h, timeframe=tf, strategy=key, symbol=sym,
                                     action=f"开{'多' if direction > 0 else '空'}",
                                     direction=direction, ref_price=round(prices[sym], 6),
                                     stop=round(pos["stop"], 6),
                                     tp=(round(pos["tp"], 6) if pos["tp"] else ""),
                                     atr=round(atr_v, 6),
                                     note=f"qty={qty:.4f} 名义={notional:.1f}U 杠杆={lev:.0f}x 风险={risk:.1f}U 成交参考={fill_type}"))
                break   # 一个策略一个币只开一仓

    # 5) 结算并落盘
    eq_total = total_equity(state, prices)
    eq4 = sleeve_equity(state, "4h", prices)
    eq1 = sleeve_equity(state, "1d", prices)
    state["cycle_count"] = int(state.get("cycle_count", 0)) + 1
    state["last_4h_ts"] = latest_4h
    state["last_1d_ts"] = latest_1d
    state["last_cycle_utc"] = pd.Timestamp.now("UTC").isoformat()
    state["peak_equity"] = max(float(state.get("peak_equity", 5000)), eq_total)
    save_state(state)
    append_csv(EQUITY_PATH, dict(ts=latest_4h,
                                 time_utc=pd.to_datetime(latest_4h, unit="ms", utc=True).isoformat(),
                                 equity=round(eq_total, 2), equity_4h=round(eq4, 2),
                                 equity_1d=round(eq1, 2), cash_4h=round(state["cash"]["4h"], 2),
                                 cash_1d=round(state["cash"]["1d"], 2),
                                 n_positions=len(state["positions"]),
                                 gross=round(sum(p["qty"] * p["entry_price"] for p in state["positions"].values()), 2)))
    for r in sig_rows:
        append_csv(SIGNALS_PATH, r)

    if verbose:
        print(f"[cycle] {pd.to_datetime(latest_4h, unit='ms', utc=True)} 完成")
        print(f"  权益={eq_total:,.2f}U (4h={eq4:,.2f} / 1d={eq1:,.2f})  持仓={len(state['positions'])}  本周期信号={len(sig_rows)}")
        for r in sig_rows:
            print("   ", r)
    try:
        from build_dashboard import build
        build()
        if verbose:
            print("[dashboard] deliverables/live_dashboard.html 已更新")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] 看板生成失败: {e}")
    return state


# ---------------------------------------------------------------- CLI
def run_cycle(verbose: bool = True) -> dict:
    """模拟盘入口：从起点（2026-12-02）回放到当前，避免定时任务延迟导致漏信号。

    实现见 code/paper_replay.py；历史回放/实时状态与回测引擎完全同口径。
    """
    from paper_replay import run_replay
    return run_replay(verbose=verbose)


def main():
    ap = argparse.ArgumentParser(description="BTC/ETH 双币 OKX 模拟盘（paper trading）")
    ap.add_argument("--init", action="store_true", help="初始化/重置模拟盘（5000U）")
    ap.add_argument("--cycle", action="store_true", help="运行一个 4h 周期")
    ap.add_argument("--status", action="store_true", help="查看状态")
    ap.add_argument("--history", type=int, default=0, help="显示最近 N 个周期权益")
    ap.add_argument("--dashboard", action="store_true", help="只重建 HTML 看板")
    args = ap.parse_args()
    if args.init:
        for p in (STATE_PATH, EQUITY_PATH, TRADES_PATH, SIGNALS_PATH):
            if os.path.exists(p):
                os.remove(p)
        st = new_state()
        # 初始化时把"已处理""的 K 线游标设到最新，避免把历史信号当新信号回放
        try:
            b4 = market_candles(LIVE_SYMBOLS[0], "4H", 300)
            b1 = market_candles(LIVE_SYMBOLS[0], "1D", 300)
            st["last_4h_ts"] = int(max(b4.index))
            st["last_1d_ts"] = int(max(b1.index))
        except Exception as e:  # noqa: BLE001
            print(f"[warn] 初始化时无法拉 K 线（联网后可跑 --cycle）: {e}")
        save_state(st)
        append_csv(EQUITY_PATH, dict(ts=st["last_4h_ts"],
                                     time_utc=pd.to_datetime(st["last_4h_ts"], unit="ms", utc=True).isoformat()
                                     if st["last_4h_ts"] else pd.Timestamp.now("UTC").isoformat(),
                                     equity=5000.0, equity_4h=3000.0, equity_1d=2000.0,
                                     cash_4h=3000.0, cash_1d=2000.0, n_positions=0, gross=0.0))
        print(f"[init] 模拟盘已初始化：{INIT_SLEEVE}，profile={PROFILE_NAME}，标的={LIVE_SYMBOLS}，"
              f"已处理到 4H={st['last_4h_ts']} / 1D={st['last_1d_ts']}")
        return
    if args.dashboard:
        from build_dashboard import build
        build()
        print("[dashboard] deliverables/live_dashboard.html 已更新")
        return
    if args.status:
        st = load_state()
        prices = {s: float(st.get("last_market", {}).get(s, {}).get("price", 0)) for s in LIVE_SYMBOLS}
        eq = total_equity(st, prices) if prices.get(LIVE_SYMBOLS[0]) else 5000.0
        print(f"mode={st['mode']} profile={st['profile']} 周期={st['cycle_count']} 上次={st['last_cycle_utc']}")
        print(f"权益≈{eq:,.2f}U 现金={st['cash']} 持仓={len(st['positions'])}")
        for k, p in st["positions"].items():
            px = prices.get(p["symbol"], p["entry_price"])
            upnl = (px - p["entry_price"]) * p["qty"] * p["direction"]
            print(f"  {k}: {p['qty']:.4f} @ {p['entry_price']:.6g} 现价 {px:.6g} 浮盈 {upnl:+.2f}U 止损 {p['stop']:.6g}")
        return
    if args.history:
        if os.path.exists(EQUITY_PATH):
            d = pd.read_csv(EQUITY_PATH).tail(args.history)
            print(d.to_string(index=False))
        return
    # 默认跑一个周期
    run_cycle()


if __name__ == "__main__":
    main()
