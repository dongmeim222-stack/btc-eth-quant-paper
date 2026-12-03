"""四类策略的信号定义（参数经真实数据网格对比后定稿，见 outputs/results 与报告）。

统一接口：``compute(bars) -> {symbol: signal_frame}``。
signal_frame 与输入 K 线同索引，列固定为：

    open_long, open_short, close_long, close_short : bool   下一根开盘执行的信号
    atr            : float  信号 bar 收盘时的 ATR（用于计算止损距离）
    stop_mult      : float  初始止损 = atr * stop_mult
    tp_mult        : float  固定止盈 = atr * tp_mult（0 表示不用固定止盈）
    trail_mult     : float  移动止损回撤 = atr * trail_mult（0 表示不移动）
    hold_max       : int    最长持仓 bar 数（0 表示不限）
    max_lots       : int    允许分批加仓的最大份数（1 表示不加仓）
    add_step_atr   : float  逆势加仓间隔（ATR 倍数，0 表示不加仓）

重要：所有指标只用 rolling/ewm/shift 计算，信号在 T 根收盘产生、T+1 根开盘成交，
回测引擎保证不会出现未来函数。

策略族与真实数据上的定位（2020-2026，BTC/ETH/SOL，1% 单笔风险）：
  S1 趋势跟踪 4h  ：40 根唐奇安突破 + ADX>20 + EMA20/60 方向，3ATR 止损、5ATR 移动止盈，
                    吃大趋势，交易频率低，PF≈1.37。
  S2 波段 4h      ：40 根唐奇安突破 + EMA20/60 方向，2.5ATR 止损、24 根（4 天）时间止盈，
                    吃 3-15% 的波段，PF≈1.41，月均更高、回撤更大。
  S3 突破动量 1d  ：55 日新高/新低 + 量能 1.3 倍 + EMA50/200 方向，3ATR 止损、5ATR 移动止盈，
                    交易极少但盈亏比高（PF≈2.4）。
  S4 动量轮动 1d  ：横截面 30 日动量排名前 3 的币做多（可选做空后 3），3.5ATR 止损、8ATR 移动止盈，
                    等权多币种、低换手，PF≈2.7+。
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from indicators import adx, atr, bollinger, donchian, ema, rsi, sma


SIGNAL_COLUMNS = [
    "open_long", "open_short", "close_long", "close_short",
    "atr", "stop_mult", "tp_mult", "trail_mult", "hold_max",
    "max_lots", "add_step_atr",
]


def market_masks(bars: Dict[str, pd.DataFrame], idx: pd.Index, ema_len: int,
                 btc_sym: str = "BTC"):
    """BTC 大盘趋势掩码：BTC 收盘 > EMA(n) 视为多头市场，否则空头市场。

    加密市场内部相关性极高，用大盘方向过滤逆势信号可显著降低回撤
    （真实数据测试：S1 月均 2.4%→3.0%，最大回撤 -41%→-33%）。
    """
    if not ema_len or btc_sym not in bars or len(bars[btc_sym]) < ema_len + 5:
        return None, None
    btc = bars[btc_sym]
    bull = btc["close"] > ema(btc["close"], ema_len)
    bull_m = bull.reindex(idx, method="ffill").fillna(False).to_numpy(bool)
    bear_m = (~bull).reindex(idx, method="ffill").fillna(False).to_numpy(bool)
    return bull_m, bear_m


def _empty_frame(index: pd.Index) -> pd.DataFrame:
    return pd.DataFrame(0.0, index=index, columns=SIGNAL_COLUMNS)


class BaseStrategy:
    key = "BASE"
    name = "基础策略"
    timeframe = "4h"
    params: dict = {}

    def __init__(self, params: dict | None = None):
        self.p = dict(self.params)
        if params:
            self.p.update(params)

    def compute(self, bars: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        raise NotImplementedError

    @staticmethod
    def _finish(out: pd.DataFrame, idx: pd.Index, atr_ser: pd.Series,
                stop_mult: float, tp_mult: float, trail_mult: float,
                hold_max: int = 0, max_lots: int = 1, add_step_atr: float = 0.0) -> pd.DataFrame:
        out["atr"] = pd.Series(np.asarray(atr_ser, dtype=float), index=idx).ffill()
        out["stop_mult"] = float(stop_mult)
        out["tp_mult"] = float(tp_mult)
        out["trail_mult"] = float(trail_mult)
        out["hold_max"] = int(hold_max)
        out["max_lots"] = int(max_lots)
        out["add_step_atr"] = float(add_step_atr)
        for c in ("open_long", "open_short", "close_long", "close_short"):
            out[c] = out[c].astype(bool)
        return out


# ============================================================ S1 趋势跟踪（4h）
class TrendFollowing(BaseStrategy):
    key = "S1"
    name = "趋势跟踪"
    timeframe = "4h"

    def compute(self, bars):
        p = self.p
        result = {}
        for sym, df in bars.items():
            idx = df.index
            out = _empty_frame(idx)
            if len(df) < 220:
                result[sym] = self._finish(out, idx, pd.Series(np.nan, index=idx),
                                           p["stop_atr"], p["tp_atr"], p["trail_atr"])
                continue
            ema_f = ema(df["close"], p["ema_fast"])
            ema_s = ema(df["close"], p["ema_slow"])
            adx_v = adx(df, p["adx_len"])
            atr_v = atr(df, p["atr_len"])
            don_hi, don_lo = donchian(df, p["don_len"])
            exit_hi, exit_lo = donchian(df, 10)

            up = (ema_f > ema_s) & (df["close"] > ema_s)
            dn = (ema_f < ema_s) & (df["close"] < ema_s)
            strength = adx_v > p["adx_min"]

            out["open_long"] = up & strength & (df["close"] > don_hi)
            out["open_short"] = dn & strength & (df["close"] < don_lo)
            out["close_long"] = df["close"] < exit_lo
            out["close_short"] = df["close"] > exit_hi
            em = p.get("market_filter_ema", 0)
            if em:
                bull_m, bear_m = market_masks(bars, idx, em)
                if bull_m is not None:
                    out["open_long"] = out["open_long"].to_numpy(bool) & bull_m
                    out["open_short"] = out["open_short"].to_numpy(bool) & bear_m
            if not p["allow_short"]:
                out["open_short"] = pd.Series(False, index=idx)
                out["close_short"] = pd.Series(False, index=idx)
            result[sym] = self._finish(out, idx, atr_v, p["stop_atr"], p["tp_atr"],
                                       p["trail_atr"], hold_max=p["hold_max"])
        return result


# ============================================================ S2 波段（4h）
class SwingBreakout(BaseStrategy):
    """突破进场 + 固定持仓时间（4 天）的波段策略：不追大趋势，吃启动段。"""
    key = "S2"
    name = "波段"
    timeframe = "4h"

    def compute(self, bars):
        p = self.p
        result = {}
        for sym, df in bars.items():
            idx = df.index
            out = _empty_frame(idx)
            if len(df) < 220:
                result[sym] = self._finish(out, idx, pd.Series(np.nan, index=idx),
                                           p["stop_atr"], p["tp_atr"], p["trail_atr"],
                                           hold_max=p["hold_max"])
                continue
            atr_v = atr(df, p["atr_len"])
            don_hi, don_lo = donchian(df, p["don_len"])
            e_f = ema(df["close"], p["ema_fast"])
            e_s = ema(df["close"], p["ema_slow"])
            up, dn = e_f > e_s, e_f < e_s

            out["open_long"] = up & (df["close"] > don_hi)
            out["open_short"] = dn & (df["close"] < don_lo)
            out["close_long"] = df["close"] < e_f
            out["close_short"] = df["close"] > e_f
            em = p.get("market_filter_ema", 0)
            if em:
                bull_m, bear_m = market_masks(bars, idx, em)
                if bull_m is not None:
                    out["open_long"] = out["open_long"].to_numpy(bool) & bull_m
                    out["open_short"] = out["open_short"].to_numpy(bool) & bear_m
            if not p["allow_short"]:
                out["open_short"] = pd.Series(False, index=idx)
                out["close_short"] = pd.Series(False, index=idx)
            result[sym] = self._finish(out, idx, atr_v, p["stop_atr"], p["tp_atr"],
                                       p["trail_atr"], hold_max=p["hold_max"])
        return result


# ============================================================ S3 突破动量（1d）
class BreakoutMomentum(BaseStrategy):
    key = "S3"
    name = "突破动量"
    timeframe = "1d"

    def compute(self, bars):
        p = self.p
        result = {}
        for sym, df in bars.items():
            idx = df.index
            out = _empty_frame(idx)
            if len(df) < 230:
                result[sym] = self._finish(out, idx, pd.Series(np.nan, index=idx),
                                           p["stop_atr"], p["tp_atr"], p["trail_atr"])
                continue
            atr_v = atr(df, p["atr_len"])
            don_hi, don_lo = donchian(df, p["don_len"])
            exit_hi, exit_lo = donchian(df, 20)
            vol_ma = sma(df["volume"], p["vol_len"])
            vol_ok = df["volume"] > p["vol_mult"] * vol_ma
            ema_f = ema(df["close"], p["ema_fast"])
            ema_s = ema(df["close"], p["ema_slow"])

            out["open_long"] = (df["close"] > don_hi) & vol_ok & (ema_f > ema_s)
            out["open_short"] = (df["close"] < don_lo) & vol_ok & (ema_f < ema_s)
            out["close_long"] = df["close"] < exit_lo
            out["close_short"] = df["close"] > exit_hi
            em = p.get("market_filter_ema", 0)
            if em:
                bull_m, bear_m = market_masks(bars, idx, em)
                if bull_m is not None:
                    out["open_long"] = out["open_long"].to_numpy(bool) & bull_m
                    out["open_short"] = out["open_short"].to_numpy(bool) & bear_m
            if not p["allow_short"]:
                out["open_short"] = pd.Series(False, index=idx)
                out["close_short"] = pd.Series(False, index=idx)
            result[sym] = self._finish(out, idx, atr_v, p["stop_atr"], p["tp_atr"],
                                       p["trail_atr"], hold_max=p["hold_max"])
        return result


# ============================================================ S4 横截面动量轮动（1d）
class CrossSectionalMomentum(BaseStrategy):
    """按 30 日动量在 20 个标的间排名：做多前 N 名、做空后 N 名（可选），排名跌出即离场。

    这是真正的多币种组合策略：同一时刻最多持有 2N 个仓位，每仓 1% 风险，
    币种间相关性低于单币趋势策略，因此回撤更平滑。
    """
    key = "S4"
    name = "动量轮动"
    timeframe = "1d"

    def compute(self, bars):
        p = self.p
        closes = pd.DataFrame({s: df["close"] for s, df in bars.items()}).sort_index()
        roc = closes.pct_change(p["lookback"])
        rank = roc.rank(axis=1, ascending=False)
        n_top = max(1, int(p["top_n"]))
        total = closes.shape[1]
        result = {}
        for sym, df in bars.items():
            idx = df.index
            out = _empty_frame(idx)
            a = atr(df, p["atr_len"])
            r = rank[sym].reindex(idx)
            ro = roc[sym].reindex(idx)
            out["open_long"] = ((r <= n_top) & (ro > p["min_roc"])).fillna(False)
            out["close_long"] = ((r > n_top + p["exit_buffer"]) | (ro < 0)).fillna(False)
            if p["allow_short"] and total >= 2 * n_top:
                out["open_short"] = ((r > total - n_top) & (ro < -p["min_roc"])).fillna(False)
                out["close_short"] = ((r < total - n_top - p["exit_buffer"]) | (ro > 0)).fillna(False)
            else:
                out["open_short"] = pd.Series(False, index=idx)
                out["close_short"] = pd.Series(False, index=idx)
            result[sym] = self._finish(out, idx, a, p["stop_atr"], p["tp_atr"],
                                       p["trail_atr"], hold_max=p["hold_max"])
        return result


STRATEGY_CLASSES = {
    "S1": TrendFollowing,
    "S2": SwingBreakout,
    "S3": BreakoutMomentum,
    "S4": CrossSectionalMomentum,
}


def build_strategy(key: str, params: dict | None = None, overrides: dict | None = None) -> BaseStrategy:
    from settings import STRATEGY_PARAMS
    p = dict(STRATEGY_PARAMS[key])
    if overrides:
        p.update(overrides)
    cls = STRATEGY_CLASSES[key]
    return cls(p if params is None else {**p, **params})


# ============================================================ 趋势仪表盘（供快照/今日信号）
def market_regime(df: pd.DataFrame) -> dict:
    """对单个标的计算趋势状态与评分（-100~+100），仅用已收盘 K 线。"""
    if len(df) < 220:
        return dict(state="数据不足", score=0, ema20=float("nan"), ema60=float("nan"),
                    ema200=float("nan"), rsi14=float("nan"), adx14=float("nan"),
                    atr_pct=float("nan"), trend_1m=float("nan"), trend_3m=float("nan"))
    close = df["close"]
    e20 = float(ema(close, 20).iloc[-1])
    e60 = float(ema(close, 60).iloc[-1])
    e200 = float(ema(close, 200).iloc[-1])
    rsi14 = float(rsi(close, 14).iloc[-1])
    adx14 = float(adx(df, 14).iloc[-1])
    atr_pct = float(atr(df, 14).iloc[-1] / close.iloc[-1])
    c = float(close.iloc[-1])

    score = 0.0
    score += 30 if c > e20 else -30
    score += 25 if e20 > e60 else -25
    score += 25 if e60 > e200 else -25
    score += 20 if adx14 > 25 else (10 if adx14 > 20 else -5)
    score = max(-100.0, min(100.0, score))
    if score >= 45:
        state = "强势多头"
    elif score >= 15:
        state = "偏多震荡"
    elif score <= -45:
        state = "强势空头"
    elif score <= -15:
        state = "偏空震荡"
    else:
        state = "震荡"
    return dict(state=state, score=round(score, 1), ema20=e20, ema60=e60, ema200=e200,
                rsi14=round(rsi14, 1), adx14=round(adx14, 1), atr_pct=round(atr_pct * 100, 2),
                trend_1m=round(float(close.iloc[-1] / close.iloc[-22] - 1) * 100, 2) if len(close) > 22 else float("nan"),
                trend_3m=round(float(close.iloc[-1] / close.iloc[-66] - 1) * 100, 2) if len(close) > 66 else float("nan"))
