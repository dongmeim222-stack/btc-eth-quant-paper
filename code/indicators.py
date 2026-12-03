"""技术指标库：全部为"截至当前 bar 收盘"可用的因果计算（无未来函数）。

所有函数输入 pandas.Series（按时间升序的 K 线），输出等长 Series/DataFrame。
实现只用 rolling / ewm / shift，保证在 t 时刻仅使用 <=t 的数据。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rma(s: pd.Series, n: int) -> pd.Series:
    """Wilder 平滑（等价于 alpha=1/n 的 EMA）。"""
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return rma(true_range(df), n)


def rsi(s: pd.Series, n: int = 14) -> pd.Series:
    delta = s.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    rs = rma(gain, n) / rma(loss, n).replace(0.0, np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    return out.fillna(50.0)


def adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    up = df["high"].diff()
    dn = -df["low"].diff()
    plus_dm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    tr = rma(true_range(df), n)
    plus_di = 100.0 * rma(plus_dm, n) / tr.replace(0.0, np.nan)
    minus_di = 100.0 * rma(minus_dm, n) / tr.replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return rma(dx.fillna(0.0), n)


def bollinger(s: pd.Series, n: int = 20, k: float = 2.0):
    mid = sma(s, n)
    sd = s.rolling(n, min_periods=n).std(ddof=0)
    return mid - k * sd, mid, mid + k * sd


def donchian(df: pd.DataFrame, n: int = 20):
    """返回 (前 n 根的最高价, 前 n 根的最低价)；shift(1) 保证不含当前 bar 自身。"""
    hi = df["high"].rolling(n, min_periods=n).max().shift(1)
    lo = df["low"].rolling(n, min_periods=n).min().shift(1)
    return hi, lo


def roc(s: pd.Series, n: int) -> pd.Series:
    return s.pct_change(n)


def rolling_vol(returns: pd.Series, n: int, periods_per_year: int) -> pd.Series:
    return returns.rolling(n, min_periods=max(5, n // 3)).std(ddof=0) * np.sqrt(periods_per_year)


def zscore(s: pd.Series, n: int) -> pd.Series:
    m = s.rolling(n, min_periods=n).mean()
    sd = s.rolling(n, min_periods=n).std(ddof=0)
    return (s - m) / sd.replace(0.0, np.nan)


PERIODS_PER_YEAR = {"1h": 24 * 365, "4h": 6 * 365, "1d": 365}


def add_common_indicators(df: pd.DataFrame, atr_len: int = 14) -> pd.DataFrame:
    """在 K 线 DataFrame 上追加常用指标列（供策略与快照复用）。"""
    out = df.copy()
    out["atr"] = atr(out, atr_len)
    out["rsi"] = rsi(out["close"], 14)
    out["adx"] = adx(out, 14)
    out["ema20"] = ema(out["close"], 20)
    out["ema60"] = ema(out["close"], 60)
    out["ema200"] = ema(out["close"], 200)
    bb_lo, bb_mid, bb_hi = bollinger(out["close"], 20, 2.0)
    out["bb_lower"], out["bb_mid"], out["bb_upper"] = bb_lo, bb_mid, bb_hi
    return out
