"""绩效指标计算：收益/风险/交易统计/月度收益/分币种归因。"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 365.0


def _to_daily(eq_df: pd.DataFrame) -> pd.Series:
    s = eq_df["equity"].copy()
    if not isinstance(s.index, pd.DatetimeIndex):
        s.index = pd.to_datetime(s.index, utc=True)
    daily = s.resample("1D").last().dropna()
    return daily


def max_drawdown(series: pd.Series) -> tuple[float, pd.Timestamp | None, pd.Timestamp | None]:
    if len(series) < 2:
        return 0.0, None, None
    peak = series.cummax()
    dd = series / peak - 1.0
    mdd = float(dd.min())
    if mdd == 0:
        return 0.0, None, None
    end = dd.idxmin()
    start = series.loc[:end].idxmax()
    return mdd, start, end


def compute_metrics(eq_df: pd.DataFrame, trades: pd.DataFrame, capital: float,
                    timeframe: str = "4h") -> dict:
    out: dict = {}
    if eq_df is None or len(eq_df) == 0:
        return {"error": "empty_equity"}
    daily = _to_daily(eq_df)
    if len(daily) < 2:
        return {"error": "too_short"}
    start_eq, end_eq = float(daily.iloc[0]), float(daily.iloc[-1])
    days = max((daily.index[-1] - daily.index[0]).days, 1)
    total_ret = end_eq / start_eq - 1.0
    cagr = (end_eq / start_eq) ** (365.0 / days) - 1.0 if end_eq > 0 else -1.0
    dr = daily.pct_change().dropna()

    # 月度收益
    monthly = daily.resample("ME").last()
    mret = monthly.pct_change()
    mret.iloc[0] = monthly.iloc[0] / start_eq - 1.0
    mret = mret.dropna()

    out.update(
        start=str(daily.index[0].date()), end=str(daily.index[-1].date()), days=days,
        start_equity=round(start_eq, 2), end_equity=round(end_eq, 2),
        total_return=round(total_ret, 4), cagr=round(cagr, 4),
        monthly_mean=round(float(mret.mean()), 4) if len(mret) else 0.0,
        monthly_median=round(float(mret.median()), 4) if len(mret) else 0.0,
        monthly_min=round(float(mret.min()), 4) if len(mret) else 0.0,
        monthly_max=round(float(mret.max()), 4) if len(mret) else 0.0,
        months=len(mret),
        months_ge_20=int((mret >= 0.20).sum()),
        months_ge_20_pct=round(float((mret >= 0.20).mean()) if len(mret) else 0.0, 4),
        months_positive_pct=round(float((mret > 0).mean()) if len(mret) else 0.0, 4),
        sharpe=round(float(dr.mean() / dr.std(ddof=0) * np.sqrt(365)) if dr.std(ddof=0) > 0 else 0.0, 3),
        sortino=round(float(dr.mean() / dr[dr < 0].std(ddof=0) * np.sqrt(365))
                      if len(dr[dr < 0]) > 1 and dr[dr < 0].std(ddof=0) > 0 else 0.0, 3),
        vol_annual=round(float(dr.std(ddof=0) * np.sqrt(365)), 4),
    )
    mdd, dd_start, dd_end = max_drawdown(daily)
    out.update(max_drawdown=round(mdd, 4),
               dd_start=str(dd_start.date()) if dd_start is not None else None,
               dd_end=str(dd_end.date()) if dd_end is not None else None,
               calmar=round(cagr / abs(mdd), 3) if mdd < 0 else None)
    out["avg_daily_return"] = round(float(dr.mean()), 4)

    # 交易统计
    if trades is not None and len(trades):
        t = trades
        wins = t[t["net_pnl"] > 0]
        losses = t[t["net_pnl"] <= 0]
        gross_win = float(wins["net_pnl"].sum())
        gross_loss = float(-losses["net_pnl"].sum())
        out.update(
            trades=len(t), trades_per_month=round(len(t) / max(len(mret), 1), 2),
            trades_per_day=round(len(t) / days, 3),
            win_rate=round(len(wins) / len(t), 4),
            profit_factor=round(gross_win / gross_loss, 3) if gross_loss > 0 else None,
            avg_win=round(float(wins["net_pnl"].mean()), 2) if len(wins) else 0.0,
            avg_loss=round(float(losses["net_pnl"].mean()), 2) if len(losses) else 0.0,
            expectancy_R=round(float(t["r_multiple"].mean()), 3),
            avg_R_win=round(float(wins["r_multiple"].mean()), 3) if len(wins) else 0.0,
            avg_R_loss=round(float(losses["r_multiple"].mean()), 3) if len(losses) else 0.0,
            best_trade=round(float(t["net_pnl"].max()), 2),
            worst_trade=round(float(t["net_pnl"].min()), 2),
            avg_bars_held=round(float(t["bars_held"].mean()), 1),
            long_trades=int((t["direction"] > 0).sum()), short_trades=int((t["direction"] < 0).sum()),
            liquidations=int((t["reason"] == "liquidation").sum()),
            stop_losses=int((t["reason"] == "stop_loss").sum()),
            take_profits=int((t["reason"] == "take_profit").sum()),
            signal_exits=int((t["reason"] == "signal_exit").sum()),
            fees_paid=round(float(t["fees"].sum()), 2),
            funding_paid=round(float(t["funding"].sum()), 2),
            fees_pct_capital=round(float(t["fees"].sum()) / capital, 4),
            funding_pct_capital=round(float(t["funding"].sum()) / capital, 4),
            net_pnl=round(float(t["net_pnl"].sum()), 2),
            avg_trade_pnl=round(float(t["net_pnl"].mean()), 2),
        )
        out["fee_drag_pct_of_gross"] = (
            round(float(t["fees"].sum()) / (gross_win + gross_loss) * 100, 2) if (gross_win + gross_loss) > 0 else None)
    else:
        out.update(trades=0, trades_per_month=0.0, trades_per_day=0.0, win_rate=0.0,
                   profit_factor=None, expectancy_R=0.0, liquidations=0)
    # 持仓暴露
    if "n_positions" in eq_df.columns:
        expo = eq_df["n_positions"] > 0
        out["exposure_pct"] = round(float(expo.mean()), 4)
        out["avg_positions"] = round(float(eq_df["n_positions"].mean()), 2)
        out["avg_gross_leverage"] = round(float((eq_df["gross_notional"] / eq_df["equity"].replace(0, np.nan)).median()), 2)
    return out


def monthly_table(eq_df: pd.DataFrame) -> pd.DataFrame:
    daily = _to_daily(eq_df)
    if len(daily) < 2:
        return pd.DataFrame(columns=["month", "return", "equity_end"])
    monthly = daily.resample("ME").last()
    ret = monthly.pct_change()
    ret.iloc[0] = monthly.iloc[0] / daily.iloc[0] - 1.0
    df = pd.DataFrame({"month": [d.strftime("%Y-%m") for d in monthly.index],
                       "return": ret.values, "equity_end": monthly.values})
    return df.reset_index(drop=True)


def monthly_matrix(eq_df: pd.DataFrame) -> pd.DataFrame:
    """年 × 月 的收益矩阵（供 Excel 热力图与报告）。"""
    mt = monthly_table(eq_df)
    if not len(mt):
        return pd.DataFrame()
    mt = mt.copy()
    mt["year"] = [m[:4] for m in mt["month"]]
    mt["mon"] = [int(m[5:7]) for m in mt["month"]]
    return mt.pivot_table(index="year", columns="mon", values="return", aggfunc="first")


def per_symbol_table(trades: pd.DataFrame) -> pd.DataFrame:
    if trades is None or not len(trades):
        return pd.DataFrame()
    g = trades.groupby("symbol")
    rows = []
    for sym, t in g:
        wins = t[t["net_pnl"] > 0]
        losses = t[t["net_pnl"] <= 0]
        gw, gl = wins["net_pnl"].sum(), -losses["net_pnl"].sum()
        rows.append(dict(symbol=sym, trades=len(t),
                         win_rate=round(len(wins) / len(t), 3),
                         net_pnl=round(float(t["net_pnl"].sum()), 2),
                         avg_R=round(float(t["r_multiple"].mean()), 3),
                         profit_factor=round(float(gw / gl), 2) if gl > 0 else None,
                         fees=round(float(t["fees"].sum()), 2),
                         funding=round(float(t["funding"].sum()), 2),
                         best=round(float(t["net_pnl"].max()), 2),
                         worst=round(float(t["net_pnl"].min()), 2)))
    return pd.DataFrame(rows).sort_values("net_pnl", ascending=False).reset_index(drop=True)
