"""事件驱动、多标的、多策略组合回测引擎（逐 K 线，杜绝未来函数）。

执行模型
--------
1. 第 i 根 K 线**收盘**产生信号（策略只看到 <=i 的数据）；
2. 第 i+1 根 K 线**开盘价**成交（加滑点 + taker 手续费）；
3. 持仓期间逐 bar 检查：跳空/止损/止盈/移动止损/爆仓/资金费率/时间止损；
4. 同一根 bar 内止损与止盈都触发时，按**先止损**的保守假设处理；
5. 权益 = 初始资金 + 已实现盈亏 - 手续费 - 资金费 + 浮盈浮亏；
6. 组合级风控：单日/单周亏损熔断、月度回撤熔断、单币敞口上限、总敞口上限、
   保证金占用上限、每日新开仓次数上限、最大同时持仓数。

杠杆只影响保证金与爆仓价，不放大单笔风险金额；单笔风险由"止损距离 × 仓位"决定。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import settings as S


# ------------------------------------------------------------------ 数据结构
@dataclass
class Position:
    strat: str
    sym: str
    direction: int
    qty: float = 0.0                 # 绝对数量（币）
    avg_entry: float = 0.0
    risk_amount: float = 0.0
    stop_dist: float = 0.0
    stop: float = 0.0
    tp: float = 0.0
    trail_dist: float = 0.0
    trail_stop: float = -1e18
    leverage: float = 3.0
    lots: int = 0
    max_lots: int = 1
    add_step_atr: float = 0.0
    entry_time: int = 0
    entry_idx: int = 0
    entry_atr: float = 0.0
    hold_max: int = 0
    entry_fee: float = 0.0
    funding_paid: float = 0.0
    liq_price: float = 0.0
    bars_held: int = 0
    last_add_price: float = 0.0

    @property
    def notional(self) -> float:
        return self.qty * self.avg_entry

    def unrealized(self, price: float) -> float:
        return (price - self.avg_entry) * self.qty * self.direction


@dataclass
class PendingOrder:
    action: str
    strat: str
    sym: str
    direction: int
    signal_idx: int
    signal_time: int
    atr: float
    stop_mult: float
    tp_mult: float
    trail_mult: float
    hold_max: int
    max_lots: int
    add_step_atr: float
    reason: str = "signal"


@dataclass
class BacktestResult:
    name: str
    timeframe: str
    equity: pd.DataFrame
    trades: pd.DataFrame
    metrics: dict
    monthly: pd.DataFrame
    per_symbol: pd.DataFrame
    meta: dict = field(default_factory=dict)
    open_positions: dict = field(default_factory=dict)


# ------------------------------------------------------------------ 引擎
class Backtester:
    def __init__(self, capital: float, bars: Dict[str, pd.DataFrame], timeframe: str,
                 strategies: list, profile: str = "标准",
                 funding: Optional[Dict[str, pd.Series]] = None,
                 name: str = "backtest", fee_model: str = "swap_taker",
                 slippage_mult: float = 1.0, fee_mult: float = 1.0,
                 funding_mult: float = 1.0, start: Optional[str] = None,
                 end: Optional[str] = None, verbose: bool = False,
                 close_at_end: bool = True, trade_start: Optional[str] = None):
        self.capital = float(capital)
        self.close_at_end = close_at_end
        self.trade_start = trade_start
        self.timeframe = timeframe
        self.strategies = strategies
        self.profile_name = profile
        self.profile = dict(S.PROFILES[profile])
        self.funding = funding or {}
        self.name = name
        self.fee_model = fee_model
        self.slippage_mult = slippage_mult
        self.fee_mult = fee_mult
        self.funding_mult = funding_mult
        self.verbose = verbose

        start_ms = pd.Timestamp(start or S.BACKTEST[f"start_{timeframe}"], tz="UTC").value // 10**6
        end_ms = pd.Timestamp(end or S.BACKTEST["end"], tz="UTC").value // 10**6

        self.bars: Dict[str, pd.DataFrame] = {}
        for sym, df in bars.items():
            d = df[(df.index >= start_ms) & (df.index <= end_ms)].copy()
            if len(d) < 30:
                continue
            self.bars[sym] = d
        self.ts_index = {sym: {int(t): i for i, t in enumerate(df.index)}
                         for sym, df in self.bars.items()}
        self.arrays = {sym: dict(
            open=df["open"].to_numpy(float), high=df["high"].to_numpy(float),
            low=df["low"].to_numpy(float), close=df["close"].to_numpy(float),
            volume=df["volume"].to_numpy(float),
            time=df.index.to_numpy(np.int64)) for sym, df in self.bars.items()}
        self.timeline = sorted({int(t) for df in self.bars.values() for t in df.index})
        if trade_start:
            _ts = pd.Timestamp(trade_start, tz="UTC").value // 10**6
            self.timeline = [t for t in self.timeline if t >= _ts]

        self.signals: Dict[tuple, dict] = {}
        for st in strategies:
            sig = st.compute(self.bars)
            for sym, frame in sig.items():
                if sym not in self.bars:
                    continue
                f = frame.reindex(self.bars[sym].index)
                self.signals[(st.key, sym)] = dict(
                    open_long=f["open_long"].fillna(False).to_numpy(bool),
                    open_short=f["open_short"].fillna(False).to_numpy(bool),
                    close_long=f["close_long"].fillna(False).to_numpy(bool),
                    close_short=f["close_short"].fillna(False).to_numpy(bool),
                    atr=f["atr"].to_numpy(float),
                    stop_mult=float(f["stop_mult"].iloc[0]),
                    tp_mult=float(f["tp_mult"].iloc[0]),
                    trail_mult=float(f["trail_mult"].iloc[0]),
                    hold_max=int(f["hold_max"].iloc[0]),
                    max_lots=int(f["max_lots"].iloc[0]),
                    add_step_atr=float(f["add_step_atr"].iloc[0]),
                )
        self._funding_t = {sym: np.array(sorted(s.index), dtype=np.int64) if len(s) else np.array([], dtype=np.int64)
                           for sym, s in self.funding.items()}
        self._funding_v = {sym: s.to_numpy(float) for sym, s in self.funding.items()}
        # 引擎运行期状态
        self._block_until = 0
        self._orders_today = 0
        self._equity_now = self.capital
        if verbose:
            print(f"[{name}] symbols={len(self.bars)} timeline={len(self.timeline)} signals={len(self.signals)}")

    # ------------------------------------------------ 主循环
    def run(self) -> BacktestResult:
        cash = self.capital
        fees_total = 0.0
        funding_total = 0.0
        positions: Dict[tuple, Position] = {}
        pending: Dict[tuple, PendingOrder] = {}
        trades: List[dict] = []
        equity_rows: List[tuple] = []
        last_close: Dict[str, float] = {}
        prev_t = self.timeline[0] if self.timeline else 0
        cur_day = cur_week = cur_month = None
        day0_eq = week0_eq = month0_eq = self.capital
        self._block_until = 0
        self._orders_today = 0
        self._peak_equity = self.capital
        monthly_cut = False

        for t in self.timeline:
            dt = pd.Timestamp(t, unit="ms")
            d_key, w_key, m_key = dt.date(), dt.isocalendar()[:2], (dt.year, dt.month)
            if d_key != cur_day:
                cur_day, day0_eq, self._orders_today = d_key, self._equity_now, 0
            if w_key != cur_week:
                cur_week, week0_eq = w_key, self._equity_now
            if m_key != cur_month:
                cur_month, month0_eq, monthly_cut = m_key, self._equity_now, False

            for sym, arr in self.arrays.items():
                i = self.ts_index[sym].get(t)
                if i is None:
                    continue
                o, h, l, c = arr["open"][i], arr["high"][i], arr["low"][i], arr["close"][i]
                if not np.isfinite(c) or c <= 0:
                    continue

                # (1) 执行上一根收盘排队的开盘订单
                cash, fees_total = self._execute_pending(
                    sym, i, t, o, positions, pending, cash, fees_total, trades)

                # (2) 资金费率（结算点落在 (prev_t, t] 内）
                if sym in self._funding_t and len(self._funding_t[sym]):
                    rate_sum = self._funding_between(sym, prev_t, t)
                    if rate_sum != 0.0:
                        for key in [k for k in positions if k[1] == sym]:
                            pos = positions[key]
                            delta = pos.direction * rate_sum * pos.notional * self.funding_mult
                            cash -= delta
                            funding_total += delta
                            pos.funding_paid += delta

                # (3) 持仓风控：止损/止盈/移动止损/爆仓
                for key in [k for k in positions if k[1] == sym]:
                    pos = positions[key]
                    trad = self._manage_bar(pos, i, t, o, h, l, c)
                    if trad is not None:
                        cash += pos.unrealized(trad["exit_price"]) - trad["exit_fee"]
                        fees_total += trad["exit_fee"]
                        self._record_trade(pos, trad, trades)
                        del positions[key]

                # (4) 收盘：更新移动止损、生成新信号
                for st in self.strategies:
                    skey = (st.key, sym)
                    sg = self.signals.get(skey)
                    if sg is None:
                        continue
                    pos = positions.get(skey)
                    if pos is not None:
                        pos.bars_held += 1
                        if pos.trail_dist > 0:
                            if pos.direction > 0:
                                pos.trail_stop = max(pos.trail_stop, h - pos.trail_dist)
                                pos.stop = max(pos.stop, pos.trail_stop)
                            else:
                                pos.trail_stop = min(pos.trail_stop, l + pos.trail_dist)
                                pos.stop = min(pos.stop, pos.trail_stop)
                        if (pos.direction > 0 and sg["close_long"][i]) or \
                           (pos.direction < 0 and sg["close_short"][i]):
                            pending[skey] = self._mk_pending("exit", st.key, sym, pos.direction, i, t, sg)
                        elif pos.max_lots > 1 and pos.lots < pos.max_lots and pos.add_step_atr > 0:
                            step = pos.add_step_atr * pos.entry_atr
                            if step > 0 and np.isfinite(step) and (
                                    (pos.direction > 0 and c <= pos.avg_entry - step) or
                                    (pos.direction < 0 and c >= pos.avg_entry + step)):
                                pending[skey] = self._mk_pending("add", st.key, sym, pos.direction, i, t, sg)
                    else:
                        long_sig, short_sig = sg["open_long"][i], sg["open_short"][i]
                        if long_sig or short_sig:
                            direction = 1 if long_sig else -1
                            pending[skey] = self._mk_pending("enter", st.key, sym, direction, i, t, sg)

                last_close[sym] = c

            # (5) 组合权益、熔断、下单预算
            eq = self._equity(cash, positions, last_close)
            self._equity_now = eq
            self._peak_equity = max(getattr(self, "_peak_equity", self.capital), eq)
            gross = sum(p.notional for p in positions.values())
            equity_rows.append((t, eq, cash, len(positions), gross))

            if eq <= day0_eq * (1 - self.profile["daily_loss_stop"]):
                self._block_until = max(self._block_until, t + 86_400_000)
            if eq <= week0_eq * (1 - self.profile["weekly_loss_stop"]):
                self._block_until = max(self._block_until, t + 7 * 86_400_000)
            if eq <= month0_eq * (1 - self.profile["monthly_dd_stop"]) and not monthly_cut:
                monthly_cut = True
                self._block_until = max(self._block_until, t + 30 * 86_400_000)
                if self.verbose:
                    print(f"[{self.name}] 月度回撤熔断 @ {dt} equity={eq:.1f}")

            prev_t = t

        # (6) 期末处理：默认强制平仓；close_at_end=False 时保留未平仓（供模拟盘回放）
        end_t = self.timeline[-1] if self.timeline else 0
        open_positions = {}
        if self.close_at_end:
            for key in list(positions):
                pos = positions[key]
                price = last_close.get(pos.sym, pos.avg_entry)
                trad = dict(exit_time=int(end_t), exit_price=price,
                            exit_fee=pos.qty * price * self._fee(), reason="end_of_test")
                cash += pos.unrealized(price) - trad["exit_fee"]
                fees_total += trad["exit_fee"]
                self._record_trade(pos, trad, trades)
                del positions[key]
            equity_rows.append((int(end_t), cash, cash, 0, 0.0))
        else:
            for key, pos in positions.items():
                open_positions[f"{pos.strat}|{pos.sym}"] = dict(
                    strategy=pos.strat, symbol=pos.sym, direction=pos.direction, qty=pos.qty,
                    entry_price=pos.avg_entry, entry_time=int(pos.entry_time),
                    stop=pos.stop, tp=pos.tp, trail_dist=pos.trail_dist, trail_stop=pos.trail_stop,
                    hold_max=pos.hold_max, risk_amount=pos.risk_amount, stop_dist=pos.stop_dist,
                    entry_fee=pos.entry_fee, funding=pos.funding_paid, bars_held=pos.bars_held,
                    leverage=pos.leverage, liq_price=pos.liq_price, entry_atr=pos.entry_atr)
            eq_end = self._equity(cash, positions, last_close)
            gross_end = sum(p.notional for p in positions.values())
            equity_rows.append((int(end_t), eq_end, cash, len(positions), gross_end))

        # (7) 组装
        eq_df = pd.DataFrame(equity_rows, columns=["timestamp_ms", "equity", "cash", "n_positions", "gross_notional"])
        eq_df["datetime"] = pd.to_datetime(eq_df["timestamp_ms"], unit="ms", utc=True)
        eq_df = eq_df.drop_duplicates("timestamp_ms", keep="last").set_index("datetime")

        trades_df = pd.DataFrame(trades)
        if len(trades_df):
            trades_df["entry_time"] = pd.to_datetime(trades_df["entry_time"], unit="ms", utc=True)
            trades_df["exit_time"] = pd.to_datetime(trades_df["exit_time"], unit="ms", utc=True)
            trades_df = trades_df.sort_values("exit_time").reset_index(drop=True)

        from metrics import compute_metrics, monthly_table, per_symbol_table
        metrics = compute_metrics(eq_df, trades_df, self.capital, self.timeframe)
        monthly = monthly_table(eq_df)
        per_symbol = per_symbol_table(trades_df)
        meta = dict(name=self.name, timeframe=self.timeframe, profile=self.profile_name,
                    strategies=[st.key for st in self.strategies],
                    symbols=sorted(self.bars), start=str(eq_df.index[0]), end=str(eq_df.index[-1]),
                    fee_model=self.fee_model, fees_total=round(fees_total, 2),
                    funding_total=round(funding_total, 2),
                    slippage_mult=self.slippage_mult, fee_mult=self.fee_mult,
                    funding_mult=self.funding_mult)
        return BacktestResult(self.name, self.timeframe, eq_df, trades_df, metrics, monthly, per_symbol, meta,
                              open_positions=open_positions)

    # ------------------------------------------------ 订单执行
    def _execute_pending(self, sym, i, t, o, positions, pending, cash, fees_total, trades):
        for key in [k for k in pending if k[1] == sym]:
            od = pending.pop(key)
            if od.signal_idx >= i:
                continue
            if od.action == "exit":
                pos = positions.get(key)
                if pos is not None:
                    price = o * (1 - pos.direction * self._slip(sym))
                    fee = pos.qty * price * self._fee()
                    trades_tmp = dict(exit_time=int(t), exit_price=price, exit_fee=fee, reason="signal_exit")
                    cash += pos.unrealized(price) - fee
                    fees_total += fee
                    self._record_trade(pos, trades_tmp, trades)
                    del positions[key]
                continue

            if od.action == "add":
                pos = positions.get(key)
                if pos is None or pos.lots >= pos.max_lots:
                    continue
                price = o * (1 + pos.direction * self._slip(sym))
                add_qty = pos.risk_amount / max(pos.max_lots, 1) / max(pos.stop_dist, 1e-12)
                add_qty = self._cap_qty(price, add_qty, sym, self._equity_now, positions)
                if add_qty <= 0 or add_qty * price < 5.0:
                    continue
                fee = add_qty * price * self._fee()
                new_qty = pos.qty + add_qty
                pos.avg_entry = (pos.avg_entry * pos.qty + price * add_qty) / new_qty
                pos.qty = new_qty
                pos.lots += 1
                pos.last_add_price = price
                pos.entry_fee += fee
                cash -= fee
                fees_total += fee
                pos.stop = pos.avg_entry - pos.direction * pos.stop_dist
                continue

            # enter
            if key in positions:
                continue
            if t < self._block_until or self._orders_today >= S.PORTFOLIO_RULES["max_new_orders_per_day"]:
                continue
            if len(positions) >= self.profile["max_positions"]:
                continue
            if not np.isfinite(od.atr) or od.atr <= 0:
                continue
            price = o * (1 + od.direction * self._slip(sym))
            stop_dist = od.stop_mult * od.atr
            if stop_dist <= 0:
                continue
            risk_amt = self._equity_now * S.BASE_RISK.get(od.strat, 0.01) * self.profile["risk_mult"]
            risk_amt *= self._dd_risk_scale()
            qty = risk_amt / stop_dist
            qty = self._cap_qty(price, qty, sym, self._equity_now, positions)
            if qty <= 0 or qty * price < 5.0:
                continue
            fee = qty * price * self._fee()
            cash -= fee
            fees_total += fee
            lev = self._lev_for_stop(sym, stop_dist, price)
            pos = Position(
                strat=od.strat, sym=sym, direction=od.direction, qty=qty, avg_entry=price,
                risk_amount=qty * stop_dist, stop_dist=stop_dist,
                stop=price - od.direction * stop_dist,
                tp=price + od.direction * od.tp_mult * od.atr if od.tp_mult > 0 else 0.0,
                trail_dist=od.trail_mult * od.atr if od.trail_mult > 0 else 0.0,
                leverage=lev, lots=1, max_lots=max(1, od.max_lots), add_step_atr=od.add_step_atr,
                entry_time=int(t), entry_idx=i, entry_atr=od.atr, hold_max=od.hold_max,
                entry_fee=fee,
                liq_price=price * (1 - od.direction * (1.0 / lev - S.MAINT_MARGIN)))
            positions[key] = pos
            self._orders_today += 1
        return cash, fees_total

    def _cap_qty(self, price, qty, sym, equity, positions) -> float:
        if qty <= 0 or equity <= 0 or price <= 0:
            return 0.0
        lev = self._lev(sym)
        notional = qty * price
        coin_notional = sum(p.notional for p in positions.values() if p.sym == sym)
        cap_coin = max(0.0, equity * self.profile["coin_notional_cap"] - coin_notional)
        gross = sum(p.notional for p in positions.values())
        cap_gross = max(0.0, equity * self.profile["gross_cap"] - gross)
        margin = sum(p.notional / p.leverage for p in positions.values())
        cap_margin = max(0.0, equity * self.profile["margin_cap"] - margin) * lev
        return max(0.0, min(notional, cap_coin, cap_gross, cap_margin)) / price

    def _manage_bar(self, pos: Position, i, t, o, h, l, c) -> Optional[dict]:
        slip = self._slip(pos.sym)
        fee = self._fee()
        # 爆仓（极端跳空保护）
        if pos.direction > 0 and l <= pos.liq_price:
            fill = min(o, pos.liq_price) * (1 - slip)
            return dict(exit_time=int(t), exit_price=fill, exit_fee=pos.qty * fill * fee, reason="liquidation")
        if pos.direction < 0 and h >= pos.liq_price:
            fill = max(o, pos.liq_price) * (1 + slip)
            return dict(exit_time=int(t), exit_price=fill, exit_fee=pos.qty * fill * fee, reason="liquidation")
        # 止损
        if pos.direction > 0 and l <= pos.stop:
            fill = min(o, pos.stop) * (1 - slip)
            return dict(exit_time=int(t), exit_price=fill, exit_fee=pos.qty * fill * fee, reason="stop_loss")
        if pos.direction < 0 and h >= pos.stop:
            fill = max(o, pos.stop) * (1 + slip)
            return dict(exit_time=int(t), exit_price=fill, exit_fee=pos.qty * fill * fee, reason="stop_loss")
        # 止盈
        if pos.tp > 0:
            if pos.direction > 0 and h >= pos.tp:
                fill = max(o, pos.tp) * (1 - slip)
                return dict(exit_time=int(t), exit_price=fill, exit_fee=pos.qty * fill * fee, reason="take_profit")
            if pos.direction < 0 and l <= pos.tp:
                fill = min(o, pos.tp) * (1 + slip)
                return dict(exit_time=int(t), exit_price=fill, exit_fee=pos.qty * fill * fee, reason="take_profit")
        # 时间止损
        if pos.hold_max > 0 and pos.bars_held >= pos.hold_max:
            fill = c * (1 - pos.direction * slip)
            return dict(exit_time=int(t), exit_price=fill, exit_fee=pos.qty * fill * fee, reason="time_stop")
        return None

    def _record_trade(self, pos: Position, trad: dict, trades: List[dict]):
        pnl = pos.unrealized(trad["exit_price"])
        total_fee = pos.entry_fee + trad["exit_fee"]
        net = pnl - total_fee - pos.funding_paid
        risk = max(pos.risk_amount, 1e-9)
        trades.append(dict(
            strategy=pos.strat, symbol=pos.sym, direction=pos.direction,
            entry_time=int(pos.entry_time), exit_time=int(trad["exit_time"]),
            entry_price=pos.avg_entry, exit_price=trad["exit_price"],
            qty=pos.qty, notional=pos.notional, leverage=pos.leverage, lots=pos.lots,
            stop_dist=pos.stop_dist, risk_amount=risk, pnl=pnl, fees=total_fee,
            funding=pos.funding_paid, net_pnl=net, r_multiple=net / risk,
            bars_held=pos.bars_held, reason=trad["reason"]))

    # ------------------------------------------------ 工具
    def _fee(self) -> float:
        base = S.FEES["swap_taker"] if "swap" in self.fee_model else S.FEES["spot_taker"]
        return base * self.fee_mult

    def _slip(self, sym: str) -> float:
        return S.SLIPPAGE_BPS.get(sym, S.SLIPPAGE_BPS["default"]) / 10000.0 * self.slippage_mult

    def _lev(self, sym: str) -> float:
        return float(S.LEVERAGE.get(sym, S.LEVERAGE["default"]))

    def _lev_for_stop(self, sym: str, stop_dist: float, price: float) -> float:
        """按止损距离反推安全杠杆：保证 stop_pct + 维持保证金 + 5% 缓冲 < 1/杠杆，
        即"先触发止损、后接近爆仓价"。波动越大的币杠杆越低（可低至 1x）。"""
        stop_pct = max(stop_dist / max(price, 1e-12), 0.001)
        safe = 1.0 / (stop_pct + S.MAINT_MARGIN + 0.05)
        return float(max(1.0, min(self._lev(sym), np.floor(safe))))

    def _dd_risk_scale(self) -> float:
        """组合回撤节流：权益相对峰值回撤越深，新开仓风险乘数越低（只减不增）。

        profile 里 dd_throttle = ((回撤阈值, 乘数), ...)，取满足条件的最后一档；
        用于把最大回撤压到目标区间内（例如 30% 回撤后风险减半、50% 后降到 25%）。
        """
        thr = self.profile.get("dd_throttle")
        if not thr:
            return 1.0
        peak = max(getattr(self, "_peak_equity", self.capital), 1e-9)
        dd = self._equity_now / peak - 1.0
        scale = 1.0
        for level, mult in thr:
            if dd <= -abs(level):
                scale = float(mult)
        return scale

    def _equity(self, cash, positions, last_close) -> float:
        eq = cash
        for pos in positions.values():
            eq += pos.unrealized(last_close.get(pos.sym, pos.avg_entry))
        return eq

    def _funding_between(self, sym: str, t0: int, t1: int) -> float:
        arr_t, arr_v = self._funding_t[sym], self._funding_v[sym]
        if len(arr_t) == 0:
            return 0.0
        lo = int(np.searchsorted(arr_t, t0, side="right"))
        hi = int(np.searchsorted(arr_t, t1, side="right"))
        return float(arr_v[lo:hi].sum())

    @staticmethod
    def _mk_pending(action, strat, sym, direction, i, t, sg) -> PendingOrder:
        return PendingOrder(action=action, strat=strat, sym=sym, direction=direction,
                            signal_idx=i, signal_time=int(t),
                            atr=float(sg["atr"][i]) if np.isfinite(sg["atr"][i]) else float("nan"),
                            stop_mult=sg["stop_mult"], tp_mult=sg["tp_mult"],
                            trail_mult=sg["trail_mult"], hold_max=sg["hold_max"],
                            max_lots=sg["max_lots"], add_step_atr=sg["add_step_atr"])
