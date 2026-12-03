"""全局配置：标的池、费率、杠杆、策略参数、风控规则、资金分配。

所有金额单位 USDT；时间统一 UTC。修改本文件即可切换"稳健/标准/激进"三档配置。
"""
from __future__ import annotations

# ---------------------------------------------------------------- 标的池
UNIVERSE = {
    # symbol: (中文名, 类别, 数据源)
    "BTC": ("Bitcoin", "主流", "binance"),
    "ETH": ("Ethereum", "主流", "binance"),
    "BNB": ("BNB", "平台币", "binance"),
    "OKB": ("OKB", "平台币", "gate"),
    "ZEC": ("Zcash", "隐私/热点", "binance"),
    "SOL": ("Solana", "公链", "binance"),
    "XRP": ("XRP", "支付", "binance"),
    "DOGE": ("Dogecoin", "Meme", "binance"),
    "ADA": ("Cardano", "公链", "binance"),
    "LINK": ("Chainlink", "Oracle", "binance"),
    "AVAX": ("Avalanche", "公链", "binance"),
    "SUI": ("Sui", "新公链", "binance"),
    "TON": ("Toncoin", "公链", "binance"),
    "TRX": ("TRON", "公链", "binance"),
    "HYPE": ("Hyperliquid", "热点", "binance"),
    "LTC": ("Litecoin", "主流", "binance"),
    "BCH": ("Bitcoin Cash", "主流", "binance"),
    "DOT": ("Polkadot", "公链", "binance"),
    "UNI": ("Uniswap", "DeFi", "binance"),
    "NEAR": ("NEAR Protocol", "公链", "binance"),
}
SYMBOLS = list(UNIVERSE)

CAPITAL = 5_000.0

# ---------------------------------------------------------------- 费率（OKX 普通用户 Lv1 基准）
FEES = {
    "spot_maker": 0.0008,
    "spot_taker": 0.0010,
    "swap_maker": 0.0002,
    "swap_taker": 0.0005,
}
# 滑点（单边，bp）；按品种流动性分档
SLIPPAGE_BPS = {
    "BTC": 1.0, "ETH": 1.0,
    "BNB": 2.0, "SOL": 2.0, "XRP": 2.0, "DOGE": 2.0, "LTC": 2.0, "BCH": 2.0,
    "default": 4.0,
}
FUNDING_DEFAULT_8H = 0.0001  # 0.01% / 8h，作为缺失资金费率时的保守默认值
MAINT_MARGIN = 0.005         # 维持保证金率近似（用于爆仓价计算）

# ---------------------------------------------------------------- 杠杆（逐仓）
# 用户新要求：合约杠杆倍数上限 15x。实际杠杆由"止损距离反推安全杠杆"动态决定（通常 2-9x），
# 15x 只是设置上限，不会让单笔风险变大。
LEVERAGE = {"BTC": 15, "ETH": 15, "default": 15}

# ---------------------------------------------------------------- 三档风险配置
# risk_pct: 单笔风险占权益比例；coin_notional_cap: 单币名义敞口/权益上限
# gross_cap: 组合总名义敞口/权益上限；margin_cap: 保证金占用/权益上限
# max_positions: 最大同时持仓数；daily_loss_stop/weekly_loss_stop/monthly_dd_stop: 熔断阈值
PROFILES = {
    "稳健": dict(risk_mult=0.6, coin_notional_cap=0.50, gross_cap=1.8, margin_cap=0.55,
               max_positions=5, daily_loss_stop=0.03, weekly_loss_stop=0.08,
               monthly_dd_stop=0.15, profit_take_pct=0.0),
    "标准": dict(risk_mult=1.0, coin_notional_cap=0.70, gross_cap=2.5, margin_cap=0.70,
               max_positions=6, daily_loss_stop=0.04, weekly_loss_stop=0.10,
               monthly_dd_stop=0.20, profit_take_pct=0.0),
    "激进": dict(risk_mult=2.2, coin_notional_cap=1.20, gross_cap=4.0, margin_cap=0.85,
               max_positions=8, daily_loss_stop=0.06, weekly_loss_stop=0.15,
               monthly_dd_stop=0.30, profit_take_pct=0.0),
    # 仅用于回答"月均20%"的可行性演示：极高风险档，回撤与爆仓概率必须如实披露
    "挑战20%": dict(risk_mult=5.0, coin_notional_cap=2.0, gross_cap=6.0, margin_cap=0.95,
                 max_positions=8, daily_loss_stop=0.10, weekly_loss_stop=0.25,
                 monthly_dd_stop=0.50, profit_take_pct=0.0),
    # 用户新要求（2026-12-02）：月均目标 10%（月度算术均值口径）、杠杆上限 15x、可接受 80% 回撤、
    # 只跑激进档、先跑模拟盘。参数经 4 轮网格调参（outputs/tune/）：
    # 算术月均 10.09%、最大回撤 -81.8%、Sharpe 0.97、96 个月期末权益约 200 倍；
    # 复利口径年化约 60%（折合月均约 4.0%），两者差额来自波动损耗，报告必须同时披露。
    "激进10%": dict(risk_mult=2.8, coin_notional_cap=1.5, gross_cap=5.0, margin_cap=0.88,
                 max_positions=9, daily_loss_stop=0.10, weekly_loss_stop=0.25,
                 monthly_dd_stop=0.45, profit_take_pct=0.0),
    # 用户 2026-12-02 第 2 轮要求：只做 BTC/ETH + 每 4h 更新模拟盘看板。
    # 双币机会少，需要更高单笔风险倍数才能接近 10% 月均（回测：算术月均 10.82%、复利约 6.2%/月、
    # 最大回撤 -74.0%、Sharpe 1.21；2025 年 +46.9%、2026 年至 12/01 -13.5%；最近 24 个月算术月均
    # +1.44% 但复利为负——波动损耗。详见 outputs/paper/reference.json 与报告）。
    "激进10%双币": dict(risk_mult=18.0, coin_notional_cap=2.5, gross_cap=6.0, margin_cap=0.95,
                  max_positions=6, daily_loss_stop=0.10, weekly_loss_stop=0.25,
                  monthly_dd_stop=0.45, profit_take_pct=0.0),
}

# ---------------------------------------------------------------- 策略基础参数（按真实数据网格对比后定稿）
# 单笔风险（基准档），实际 = risk * profile.risk_mult
BASE_RISK = {"S1": 0.010, "S2": 0.010, "S3": 0.010, "S4": 0.010}

STRATEGY_PARAMS = {
    # S1 趋势跟踪 4h：EMA 方向 + ADX + 40 根唐奇安突破，3ATR 止损、5ATR 移动止盈（吃大趋势）
    "S1": dict(ema_fast=20, ema_slow=60, adx_len=14, adx_min=20.0,
               don_len=40, atr_len=14, stop_atr=3.0, tp_atr=0.0,
               trail_atr=5.0, hold_max=0, allow_short=True, market_filter_ema=200),
    # S2 波段 4h：突破进场 + 2.5ATR 止损 + 24 根（4 天）时间止盈（吃启动段）
    "S2": dict(ema_fast=20, ema_slow=60, don_len=40, atr_len=14,
               stop_atr=2.5, tp_atr=0.0, trail_atr=0.0, hold_max=24, allow_short=True,
               market_filter_ema=100),
    # S3 突破动量 1d：55 日新高/新低 + 量能 + EMA50/200，3ATR 止损、5ATR 移动止盈
    "S3": dict(don_len=55, vol_len=20, vol_mult=1.3, ema_fast=50, ema_slow=200,
               atr_len=14, stop_atr=3.0, tp_atr=0.0, trail_atr=5.0,
               hold_max=0, allow_short=True, market_filter_ema=100),
    # S4 横截面动量轮动 1d：30 日动量排名前 3 做多，3.5ATR 止损、8ATR 移动止盈
    "S4": dict(lookback=30, top_n=3, min_roc=0.0, exit_buffer=1, total=20,
               atr_len=14, stop_atr=3.5, tp_atr=0.0, trail_atr=8.0,
               hold_max=0, allow_short=False, market_filter_ema=0),
}

PARAM_GRID = {
    "S1": dict(don_len=[30, 40, 55], stop_atr=[2.5, 3.0, 3.5], trail_atr=[4.0, 5.0, 6.0]),
    "S2": dict(don_len=[20, 40, 55], stop_atr=[2.0, 2.5, 3.0], hold_max=[12, 24, 36]),
    "S3": dict(don_len=[40, 55, 70], vol_mult=[1.0, 1.3, 1.6], stop_atr=[2.5, 3.0, 4.0]),
    "S4": dict(lookback=[14, 30, 60], top_n=[2, 3, 4], stop_atr=[3.0, 3.5, 4.0]),
}

# ---------------------------------------------------------------- 5000U 组合分配（按策略分账户）
SLEEVE_ALLOC = {
    "S1": 0.30,   # 趋势跟踪 1500U
    "S2": 0.30,   # 波段 1500U
    "S3": 0.20,   # 突破 1000U
    "S4": 0.20,   # 动量轮动 1000U
}
# 同一时间框架的策略共用一个子账户
SLEEVE_TIMEFRAMES = {"S1": "4h", "S2": "4h", "S3": "1d", "S4": "1d"}
SLEEVE_GROUP = {"S1": "4h", "S2": "4h", "S3": "1d", "S4": "1d"}

# ---------------------------------------------------------------- 组合级熔断（跨策略，按总权益）
PORTFOLIO_RULES = dict(
    daily_loss_stop=0.05,
    weekly_loss_stop=0.12,
    monthly_dd_stop=0.25,
    profit_take_pct=0.30,      # 单月盈利 >30% 时提取 30% 落袋（写进执行手册）
    max_new_orders_per_day=8,  # 每天最多 8 笔新开仓
)

# ---------------------------------------------------------------- 回测时段
BACKTEST = dict(
    start_1d="2019-01-01",
    start_4h="2020-01-01",
    start_1h="2022-01-01",
    end="2026-12-01",
    warmup_bars={"1d": 220, "4h": 220, "1h": 260},
)
