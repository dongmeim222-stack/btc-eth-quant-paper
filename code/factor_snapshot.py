"""加密趋势因子快照与综合评分 v2（第一阶段：只观测，不介入交易）。

v2 升级（2026-12-03，基于因子调研）：
  - ETF 净流入：Farside HTML 实抓（近 12 个交易日）
  - 资金费率：OKX 原生 funding-rate-history 30 天 z-score
  - 多空账户比：30 天 z-score 极端判断
  - 未平仓量：7 天变化 + 价格 7 天变化组合
  - 稳定币：7 天 + 30 天变化
  - 基差：OKX 永续 mark vs index（CME 待补）
  - 链上活跃度：blockchain.com 唯一地址数（交易所净流代理）
  - 波动率：实现波动比 + Deribit DVOL 百分位
  - 黄金：Yahoo GC=F
  - 市场广度：本地 20 币日线站上 EMA50 的比例
  - 新闻/监管：Google News RSS 标题关键词情绪（实验性）

用法：
  python code/factor_snapshot.py            # 采集并打印
  python code/factor_snapshot.py --json out.json
"""
from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import os
import re
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
OUT_DIR = os.path.join(_ROOT, "outputs", "factors")
DATA_DIR = os.path.join(_ROOT, "data")

BROWSER_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.google.com/",
}
UA = {"User-Agent": BROWSER_HEADERS["User-Agent"]}

# ------------------------------------------------------------------ 因子权重（初始，合计 100）
FACTORS = {
    "fed_policy":     ("A 宏观货币政策", "美联储政策方向（降息/加息）", 9, "FRED DFF / Yahoo ^IRX", "日"),
    "us10y":          ("A 宏观货币政策", "10Y 美债收益率（20日变化，反向）", 4, "FRED DGS10 / Yahoo ^TNX", "日"),
    "dxy":            ("A 宏观货币政策", "美元指数 DXY（20日变化，反向）", 7, "FRED DTWEXBGS / Yahoo DX-Y", "日"),
    "fed_liquidity":  ("A 宏观货币政策", "美联储流动性（资产负债表+逆回购）", 5, "FRED WALCL/RRPONTSYD", "周"),
    "nasdaq":         ("B 风险偏好", "纳斯达克 20 日动量", 7, "FRED NASDAQCOM / Yahoo ^NDX", "日"),
    "vix":            ("B 风险偏好", "VIX 波动率（反向）", 5, "FRED VIXCLS / Yahoo ^VIX", "日"),
    "gold":           ("B 风险偏好", "黄金 20 日动量（避险/贬值交易）", 1, "Yahoo GC=F", "日"),
    "btc_nasdaq_corr":("B 风险偏好", "BTC-纳指 30 日相关性（regime 信息）", 2, "计算", "日"),
    "etf_flow":       ("C 资金流/机构", "美国现货 ETF 净流入（5日累计）", 8, "Farside", "日"),
    "coinbase_premium":("C 资金流/机构", "Coinbase 溢价（美国机构需求代理）", 3, "Coinbase vs OKX", "实时"),
    "stablecoin":     ("C 资金流/机构", "稳定币总供应 7/30 日变化", 5, "DeFiLlama API", "日"),
    "exchange_netflow":("C 资金流/机构", "链上活跃度（交易所净流代理）", 2, "blockchain.com", "日"),
    "cme":            ("C 资金流/机构", "基差（OKX mark-index，CME 待补）", 2, "OKX mark/index", "实时"),
    "funding":        ("D 衍生品/情绪", "永续资金费率（30日 z-score，极端反向）", 6, "OKX funding-rate-history", "8h"),
    "oi_change":      ("D 衍生品/情绪", "未平仓量 7 日变化（价量配合）", 4, "OKX rubik open-interest-volume", "日"),
    "long_short":     ("D 衍生品/情绪", "多空账户比（30日 z-score，极端反向）", 3, "OKX rubik long-short", "日"),
    "fng":            ("D 衍生品/情绪", "Fear & Greed 恐惧贪婪指数", 2, "alternative.me API", "日"),
    "btc_trend":      ("E 市场结构/技术", "BTC 日线趋势（EMA20/60/200 + ADX）", 6, "OKX 1D K线", "日"),
    "btc_momentum":   ("E 市场结构/技术", "BTC 20 日动量 / RSI", 4, "OKX 1D K线", "日"),
    "volatility":     ("E 市场结构/技术", "波动率（实现波动比 + DVOL 分位）", 3, "OKX/Deribit", "日"),
    "breadth":        ("E 市场结构/技术", "市场广度（站上 EMA50 币种比例）+ BTC 占比", 2, "本地 20 币日线/CoinGecko", "日"),
    "event_window":   ("F 事件/地缘/监管", "宏观事件窗口（FOMC/CPI/NFP ±1 天）", 5, "Fed/BLS 日历", "事件"),
    "geopolitics":    ("F 事件/地缘/监管", "地缘政治风险（新闻关键词，实验性）", 3, "Google News RSS", "事件"),
    "regulation":     ("F 事件/地缘/监管", "监管事件（新闻关键词，实验性）", 2, "Google News RSS", "事件"),
}
GROUPS = {}
for k, (g, *_rest) in FACTORS.items():
    GROUPS.setdefault(g, []).append(k)


# ------------------------------------------------------------------ 工具
def http_get(url: str, timeout=25, raw=False, headers=None):
    req = urllib.request.Request(url, headers=headers or UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        b = r.read().decode("utf-8", "replace")
        return b if raw else json.loads(b)


def fred_series(series_id: str) -> pd.Series:
    txt = http_get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}", raw=True)
    rows = list(csv.reader(io.StringIO(txt)))
    data = []
    for r in rows[1:]:
        if len(r) < 2 or r[1] in (".", "", "NA"):
            continue
        try:
            data.append((pd.Timestamp(r[0]), float(r[1])))
        except Exception:
            continue
    return pd.Series(dict(data)).sort_index()

def yahoo_closes(symbol: str, rng="6mo", interval="1d"):
    d = http_get(f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(symbol)}?range={rng}&interval={interval}")
    r = d["chart"]["result"][0]
    ts = r["timestamp"]
    closes = r["indicators"]["quote"][0]["close"]
    pairs = [(pd.Timestamp(t, unit="s"), float(c)) for t, c in zip(ts, closes) if c]
    return pd.Series(dict(pairs)).sort_index()


def fred_or_yahoo(fred_id, yahoo_symbol, scale=1.0):
    try:
        return fred_series(fred_id), "FRED"
    except Exception:
        return yahoo_closes(yahoo_symbol) * scale, "Yahoo:" + yahoo_symbol


def okx_candles(inst="BTC-USDT", bar="1D", limit=300) -> pd.DataFrame:
    d = http_get(f"https://www.okx.com/api/v5/market/candles?instId={inst}&bar={bar}&limit={limit}")
    rows = [x for x in d["data"] if x[8] == "1"]
    rows.sort(key=lambda x: int(x[0]))
    return pd.DataFrame([dict(ts=int(x[0]), open=float(x[1]), high=float(x[2]), low=float(x[3]),
                              close=float(x[4]), volume=float(x[5])) for x in rows]).set_index("ts").sort_index()


def ema(s, n):
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(s, n=14):
    d = s.diff()
    g = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + g / l.replace(0, np.nan))


def adx(df, n=14):
    up, dn = df.high.diff(), -df.low.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    ndm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    tr = pd.concat([df.high - df.low, (df.high - df.close.shift()).abs(),
                    (df.low - df.close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / n, adjust=False).mean()
    pdi = 100 * pdm.ewm(alpha=1 / n, adjust=False).mean() / atr
    ndi = 100 * ndm.ewm(alpha=1 / n, adjust=False).mean() / atr
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean()


def pct(s, n):
    if len(s) <= n:
        return 0.0
    return float(s.iloc[-1] / s.iloc[-1 - n] - 1)


def clamp(v, lo=-1.0, hi=1.0):
    return max(lo, min(hi, v))


def step(value, thresholds):
    for cut, sc in thresholds:
        if value >= cut:
            return sc
    return -thresholds[-1][1]


def zscore(arr, lookback=None):
    a = np.asarray(arr, dtype=float)
    if lookback:
        a = a[-lookback:]
    if len(a) < 5 or a.std() == 0:
        return 0.0
    return float((a[-1] - a.mean()) / a.std())


# ------------------------------------------------------------------ 数据源：ETF / DVOL / 新闻 / 宽度
def farside_etf_flows() -> list:
    html = http_get("https://farside.co.uk/btc/", raw=True, headers=BROWSER_HEADERS)
    i = html.find("<tbody")
    body = html[i:html.find("</tbody>", i)]
    out = []
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", body, re.S):
        cells = [re.sub(r"<[^>]+>", "", c).replace("&nbsp;", "").strip()
                 for c in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)]
        if not cells or not re.match(r"\d{1,2} \w{3} \d{4}", cells[0]):
            continue
        total = cells[-1].replace(",", "")
        neg = total.startswith("(") and total.endswith(")")
        try:
            v = float(total.strip("()"))
        except ValueError:
            continue
        out.append(dict(date=cells[0], flow_m=(-v if neg else v)))
    return out


def deribit_dvol(currency="BTC"):
    d = http_get("https://www.deribit.com/api/v2/public/get_volatility_index_data"
                 f"?currency={currency}&start_timestamp=0&end_timestamp=9999999999999&resolution=1D")
    rows = d["result"]["data"]
    closes = [r[4] for r in rows if len(r) >= 5 and r[4]]
    if not closes:
        return 0.0, None
    last = float(closes[-1])
    pctl = float(np.mean(np.asarray(closes) < last))
    return last, pctl


def news_sentiment(query):
    url = ("https://news.google.com/rss/search?q=" + urllib.parse.quote(query) +
           "&hl=en-US&gl=US&ceid=US:en")
    xml = http_get(url, raw=True, timeout=20)
    titles = " ".join(re.findall(r"<title>(.*?)</title>", xml)[1:60]).lower()
    neg_kw = ["war", "invasion", "sanction", "tariff", "ban ", "crackdown", "hack", "exploit",
              "lawsuit", "sues", "sec charges", "fraud", "bankrupt", "recession", "crash",
              "plunge", "selloff", "outflow", "default", "shutdown"]
    pos_kw = ["approval", "approve", "etf inflow", "adoption", "rate cut", "rate cuts", "stimulus",
              "treasury", "buyback", "partnership", "upgrade", "rally", "surge", "inflow", "bullish"]
    neg = sum(titles.count(w) for w in neg_kw)
    pos = sum(titles.count(w) for w in pos_kw)
    score = clamp((pos - neg) / max(pos + neg, 1) * 1.5, -0.5, 0.5)
    return dict(neg_hits=neg, pos_hits=pos, titles=len(titles.split(" - ")) if titles else 0), score


def market_breadth():
    files = sorted(glob.glob(os.path.join(DATA_DIR, "klines_1d", "*.csv")))
    above = total = 0
    for f in files:
        try:
            df = pd.read_csv(f, usecols=["close"])
            if len(df) < 60:
                continue
            c = df["close"].astype(float)
            e50 = c.ewm(span=50, adjust=False).mean()
            total += 1
            above += int(c.iloc[-1] > e50.iloc[-1])
        except Exception:
            continue
    return above, total


# ------------------------------------------------------------------ 主计算
def factor_scores() -> dict:
    out, details = {}, {}
    ctx = {}

    # A1 美联储政策
    try:
        dff, src = fred_or_yahoo("DFF", "^IRX", 1.0)
        chg = float(dff.iloc[-1] - dff.iloc[-91]) if len(dff) > 91 else 0.0
        out["fed_policy"] = step(-chg, [(0.25, 1.0), (0.05, 0.5), (-0.05, 0.0), (-0.25, -0.5), (-9, -1.0)])
        details["fed_policy"] = dict(value=float(dff.iloc[-1]), change_90d=round(chg, 3), source=src)
    except Exception as e:  # noqa: BLE001
        out["fed_policy"] = 0.0
        details["fed_policy"] = dict(error=str(e))

    # A2 10Y
    try:
        y, src = fred_or_yahoo("DGS10", "^TNX", 1.0)
        chg_bp = float(y.iloc[-1] - y.iloc[-21]) * 100 if len(y) > 21 else 0.0
        out["us10y"] = step(-chg_bp, [(20, 1.0), (5, 0.5), (-5, 0.0), (-20, -0.5), (-999, -1.0)])
        details["us10y"] = dict(value=round(float(y.iloc[-1]), 3), change_20d_bp=round(chg_bp, 1), source=src)
        ctx["us10y_chg"] = chg_bp
    except Exception as e:  # noqa: BLE001
        out["us10y"] = 0.0
        details["us10y"] = dict(error=str(e))

    # A3 DXY
    try:
        dxy, src = fred_or_yahoo("DTWEXBGS", "DX-Y.NYB", 1.0)
        chg = pct(dxy, 20)
        out["dxy"] = step(-chg, [(0.012, 1.0), (0.004, 0.5), (-0.004, 0.0), (-0.012, -0.5), (-9, -1.0)])
        details["dxy"] = dict(value=round(float(dxy.iloc[-1]), 2), change_20d_pct=round(chg * 100, 2), source=src)
        ctx["dxy_chg"] = chg
    except Exception as e:  # noqa: BLE001
        out["dxy"] = 0.0
        details["dxy"] = dict(error=str(e))

    # A4 流动性
    try:
        w = fred_series("WALCL")
        rrp = fred_series("RRPONTSYD")
        w_chg = float(w.iloc[-1] / w.iloc[-5] - 1) if len(w) > 5 else 0.0
        rrp_bn = float(rrp.iloc[-1]) / 1e3
        rrp_prev = float(rrp.iloc[-5]) / 1e3
        r_chg = (rrp_bn / rrp_prev - 1) if (rrp_bn > 10 and rrp_prev > 10) else 0.0
        liq = w_chg - r_chg * 0.5
        out["fed_liquidity"] = step(liq, [(0.005, 1.0), (0.001, 0.5), (-0.001, 0.0), (-0.005, -0.5), (-9, -1.0)])
        details["fed_liquidity"] = dict(walcl_tn=round(float(w.iloc[-1]) / 1e6, 1), walcl_4w_pct=round(w_chg * 100, 2),
                                        rrp_bn=round(rrp_bn, 1))
    except Exception as e:  # noqa: BLE001
        out["fed_liquidity"] = 0.0
        details["fed_liquidity"] = dict(error=str(e), note="FRED 不可达：流动性因子暂记 0（Yahoo 无资产负债表/逆回购数据）")

    # B1 纳指
    try:
        ndx, src = fred_or_yahoo("NASDAQCOM", "^NDX", 1.0)
        chg = pct(ndx, 20)
        out["nasdaq"] = step(chg, [(0.02, 1.0), (0.005, 0.5), (-0.005, 0.0), (-0.02, -0.5), (-9, -1.0)])
        details["nasdaq"] = dict(value=round(float(ndx.iloc[-1]), 1), change_20d_pct=round(chg * 100, 2), source=src)
    except Exception as e:  # noqa: BLE001
        out["nasdaq"] = 0.0
        details["nasdaq"] = dict(error=str(e))

    # B2 VIX
    try:
        vix, src = fred_or_yahoo("VIXCLS", "^VIX", 1.0)
        level = float(vix.iloc[-1])
        chg = float(vix.iloc[-1] - vix.iloc[-21]) if len(vix) > 21 else 0.0
        if level >= 30:
            out["vix"] = -1.0 if chg > 0 else -0.5
        elif level >= 22:
            out["vix"] = -0.5
        elif level < 15:
            out["vix"] = 0.5
        else:
            out["vix"] = 0.0
        details["vix"] = dict(value=round(level, 2), change_20d=round(chg, 2), source=src)
    except Exception as e:  # noqa: BLE001
        out["vix"] = 0.0
        details["vix"] = dict(error=str(e))

    # B3 黄金（Yahoo）
    try:
        d = http_get("https://query1.finance.yahoo.com/v8/finance/chart/GC=F?range=2mo&interval=1d")
        closes = [c for c in d["chart"]["result"][0]["indicators"]["quote"][0]["close"] if c]
        g = pd.Series(closes)
        chg = float(g.iloc[-1] / g.iloc[-21] - 1) if len(g) > 21 else 0.0
        dxy_chg = ctx.get("dxy_chg", 0.0)
        y_chg = ctx.get("us10y_chg", 0.0)
        sc = 0.0
        if chg > 0.03 and y_chg < -5:
            sc = 0.5      # 贬值/流动性交易，利多
        elif chg > 0.03 and dxy_chg > 0.004:
            sc = -0.5     # 纯避险，短期利空风险资产
        out["gold"] = sc
        details["gold"] = dict(value=round(float(g.iloc[-1]), 1), change_20d_pct=round(chg * 100, 2),
                               note="贬值交易 vs 纯避险，方向不同")
    except Exception as e:  # noqa: BLE001
        out["gold"] = 0.0
        details["gold"] = dict(error=str(e))

    # B4 相关性
    try:
        btc = okx_candles("BTC-USDT", "1D", 120)
        ndx, _ = fred_or_yahoo("NASDAQCOM", "^NDX", 1.0)
        b = btc["close"].copy()
        b.index = pd.to_datetime(b.index, unit="ms", utc=True).normalize().tz_localize(None)
        joined = pd.concat([b.pct_change().rename("btc"), ndx.pct_change().rename("ndx")],
                           axis=1, sort=False).dropna().tail(30)
        corr = joined["btc"].corr(joined["ndx"])
        corr = float(corr) if pd.notna(corr) else 0.0
        out["btc_nasdaq_corr"] = 0.0
        details["btc_nasdaq_corr"] = dict(corr_30d=round(corr, 3),
                                          note=">0.7 表示宏观主导，可上调宏观权重（动态权重阶段）")
    except Exception as e:  # noqa: BLE001
        out["btc_nasdaq_corr"] = 0.0
        details["btc_nasdaq_corr"] = dict(error=str(e))

    # C1 ETF 净流入（5 日累计）
    try:
        flows = farside_etf_flows()
        recent = flows[-5:]
        cum5 = sum(x["flow_m"] for x in recent)
        cum3 = sum(x["flow_m"] for x in flows[-3:])
        last = flows[-1]
        out["etf_flow"] = step(cum5, [(1000, 1.0), (300, 0.5), (-300, 0.0), (-1000, -0.5), (-99999, -1.0)])
        details["etf_flow"] = dict(last_date=last["date"], last_flow_m=round(last["flow_m"], 1),
                                   cum_3d_m=round(cum3, 1), cum_5d_m=round(cum5, 1),
                                   note="Farside 美国现货 BTC ETF 日度净流（百万美元）")
    except Exception as e:  # noqa: BLE001
        out["etf_flow"] = 0.0
        details["etf_flow"] = dict(error=str(e))

    # C2 Coinbase 溢价
    try:
        cb = http_get("https://api.exchange.coinbase.com/products/BTC-USD/ticker")
        ok = http_get("https://www.okx.com/api/v5/market/ticker?instId=BTC-USDT")["data"][0]
        premium = float(cb["price"]) / float(ok["last"]) - 1
        out["coinbase_premium"] = step(premium, [(0.0015, 1.0), (0.0005, 0.5), (-0.0005, 0.0), (-0.0015, -0.5), (-9, -1.0)])
        details["coinbase_premium"] = dict(premium_pct=round(premium * 100, 3),
                                           coinbase=float(cb["price"]), okx=float(ok["last"]))
    except Exception as e:  # noqa: BLE001
        out["coinbase_premium"] = 0.0
        details["coinbase_premium"] = dict(error=str(e))

    # C3 稳定币（7d + 30d）
    try:
        d = http_get("https://stablecoins.llama.fi/stablecoins?includePrices=true")
        cur = sum(float(a.get("circulating", {}).get("peggedUSD") or 0) for a in d["peggedAssets"])
        prev7 = sum(float(a.get("circulatingPrevWeek", {}).get("peggedUSD") or 0) for a in d["peggedAssets"])
        chg7 = cur / prev7 - 1 if prev7 else 0.0
        sc7 = step(chg7, [(0.005, 1.0), (0.001, 0.5), (-0.001, 0.0), (-0.005, -0.5), (-9, -1.0)])
        # 30d：用 DeFiLlama 历史总量
        try:
            hist = http_get("https://stablecoins.llama.fi/stablecoincharts/all?stablecoin=1")
            tot = {}
            for row in hist:
                ts = row.get("date")
                s = sum((v.get("totalCirculating", {}) or {}).get("peggedUSD", 0) or 0 for v in row.get("chainCirculating", {}).values()) if isinstance(row.get("chainCirculating"), dict) else 0
                if ts and s:
                    tot[ts] = s
            if len(tot) > 30:
                vals = [tot[k] for k in sorted(tot)]
                chg30 = vals[-1] / vals[-31] - 1
                sc30 = step(chg30, [(0.01, 1.0), (0.003, 0.5), (-0.003, 0.0), (-0.01, -0.5), (-9, -1.0)])
            else:
                chg30, sc30 = 0.0, 0.0
        except Exception:
            chg30, sc30 = 0.0, 0.0
        out["stablecoin"] = (sc7 + sc30) / 2
        details["stablecoin"] = dict(total_bn=round(cur / 1e9, 1), change_7d_pct=round(chg7 * 100, 3),
                                     change_30d_pct=round(chg30 * 100, 2))
    except Exception as e:  # noqa: BLE001
        out["stablecoin"] = 0.0
        details["stablecoin"] = dict(error=str(e))

    # C4 链上活跃度（交易所净流代理）
    try:
        d = http_get("https://api.blockchain.info/charts/n-unique-addresses?timespan=30days&format=json")
        vals = [x["y"] for x in d["values"]]
        chg = float(vals[-1] / vals[-8] - 1) if len(vals) > 8 else 0.0
        out["exchange_netflow"] = step(chg, [(0.05, 0.5), (0.02, 0.0), (-0.02, 0.0), (-0.05, -0.5), (-9, -0.5)])
        details["exchange_netflow"] = dict(active_addresses=vals[-1], change_7d_pct=round(chg * 100, 2),
                                           note="blockchain.com 唯一地址数代理；真实交易所净流需 Glassnode/CryptoQuant")
    except Exception as e:  # noqa: BLE001
        out["exchange_netflow"] = 0.0
        details["exchange_netflow"] = dict(error=str(e))

    # C5 基差（OKX mark vs index）
    try:
        mark = float(http_get("https://www.okx.com/api/v5/public/mark-price?instType=SWAP&instId=BTC-USDT-SWAP")["data"][0]["markPx"])
        idx = float(http_get("https://www.okx.com/api/v5/market/index-tickers?instId=BTC-USDT")["data"][0]["idxPx"])
        basis = mark / idx - 1
        out["cme"] = step(basis, [(0.0005, 0.5), (0.0001, 0.0), (-0.0003, 0.0), (-0.001, -0.5), (-9, -0.5)])
        details["cme"] = dict(basis_pct=round(basis * 100, 4), mark=mark, index=idx,
                              note="OKX 永续基差代理，CME 持仓待补")
    except Exception as e:  # noqa: BLE001
        out["cme"] = 0.0
        details["cme"] = dict(error=str(e))

    # D1 资金费率 z-score
    try:
        d = http_get("https://www.okx.com/api/v5/public/funding-rate-history?instId=BTC-USDT-SWAP&limit=100")
        rates = [float(x["realizedRate"]) for x in sorted(d["data"], key=lambda x: int(x["fundingTime"]))]
        z = zscore(rates)
        sc = step(z, [(2.5, -1.0), (1.5, -0.5), (-1.5, 0.0), (-2.5, 0.5), (-99, 1.0)])
        out["funding"] = sc
        details["funding"] = dict(last_pct_8h=round(rates[-1] * 100, 5), annualized_pct=round(rates[-1] * 3 * 365 * 100, 2),
                                  z_30d=round(z, 2), samples=len(rates))
    except Exception as e:  # noqa: BLE001
        out["funding"] = 0.0
        details["funding"] = dict(error=str(e))

    # D2 OI 7 日变化 + 价格 7 日变化
    try:
        d = http_get("https://www.okx.com/api/v5/rubik/stat/contracts/open-interest-volume?ccy=BTC&period=1D")
        rows = sorted(d["data"], key=lambda x: int(x[0]))
        oi_now, oi_7 = float(rows[-1][1]), float(rows[-8][1])
        oi_chg = oi_now / oi_7 - 1
        px = okx_candles("BTC-USDT", "1D", 10)["close"]
        px_chg = float(px.iloc[-1] / px.iloc[-8] - 1)
        if px_chg > 0 and oi_chg > 0:
            sc = 1.0
        elif px_chg > 0 and oi_chg < 0:
            sc = -0.5
        elif px_chg < 0 and oi_chg > 0:
            sc = -1.0
        else:
            sc = 0.5
        out["oi_change"] = sc
        details["oi_change"] = dict(oi_usd_bn=round(oi_now / 1e9, 2), oi_7d_pct=round(oi_chg * 100, 2),
                                    price_7d_pct=round(px_chg * 100, 2))
    except Exception as e:  # noqa: BLE001
        out["oi_change"] = 0.0
        details["oi_change"] = dict(error=str(e))

    # D3 多空比 z-score
    try:
        d = http_get("https://www.okx.com/api/v5/rubik/stat/contracts/long-short-account-ratio?ccy=BTC&period=1D")
        rows = sorted(d["data"], key=lambda x: int(x[0]))
        ratio = float(rows[-1][1])
        z = zscore([float(x[1]) for x in rows], lookback=30)
        sc = step(z, [(2.5, -1.0), (1.5, -0.5), (-2.5, 0.5), (-99, 1.0)]) if z >= 1.5 else (
            step(z, [(2.5, -1.0), (-1.5, 0.0), (-2.5, 0.5), (-99, 1.0)]))
        out["long_short"] = sc
        details["long_short"] = dict(ratio=round(ratio, 2), z_30d=round(z, 2))
    except Exception as e:  # noqa: BLE001
        out["long_short"] = 0.0
        details["long_short"] = dict(error=str(e))

    # D4 FNG
    try:
        d = http_get("https://api.alternative.me/fng/?limit=7")
        val = int(d["data"][0]["value"])
        out["fng"] = step(-val, [(-15, 1.0), (-30, 0.5), (-70, 0.0), (-85, -0.5), (-999, -1.0)])
        details["fng"] = dict(value=val, classification=d["data"][0]["value_classification"])
    except Exception as e:  # noqa: BLE001
        out["fng"] = 0.0
        details["fng"] = dict(error=str(e))

    # E1/E2/E3/E4
    try:
        btc = okx_candles("BTC-USDT", "1D", 300)
        c = btc["close"]
        e20, e60, e200 = ema(c, 20), ema(c, 60), ema(c, 200)
        ad = adx(btc)
        last = dict(close=float(c.iloc[-1]), e20=float(e20.iloc[-1]), e60=float(e60.iloc[-1]),
                    e200=float(e200.iloc[-1]), adx=float(ad.iloc[-1]))
        if last["close"] > last["e20"] > last["e60"] > last["e200"] and last["adx"] > 25:
            sc = 1.0
        elif last["close"] > last["e20"] > last["e60"]:
            sc = 0.5
        elif last["close"] < last["e20"] < last["e60"] < last["e200"] and last["adx"] > 25:
            sc = -1.0
        elif last["close"] < last["e20"] < last["e60"]:
            sc = -0.5
        else:
            sc = 0.0
        out["btc_trend"] = sc
        details["btc_trend"] = {k: round(v, 2) for k, v in last.items()}

        roc20 = pct(c, 20)
        r = rsi(c)
        out["btc_momentum"] = step(roc20, [(0.10, 1.0), (0.03, 0.5), (-0.03, 0.0), (-0.10, -0.5), (-9, -1.0)])
        details["btc_momentum"] = dict(roc_20d_pct=round(roc20 * 100, 2), rsi14=round(float(r.iloc[-1]), 1))

        ret = c.pct_change()
        vol20 = float(ret.tail(20).std() * np.sqrt(365))
        vol90 = float(ret.tail(90).std() * np.sqrt(365))
        ratio = vol20 / vol90 if vol90 else 1.0
        sc_real = -1.0 if ratio >= 1.6 else (-0.5 if ratio >= 1.25 else (0.5 if ratio <= 0.75 else 0.0))
        sc_dvol = 0.0
        dvol, dvol_pctl = 0.0, None
        try:
            dvol, dvol_pctl = deribit_dvol("BTC")
            sc_dvol = -0.5 if dvol_pctl >= 0.9 else (0.5 if dvol_pctl <= 0.2 else 0.0)
        except Exception:
            pass
        out["volatility"] = (sc_real + sc_dvol) / 2
        details["volatility"] = dict(vol_20d_ann_pct=round(vol20 * 100, 1), vol_90d_ann_pct=round(vol90 * 100, 1),
                                     ratio=round(ratio, 2), dvol=round(dvol, 1) if dvol else None,
                                     dvol_pctl=round(dvol_pctl, 2) if dvol_pctl is not None else None)
    except Exception as e:  # noqa: BLE001
        for k in ("btc_trend", "btc_momentum", "volatility"):
            out[k] = 0.0
            details[k] = dict(error=str(e))

    # E4 市场广度 + BTC 占比
    try:
        above, total = market_breadth()
        breadth = above / total if total else 0.0
        sc = 1.0 if breadth >= 0.7 else (0.5 if breadth >= 0.4 else (-0.5 if breadth >= 0.2 else -1.0))
        dom = None
        try:
            g = http_get("https://api.coingecko.com/api/v3/global")["data"]
            dom = float(g["market_cap_percentage"]["btc"])
        except Exception:
            pass
        out["breadth"] = sc
        details["breadth"] = dict(above_ema50=f"{above}/{total}", breadth_pct=round(breadth * 100, 1),
                                  btc_dominance=round(dom, 2) if dom else None,
                                  note="本地 20 币日线（截至最近收盘）")
    except Exception as e:  # noqa: BLE001
        out["breadth"] = 0.0
        details["breadth"] = dict(error=str(e))

    # F1 事件窗口
    try:
        html = http_get("https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm", raw=True, timeout=25)
        text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))
        today = datetime.now(timezone.utc).date()
        months = {m: i for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July",
                                              "August", "September", "October", "November", "December"], 1)}
        hits = []
        for m in re.finditer(r"(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2})(?:\s*[-–]\s*\d{1,2})?,?\s*(20\d\d)", text):
            try:
                dt = datetime(int(m.group(3)), months[m.group(1)], int(m.group(2))).date()
            except ValueError:
                continue
            if today - timedelta(days=1) <= dt <= today + timedelta(days=7):
                hits.append(str(dt))
        def first_friday(y, m):
            d = datetime(y, m, 1)
            while d.weekday() != 4:
                d += timedelta(days=1)
            return d.date()
        nfp = first_friday(today.year, today.month)
        nfp_next = first_friday(today.year + 1, 1) if today.month == 12 else first_friday(today.year, today.month + 1)
        names = []
        if hits:
            names.append("FOMC(" + ",".join(hits) + ")")
        if today <= nfp <= today + timedelta(days=7):
            names.append(f"NFP({nfp})")
        elif today <= nfp_next <= today + timedelta(days=7):
            names.append(f"NFP({nfp_next})")
        out["event_window"] = -1.0 if names else 0.0
        details["event_window"] = dict(events=names or "无（未来7天）", note="事件窗口风险系数×0.7，避免事件前新开仓")
    except Exception as e:  # noqa: BLE001
        out["event_window"] = 0.0
        details["event_window"] = dict(error=str(e))

    # F2/F3 新闻（实验性）
    for key, query in (("geopolitics", "bitcoin war sanctions tariff"),
                       ("regulation", "bitcoin SEC regulation lawsuit")):
        try:
            det, sc = news_sentiment(query)
            out[key] = sc
            details[key] = dict(**det, note="Google News RSS 标题关键词，实验性，需人工复核重大事件")
        except Exception as e:  # noqa: BLE001
            out[key] = 0.0
            details[key] = dict(error=str(e))

    return dict(scores=out, details=details)


def regime(composite: float, event_score: float) -> dict:
    if composite >= 0.35:
        state, mult = "强风险偏好", 1.2
    elif composite >= 0.15:
        state, mult = "偏多", 1.0
    elif composite > -0.15:
        state, mult = "中性", 0.85
    elif composite > -0.35:
        state, mult = "偏空", 0.7
    else:
        state, mult = "强风险规避", 0.5
    if event_score < 0:
        mult *= 0.7
    return dict(state=state, risk_multiplier=round(mult, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    t0 = datetime.now(timezone.utc)
    res = factor_scores()
    scores, details = res["scores"], res["details"]
    total_w = sum(v[2] for v in FACTORS.values())
    composite = sum(FACTORS[k][2] * scores.get(k, 0.0) for k in FACTORS) / total_w
    reg = regime(composite, scores.get("event_window", 0.0))
    out = dict(generated_at=t0.isoformat(), composite=round(composite, 4), regime=reg,
               weights_total=total_w, factors=[], groups={})
    for k, (g, name, w, src, freq) in FACTORS.items():
        out["factors"].append(dict(key=k, group=g, name=name, weight=w, source=src, frequency=freq,
                                   score=round(scores.get(k, 0.0), 2), detail=details.get(k, {})))
    for g, keys in GROUPS.items():
        gw = sum(FACTORS[k][2] for k in keys)
        gs = sum(FACTORS[k][2] * scores.get(k, 0.0) for k in keys) / gw if gw else 0.0
        out["groups"][g] = dict(weight=gw, score=round(gs, 3))
    os.makedirs(OUT_DIR, exist_ok=True)
    path = args.json or os.path.join(OUT_DIR, f"snapshot_{t0.strftime('%Y%m%d_%H%M')}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"因子快照 {out['generated_at'][:19]} UTC")
    print(f"综合分: {composite:+.3f} → 市场状态: {reg['state']}（建议风险系数 {reg['risk_multiplier']}）")
    print("-" * 120)
    for g, keys in GROUPS.items():
        print(f"[{g}] 组权重 {out['groups'][g]['weight']} 组得分 {out['groups'][g]['score']:+.2f}")
        for k in keys:
            f = next(x for x in out["factors"] if x["key"] == k)
            print(f"   {f['name'][:34]:<36s} 权重{f['weight']:>3} 分数{f['score']:+.1f}  {json.dumps(f['detail'], ensure_ascii=False)[:95]}")
    print(f"\n已保存: {path}")


if __name__ == "__main__":
    main()
