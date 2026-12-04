"""云端每日任务：跑一轮模拟盘 + 重建看板 + 推送到微信（Server酱 / PushPlus / 企业微信机器人 / 通用 Webhook）。

设计为在 GitHub Actions 或任意云主机（cron）上运行，每天一次。
数据源：优先 OKX 公共 API，失败自动切 Gate.io（用 crypto 数据海外可达性更好）；可用环境变量 DATA_SOURCE=okx|gate|auto 强制。

环境变量（全部可选，不配则不推送）：
  WECHAT_PUSH_CHANNEL = serverchan | pushplus | wecom | webhook   （默认自动探测：有哪个 key 用哪个）
  SERVERCHAN_KEY      = Server酱 SendKey（个人微信推送，最简单，推荐）
  PUSHPLUS_TOKEN      = PushPlus token（微信公众号推送）
  WECOM_WEBHOOK       = 企业微信群机器人 webhook（企业微信/微信插件可收）
  WEBHOOK_URL         = 任意接收 JSON 的 webhook（自建/其他）
  PAGES_URL           = 云端看板地址（如 https://<user>.github.io/<repo>/），会附在推送里
  DATA_SOURCE         = auto（默认）| okx | gate

用法：
  python code/cloud_run_daily.py                 # 跑周期 + 看板 + 推送
  python code/cloud_run_daily.py --no-push       # 只跑不推
  python code/cloud_run_daily.py --dry-run       # 不跑交易、只打印将要推送的内容
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, os.path.join(ROOT, "config"))

CST = timezone(timedelta(hours=8))
SUMMARY_PATH = os.path.join(ROOT, "outputs", "paper", "daily_summary.json")
EXIT_PLAN = {
    "S1": "止损3ATR / 移动止损5ATR",
    "S2": "止损2.5ATR / 时间止盈24根(4天) / 跌破EMA20离场",
    "S3": "止损3ATR / 移动止损5ATR",
    "S4": "止损3.5ATR / 移动止损8ATR / 动量轮出",
}
TP_TXT = {"S1": "移动止损", "S2": "时间止盈(4天)", "S3": "移动止损", "S4": "移动止损(8ATR)"}
LAST_PUSH = os.path.join(ROOT, "outputs", "paper", "last_push.json")
REMINDERS_PATH = os.path.join(ROOT, "config", "reminders.json")
REMINDERS_STATE = os.environ.get("REMINDER_STATE_PATH") or os.path.join(ROOT, "outputs", "paper", "reminders_state.json")


# ---------------------------------------------------------------- 推送
def _post_json(url: str, payload: dict) -> str:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read().decode()


def _post_form(url: str, data: dict) -> str:
    body = urllib.parse.urlencode(data).encode()
    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type": "application/x-www-form-urlencoded"}, method="POST")
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read().decode()


def detect_channel() -> str:
    ch = os.environ.get("WECHAT_PUSH_CHANNEL", "").strip().lower()
    if ch:
        return ch
    if os.environ.get("SERVERCHAN_KEY"):
        return "serverchan"
    if os.environ.get("PUSHPLUS_TOKEN"):
        return "pushplus"
    if os.environ.get("WECOM_WEBHOOK"):
        return "wecom"
    if os.environ.get("WEBHOOK_URL"):
        return "webhook"
    return ""


def push(title: str, markdown: str, dry_run: bool = False) -> str:
    ch = detect_channel()
    if not ch:
        print("[push] 未配置推送渠道（SERVERCHAN_KEY / PUSHPLUS_TOKEN / WECOM_WEBHOOK / WEBHOOK_URL），跳过推送")
        return "skipped"
    if dry_run:
        print(f"[push][dry-run] channel={ch}\n--- {title} ---\n{markdown}")
        return "dry-run"
    try:
        if ch == "serverchan":
            key = os.environ["SERVERCHAN_KEY"]
            r = _post_form(f"https://sctapi.ftqq.com/{key}.send", {"title": title, "desp": markdown})
        elif ch == "pushplus":
            r = _post_json("https://www.pushplus.plus/send", {
                "token": os.environ["PUSHPLUS_TOKEN"], "title": title,
                "content": markdown, "template": "markdown"})
        elif ch == "wecom":
            r = _post_json(os.environ["WECOM_WEBHOOK"], {
                "msgtype": "markdown", "markdown": {"content": f"**{title}**\n{markdown}"}})
        else:
            r = _post_json(os.environ["WEBHOOK_URL"], {"title": title, "content": markdown})
        print(f"[push] {ch} 已发送: {r[:120]}")
        return "ok"
    except Exception as e:  # noqa: BLE001
        print(f"[push] 发送失败({ch}): {e}")
        return f"fail: {e}"


# ---------------------------------------------------------------- 汇总


# ---------------------------------------------------------------- 因子快照（只观测，存仓库供 5 周观察期积累）
def try_factor_snapshot() -> bool:
    """云端每日跑一次因子快照；部分数据源失败不影响主任务（因子内部逐项容错）。"""
    script = os.path.join(ROOT, "code", "factor_snapshot.py")
    if not os.path.exists(script):
        print("[factor] 未找到 factor_snapshot.py，跳过")
        return False
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    try:
        r = subprocess.run([sys.executable, script], capture_output=True, timeout=300, env=env)
        out = (r.stdout or b"").decode("utf-8", "replace")
        err = (r.stderr or b"").decode("utf-8", "replace")
        tail = out.strip().splitlines()[-4:]
        for line in tail:
            print("[factor] " + line)
        if r.returncode != 0:
            print("[factor] 快照退出码:", r.returncode, err[-300:])
            return False
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[factor] 快照失败: {e}")
        return False


# ---------------------------------------------------------------- 日历提醒（可在电脑关机时经云端微信推送）
def _load_reminder_cfg():
    if not os.path.exists(REMINDERS_PATH):
        return []
    try:
        with open(REMINDERS_PATH, "r", encoding="utf-8") as f:
            return (json.load(f) or {}).get("reminders", []) or []
    except Exception as e:  # noqa: BLE001
        print(f"[reminder] 读取配置失败: {e}")
        return []


def _load_reminder_state():
    if os.path.exists(REMINDERS_STATE):
        try:
            with open(REMINDERS_STATE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"delivered": {}}


def _read_last_push_date():
    try:
        if os.path.exists(LAST_PUSH):
            with open(LAST_PUSH, "r", encoding="utf-8") as f:
                return json.load(f).get("date")
    except Exception:
        pass
    return None


def process_reminders(push_enabled: bool = True, dry_run: bool = False) -> int:
    """检查今天（UTC+8）是否落在提醒窗口内，未达次数则推送并记录。返回本次推送条数。"""
    cfg = _load_reminder_cfg()
    if not cfg:
        return 0
    today_str = os.environ.get("REMINDER_TODAY", "").strip() or datetime.now(CST).date().isoformat()
    state = _load_reminder_state()
    delivered_map = state.setdefault("delivered", {})
    sent = 0
    changed = False
    for r in cfg:
        rid = r.get("id") or r.get("title") or "reminder"
        start = r.get("start", "")
        end = r.get("end", start)
        times = int(r.get("times", 1))
        if not start or not (start <= today_str <= end):
            continue
        delivered = delivered_map.setdefault(rid, [])
        if len(delivered) >= times:
            continue
        title = "【提醒】" + str(r.get("title", rid))
        body = f"**{r.get('title', rid)}**\n\n{r.get('message', '')}\n\n_自动提醒（第 {len(delivered)+1}/{times} 次，云端发送）_"
        if push_enabled and not dry_run:
            try:
                push(title, body)
                print(f"[reminder] 已推送：{rid}（第 {len(delivered)+1}/{times} 次）")
            except Exception as e:  # noqa: BLE001
                print(f"[reminder] 推送失败：{rid}: {e}")
                continue
        else:
            print(f"[reminder] （不推送）{rid}：{r.get('title')}")
        delivered.append(today_str)
        delivered_map[rid] = delivered
        sent += 1
        changed = True
    if changed:
        os.makedirs(os.path.dirname(REMINDERS_STATE), exist_ok=True)
        with open(REMINDERS_STATE, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=1)
    return sent

def build_summary(state: dict, eq_tail: list, trades_count: int, signals_tail: list) -> dict:
    equity = float(eq_tail[-1]["equity"]) if eq_tail else 5000.0
    prev = float(eq_tail[-2]["equity"]) if len(eq_tail) >= 2 else equity
    peak = float(state.get("peak_equity") or equity)
    dd = equity / peak - 1.0 if peak else 0.0
    chg = equity / prev - 1.0 if prev else 0.0
    positions = state.get("positions", {})
    watch = state.get("watch", [])
    anomalies = []
    if abs(chg) > 0.30:
        anomalies.append(f"单周期权益变动 {chg:+.1%}")
    if dd < -0.40:
        anomalies.append(f"权益回撤 {dd:.1%}（>40%）")
    if chg < -0.10:
        anomalies.append(f"单周期亏损 {chg:.1%}（>10%）")
    last_cycle = state.get("last_cycle_utc")
    return dict(generated_at=datetime.now(CST).isoformat(timespec="seconds"),
                last_cycle_utc=last_cycle, cycle_count=state.get("cycle_count", 0),
                equity=round(equity, 2), equity_prev=round(prev, 2), chg_pct=round(chg * 100, 3),
                peak=round(peak, 2), drawdown_pct=round(dd * 100, 2),
                cash=state.get("cash", {}), positions=positions,
                n_positions=len(positions), trades_total=trades_count,
                watch=watch, latest_signals=signals_tail, anomalies=anomalies)


def render_markdown(s: dict) -> tuple:
    d = s["generated_at"][:16].replace("T", " ")
    title = f"量化模拟盘日报 {d}｜权益 {s['equity']:,.0f}U（{s['chg_pct']:+.2f}%）"
    if s["anomalies"]:
        title = "⚠️ " + title
    pos_lines = []
    if s["positions"]:
        for k, v in s["positions"].items():
            qty = float(v.get("qty", 0) or 0)
            entry = float(v.get("entry_price", 0) or 0)
            lev = float(v.get("leverage", 0) or 1)
            notional = qty * entry
            margin = notional / lev if lev else 0.0
            risk = float(v.get("risk_amount", 0) or 0)
            stop = float(v.get("stop", 0) or 0)
            tp = float(v.get("tp", 0) or 0)
            d_txt = "多" if float(v.get("direction", 0) or 0) > 0 else "空"
            strat = str(v.get("strategy", ""))
            hold_max = int(v.get("hold_max", 0) or 0)
            bars_held = int(v.get("bars_held", 0) or 0)
            if tp:
                tp_txt = f"固定止盈 {tp:,.4f}"
            elif strat == "S2" and hold_max:
                tp_txt = f"时间止盈(剩{max(hold_max - bars_held, 0)}根/4天)"
            else:
                tp_txt = TP_TXT.get(strat, "移动止损")
            pos_lines.append(
                f"  · {k.replace('|', ' ')} {d_txt} {qty:.4f} @ {entry:,.2f}｜名义 {notional:,.0f}U"
                f"｜保证金 {margin:,.0f}U｜风险 {risk:,.0f}U｜止损 {stop:,.4f}｜{tp_txt}"
                f"｜离场：{EXIT_PLAN.get(strat, '—')}")
    lines = [f"**{d}（UTC+8）｜{s['cycle_count']} 个周期**",
             f"- 权益：**{s['equity']:,.2f} U**（较上次 {s['chg_pct']:+.2f}%）｜峰值回撤 {s['drawdown_pct']:.2f}%",
             f"- 持仓：{s['n_positions']} 个" + ("" if s["positions"] else "（空仓）")]
    if s["positions"]:
        lines.extend(pos_lines)
        tot_n = sum(float(v.get("qty", 0) or 0) * float(v.get("entry_price", 0) or 0) for v in s["positions"].values())
        tot_m = sum(float(v.get("qty", 0) or 0) * float(v.get("entry_price", 0) or 0) / float(v.get("leverage", 0) or 1) for v in s["positions"].values())
        tot_r = sum(float(v.get("risk_amount", 0) or 0) for v in s["positions"].values())
        lines.append(f"  · 合计名义敞口 {tot_n:,.0f}U｜保证金 {tot_m:,.0f}U｜风险 {tot_r:,.0f}U")
    lines.append(f"- 子账户现金：4h {s['cash'].get('4h', 0):,.0f} / 1d {s['cash'].get('1d', 0):,.0f}")
    if s.get("latest_signals"):
        lines.append("- 最近信号：")
        for r in s["latest_signals"][-5:]:
            lines.append(f"  · {r.get('timeframe','')} {r.get('strategy','')} {r.get('symbol','')} {r.get('action','')} {('@'+str(r.get('ref_price',''))) if r.get('ref_price') else ''}")
    if s.get("watch"):
        lines.append("- 参考币种（不下单）：")
        for w in s["watch"]:
            lines.append(f"  · {w['symbol']} {w['price']} ({w['chg24_pct']:+.2f}%) 4H {w['state_4h']} / 1D {w['state_1d']} 信号 {w['signal']}")
    if s["anomalies"]:
        lines.append("- ⚠️ 异常：" + "；".join(s["anomalies"]))
    pages = os.environ.get("PAGES_URL", "").strip()
    if pages:
        lines.append(f"- 看板：{pages}")
    lines.append("_模拟盘自动日报，不构成投资建议。_")
    return title, "\n".join(lines)


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="不跑交易，只打印推送内容")
    args = ap.parse_args()

    os.makedirs(os.path.join(ROOT, "outputs", "paper"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "deliverables"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)

    import paper_trader as PT
    from build_dashboard import build as build_dashboard

    cycle_err = None
    if not args.dry_run:
        try:
            PT.run_cycle(verbose=False)
        except Exception as e:  # noqa: BLE001
            import traceback
            cycle_err = f"{type(e).__name__}: {e}"
            print(f"[cloud] ❌ 模拟盘周期失败: {cycle_err}")
            traceback.print_exc()
        try:
            build_dashboard()
        except Exception as e:  # noqa: BLE001
            print(f"[cloud] 看板生成失败: {e}")

    # 汇总
    state = PT.load_state() if not args.dry_run else json.load(open(os.path.join(ROOT, "outputs", "paper", "state.json"), encoding="utf-8"))
    eq = []
    eq_path = os.path.join(ROOT, "outputs", "paper", "equity.csv")
    if os.path.exists(eq_path):
        import pandas as pd
        eq = pd.read_csv(eq_path).to_dict(orient="records")
    trades_count = 0
    tr_path = os.path.join(ROOT, "outputs", "paper", "trades.csv")
    if os.path.exists(tr_path):
        import pandas as pd
        trades_count = len(pd.read_csv(tr_path))
    sig_tail = []
    sig_path = os.path.join(ROOT, "outputs", "paper", "signals.csv")
    if os.path.exists(sig_path):
        import pandas as pd
        sig_tail = pd.read_csv(sig_path).tail(5).to_dict(orient="records")
    summary = build_summary(state, eq, trades_count, sig_tail)
    summary["cloud_cycle_ok"] = cycle_err is None
    summary["data_sources"] = state.get("last_data_sources", [])
    if cycle_err:
        summary["anomalies"].insert(0, f"云端周期失败（数据未更新）：{cycle_err[:160]}")
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    with open(os.path.join(ROOT, "outputs", "paper", "cloud_health.json"), "w", encoding="utf-8") as f:
        json.dump(dict(ok=cycle_err is None, error=cycle_err,
                       data_sources=summary.get("data_sources", []),
                       generated_at=summary["generated_at"],
                       last_cycle_utc=summary.get("last_cycle_utc"),
                       equity=summary.get("equity"),
                       push_channel=detect_channel() or None,
                       last_push_date=_read_last_push_date()), f, ensure_ascii=False, indent=1)

    # 因子快照（只观测；写入 outputs/factors/，随每日 commit 回仓库，供 5 周观察期积累）
    try_factor_snapshot()

    # 看板 → docs/index.html（GitHub Pages）
    dash = os.path.join(ROOT, "deliverables", "live_dashboard.html")
    if os.path.exists(dash):
        shutil.copyfile(dash, os.path.join(ROOT, "docs", "index.html"))
        print("[cloud] docs/index.html 已更新")

    title, md = render_markdown(summary)
    print(title)
    print(md)
    skip_push = os.environ.get("SKIP_PUSH", "") in ("1", "true", "True")
    event_name = os.environ.get("GITHUB_EVENT_NAME", "local")
    force_push = os.environ.get("FORCE_PUSH", "") in ("1", "true", "True")
    today_cst = datetime.now(CST).date().isoformat()
    last_push = {}
    if os.path.exists(LAST_PUSH):
        try:
            with open(LAST_PUSH, "r", encoding="utf-8") as f:
                last_push = json.load(f)
        except Exception:
            last_push = {}
    already_pushed_today = str(last_push.get("date", "")) == today_cst
    channel = detect_channel()
    if args.dry_run or args.no_push or skip_push:
        if args.dry_run:
            push("（dry-run）" + title, md, dry_run=True)
        else:
            print("[push] 跳过推送（--no-push 或 SKIP_PUSH=1）")
    elif event_name == "schedule" and already_pushed_today and not force_push:
        print(f"[push] 今日（{today_cst}）已推送过，跳过重复推送（定时任务去重）")
    else:
        push(title, md)
        os.makedirs(os.path.dirname(LAST_PUSH), exist_ok=True)
        with open(LAST_PUSH, "w", encoding="utf-8") as f:
            json.dump(dict(date=today_cst, channel=channel, at=datetime.now(CST).isoformat(timespec="seconds"),
                           event=event_name), f, ensure_ascii=False, indent=1)
        print(f"[push] 今日已推送：channel={channel or 'none'} date={today_cst} event={event_name}")

    # 日历提醒（5 周后因子接入、明年 7 月开通 CME/链上数据）——即使电脑关机也能经云端微信收到
    push_enabled = not (args.dry_run or args.no_push or skip_push)
    process_reminders(push_enabled=push_enabled, dry_run=args.dry_run)
    return summary


if __name__ == "__main__":
    main()
