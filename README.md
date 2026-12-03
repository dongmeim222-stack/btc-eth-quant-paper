# BTC/ETH 量化模拟盘 · 云端每日任务

每天北京时间 08:10 自动跑一轮模拟盘（拉 OKX/Gate 行情 → 策略信号 → 模拟撮合 → 更新状态/看板），
并把日报推送到微信（Server酱 / PushPlus / 企业微信机器人任一），看板发布到 GitHub Pages。

## 文件
- `code/paper_trader.py` —— 模拟盘引擎（BTC/ETH 开仓，BNB/OKB/SOL 仅参考）
- `code/cloud_run_daily.py` —— 云端每日入口（跑周期 + 看板 + 微信推送）
- `code/build_dashboard.py` —— 看板生成器
- `outputs/paper/` —— 模拟盘状态（提交回仓库，跨天连续）
- `docs/index.html` —— 云端看板（GitHub Pages）
- `.github/workflows/daily.yml` —— GitHub Actions 定时任务
- `requirements.txt`

## 配置（GitHub Actions → Settings → Secrets and variables → Actions）
Secrets（任选其一即可）：
- `SERVERCHAN_KEY` —— Server酱 SendKey（推送到个人微信，最推荐）
- `PUSHPLUS_TOKEN` —— PushPlus token
- `WECOM_WEBHOOK` —— 企业微信群机器人 webhook
- `WECHAT_PUSH_CHANNEL` —— 可选，强制指定 serverchan/pushplus/wecom/webhook

Variables（可选）：
- `PAGES_URL` —— 你的看板地址（如 https://<用户名>.github.io/<仓库名>/）

## 本地运行
```bash
pip install -r requirements.txt
python code/cloud_run_daily.py --dry-run   # 只打印日报，不推送
python code/cloud_run_daily.py             # 跑周期 + 看板 + 推送
```

## 免责声明
模拟盘/回测数据，不构成投资建议；策略为高风险档，历史最大回撤 -74%。
