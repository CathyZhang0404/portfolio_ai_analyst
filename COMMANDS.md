# Commands Cheatsheet / 常用命令

All commands assume you're in the project root:

```bash
cd ~/portfolio_ai_analyst
```

---

## 1. Daily Dashboard / 每日 Dashboard (most common)

One-shot. Asks "did you trade?" then either pulls Robinhood or skips.

```bash
./scripts/morning_brief.sh
```

Variants:

```bash
./scripts/morning_brief.sh --pull       # always pull Robinhood first
./scripts/morning_brief.sh --no-pull    # always skip, use cached snapshot
```

Then open http://localhost:8501 in your browser. Ctrl-C in terminal to stop.

---

## 2. Manual Dashboard (no script) / 手动开 Dashboard

```bash
set -a; source .env; set +a
streamlit run app/daily_brief_app.py
```

In the dashboard:
- `R` key = rerun (re-render with same cached data)
- `C` key = clear cache + rerun (force fresh data, ~60-90 sec first load)

---

## 3. Refresh Robinhood Portfolio / 刷新仓位

Run this after you trade (buy/sell). Prompts for username, password, and
SMS/email code. Credentials are never stored.

```bash
python scripts/pull_robinhood.py
```

Writes **`data/robinhood_snapshot.json`** (and does **not** create a CSV unless you pass `--legacy-csv`).

---

## 4. Markdown Report / 生成 Markdown 报告

Writes per-portfolio and per-ticker markdown files under `reports/`.

```bash
set -a; source .env; set +a
python scripts/pull_robinhood.py --legacy-csv
python run_analysis.py data/my_robinhood.csv \
    --benchmark SPY --history-period 2y
```

(`run_analysis.py` still expects a CSV — generate one with `--legacy-csv`, or export your own.)

---

## 5. CLI Daily Brief (no web UI) / 终端版每日简报

If you don't want the dashboard, print the markdown brief to terminal:

```bash
set -a; source .env; set +a
python scripts/daily_brief.py --top 15 --news-hours 48
```

Save to file:

```bash
python scripts/daily_brief.py --top 15 > reports/brief_$(date +%Y%m%d).md
```

---

## 6. Tests / 测试

```bash
python -m unittest discover -s tests -v
```

---

## 7. First-Time Setup / 首次安装

Only needed once on a new machine:

```bash
cd ~/portfolio_ai_analyst
python -m venv .venv                 # or use existing conda env
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                 # then edit .env with your keys
```

`.env` needs at minimum:

```
FINNHUB_API_KEY=your_key_here
```

---

## 8. Useful One-offs / 小工具

```bash
# Check what's in your CSV
head -5 data/my_robinhood.csv

# List recent reports
ls -lt reports/ | head -10

# See backup CSVs (after a Robinhood pull)
ls -lt data/my_robinhood.bak*.csv 2>/dev/null

# Kill a stuck streamlit
pkill -f "streamlit run"
```

---

## Typical morning flow / 典型早上流程

```bash
cd ~/portfolio_ai_analyst
./scripts/morning_brief.sh
# answer y/n on "did you trade?"
# wait 60-90s for first ticker load (after that everything is cached)
# review Executive Summary -> Alerts -> per-ticker recs
# Ctrl-C when done
```

---

## Where things live / 文件位置

| File | What |
|------|------|
| `data/robinhood_snapshot.json` | Latest RH pull (stocks + account totals); **Daily Brief reads this** |
| `data/my_robinhood.csv` | Legacy; only if you run `pull_robinhood.py --legacy-csv` |
| `reports/` | Generated markdown reports |
| `.env` | API keys (gitignored) |
| `app/daily_brief_app.py` | The dashboard code |
| `src/recommendations.py` | Rec engine + alert weights (tweak here) |
| `src/social_media.py` | Reddit/StockTwits/News adapters |
| `COMMANDS.md` | This file |
