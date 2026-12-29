# Finance Tracker Telegram Bot (`qwen3:1.7b` + SQLite)

A self-hosted, natural-language personal finance tracker you chat with over Telegram.

**Architecture principle:** `qwen3:1.7b` (via your local Ollama server) is used **only** to parse natural language into structured JSON (intent, amount, item, category, wallet, counterparty, date). All data lives in SQLite, and **100% of the math** (wallet balances, category totals, percentages, debt netting, and monospace tables) runs deterministically in Python/SQL using exact integer minor units (paisa) — never LLM arithmetic.

## Features

- **Natural-language logging (English & Banglish/BDT):**
  - `rickshaw 10tk`, `Food order 100tk`, `cha 20`, `biriyani 250 bkash`
  - Multi-item messages: `cha 20 and rickshaw 30`
  - Income: `salary 35000 bank`, `received 1500 freelance bkash`
  - Wallet transfers: `moved 2000 from bank to bkash`, `cash out 1000 bkash to cash`
- **Multiple wallets with live balances:**
  - Pre-seeded with **Cash**, **bKash**, **Nagad**, and **Bank** (add more anytime with `/addwallet Rocket`).
  - Adjust starting/current balances via `set cash balance 5000` or `/setbalance cash 5000`.
- **Full debt & loan tracking (both directions + settlements):**
  - `owe Rahim 500 for dinner` (IOU without changing wallet cash)
  - `borrowed 1000 from Karim cash` (adds 1,000 to Cash + records debt)
  - `lent 500 to Sami via bkash` (deducts 500 from bKash + records receivable)
  - `paid Rahim 300 back` / `Sami returned 500` (partial or full settlements)
- **Natural-language queries & monospace tables in Telegram:**
  - `how much I owe money` → Monospace table of everyone you owe + total
  - `who owes me` → Monospace table of money owed to you + total
  - `wallet balances` → Monospace wallet balance table + net total
  - `show food expenses this month` / `show last 10 transactions` → Monospace table
  - `summary this week` → Income/expense/net + category breakdown with `%`
- **Auto-save + quick Undo / Edit inline buttons:**
  - Every logged message replies immediately with the parsed card and inline buttons: **Edit Category**, **Edit Wallet**, **Edit Amount**, and **Undo** (with **Restore**).
- **Automated backups & daily check-in reminders:**
  - Hot SQLite backups via `sqlite3.Connection.backup()` saved to `./data/backups/` (keeping the last 14 copies) and sent directly to your Telegram chat daily at **11:30 PM** (`Asia/Dhaka`) or anytime with `/backup`.
  - Daily **11:00 PM** (`Asia/Dhaka`) reminder with today's recap, customizable anytime via `/reminder [HH:MM|on|off|test]`.
- **Private by default:** Locked to `ALLOWED_USER_IDS`.

---

## Prerequisites

1. **Telegram Bot Token:** Message `@BotFather` → `/newbot` → copy the token.
2. **Your Telegram User ID:** Message `@userinfobot` → copy your numeric `Id`.
3. **Ollama with `qwen3:1.7b` on your homeserver:**
   ```bash
   ollama pull qwen3:1.7b
   ```

---

## Setup

Copy the example environment file and fill in your values:

```bash
cp .env.example .env
```

Edit `.env`:

```env
TELEGRAM_BOT_TOKEN=123456:ABC-your-token
ALLOWED_USER_IDS=123456789
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3:1.7b
```

> **Note for Docker users:** `docker-compose.yml` uses `network_mode: host` so the container can reach a local Ollama server directly at `http://localhost:11434` without exposing Ollama externally. If Ollama runs on a different machine, set `OLLAMA_BASE_URL` in `.env` to that host's IP/port.

---

## Option A: Run with Docker Compose (Recommended for Homeserver)

```bash
docker compose up -d --build
docker compose logs -f
```

Your SQLite database is persisted on the host at `./data/finance.db`.

---

## Option B: Run Locally with Python `venv` (or `uv`)

Using `uv`:
```bash
uv venv
source .venv/bin/activate
uv pip install -e .
finance-bot
```

Or with standard `python3`:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
python -m finance_bot
```

### Optional `systemd` service (for bare-metal homeserver)

Create `/etc/systemd/system/finance-bot.service`:
```ini
[Unit]
Description=Finance Tracker Telegram Bot
After=network-online.target ollama.service
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/home/kheyal/ws_dev/finance-tracker-bot
ExecStart=/home/kheyal/ws_dev/finance-tracker-bot/.venv/bin/finance-bot
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

Then enable and start:
```bash
sudo systemctl daemon-reload
sudo systemctl enable --now finance-bot
```

---

## Telegram Commands

| Command | Description |
| --- | --- |
| `/start`, `/help` | Show natural-language examples & commands |
| `/balance` | Monospace table of all wallet balances |
| `/summary [today\|week\|month\|last_month\|year\|all]` | Income, expense, net, and category breakdown |
| `/record [day\|yesterday\|week\|month\|YYYY-MM-DD\|25 dec]` | Detailed transaction table + totals + full notes for any period or date |
| `/export [all\|day\|yesterday\|week\|month\|year\|YYYY-MM-DD\|25 dec]` | Download a full detailed CSV datasheet (Excel/Sheets UTF-8 BOM, all columns) |
| `/recent [n]` | Monospace table of the last `n` transactions (default 15) |
| `/debts [owe\|owed]` | Table of money you owe and money owed to you |
| `/person <name>` | Detailed PNG debt log (with descriptions & net balance) for one person |
| `/edit <id> <person\|amount\|desc> <value>` | Edit person name, amount, or description of any entry by ID |
| `/rename <old> -> <new>` | Rename or merge a person across all debt entries |
| `/setbalance <wallet> <amount>` | Set a wallet's current balance (e.g. `/setbalance cash 5000`) |
| `/addwallet <name>` | Add a custom wallet (e.g. `/addwallet Rocket`) |
| `/desc <id> <text>` | Set or edit the description of any transaction by ID |
| `/undo` | Undo your most recent transaction |
| `/backup` | Take a hot SQLite backup now and send the `.db` file to Telegram |
| `/reminder [HH:MM\|on\|off\|test]` | View, pause/resume, test, or change the daily check-in time (e.g. `/reminder 23:00` or `/reminder 11pm`) |
| `/status` | Check SQLite stats, reminder/backup schedules, and live Ollama/`qwen3:1.7b` connectivity |

---

## Restoring a Backup

To restore any backup (from `./data/backups/` or downloaded from Telegram):
```bash
docker compose down
rm -f data/finance.db-wal data/finance.db-shm
cp data/backups/finance_YYYY-MM-DD_233000_auto.db data/finance.db
docker compose up -d
```

---

## Running Tests

```bash
uv pip install -e ".[dev]"
pytest -v
```
