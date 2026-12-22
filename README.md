# Backtester — AI-Powered SMC & Quarterly Theory Backtesting Bot

A **single-owner, self-hosted** Telegram bot that translates plain-text trading strategy hypotheses (in English or any other language) into **sandboxed Python code**, executes them against historical **EUR/USD, GBP/USD, and USD/CHF** 5-minute data using a curated **Smart Money Concepts (SMC) & Quarterly Theory** library, and replies with performance metrics, an equity curve chart (`equity.png`), and a full CSV trade log (`trades_log.csv`).

---

## Why This Project Stands Out

- **Defense-in-depth sandbox for LLM-generated code** — never runs untrusted Python directly in the bot process:
  1. **AST safety validator** (`validate_strategy_safety`) enforces a single allowed import (`from muscle.smc_alphabet import *`), blocking `open`, `eval`, `exec`, dunder identifiers, `to_*`/`read_*` methods, `query`, `format`, and `async`/`global`.
  2. **AST complexity validator** (`validate_strategy_shape`) allows exactly one `find_smt_chain` call and one non-nested `for` loop (no `while` loops), mitigating algorithmic DoS.
  3. **OS-level process isolation** (`muscle/sandbox.py`):
     - **Linux:** runs inside **`bubblewrap`** (`--unshare-all`, `--die-with-parent`, `--new-session`) with **no network**, read-only system/venv/`muscle` mounts, zero access to `.env` or CSV files, and `resource.RLIMIT_AS` capped at 2 GB.
     - **Windows:** attaches the subprocess to a **Job Object** via `ctypes` enforcing a 2 GB per-process memory cap and kill-on-close.
     - Minimal environment whitelist — API keys and bot tokens are never passed to the child process.
  4. **Restricted runtime & safe IPC** (`muscle/sandbox_runner.py`): strips `builtins` down to safe primitives, hides `pandas`/`numpy` via `__all__`, redirects strategy `print()` to `stderr`, and returns results strictly as **JSON (`allow_nan=False`) — never `pickle`** — so untrusted output cannot achieve code execution in the host process.
  5. **Automated self-check** (`python -m muscle.sandbox_check`) validates normal execution, OOM termination, `.env` invisibility, and network isolation bypassing the AST validator directly.
- **Careful quant / market-structure modeling**
  - Converts all UTC candles to `America/New_York` and handles DST transitions cleanly with wall-clock resampling offsets for `H4` / `D1` (17:00 NY session boundaries).
  - Avoids look-ahead bias (quarter extremes clipped to `<= current_time`, TPD reads only the right candle's `open`).
  - Conservative trade simulation: checks **SL before TP** when both trigger within the same candle (including the entry bar).
  - Consistent `USDCHF` inverse-correlation handling across SMT, PSP, TPD, and trade direction mapping.
- **Operational hygiene**
  - Thread-safe Matplotlib `Figure()` rendering (no global `pyplot` state).
  - `asyncio.Lock()` prevents concurrent heavy backtests or overlapping data refreshes.
  - Atomic CSV updates (`.csv.tmp` → replace) accumulate history beyond Yahoo Finance's 60-day M5 limit.
  - Silent router-level `ADMIN_ID` allowlist, finite-number config/output validation, graceful `AsyncOpenAI` shutdown, and standard Python logging with throttled Telegram error alerts.

---

## Architecture

```mermaid
flowchart TD
    U[Owner in Telegram] <-->|aiogram polling| H[bot/handlers.py\nADMIN_ID filter + asyncio.Lock]
    H -->|/update_data| D[download_data.py\nYahoo Finance 60d M5 merge]
    D -->|atomic CSV write| CSV[(data/csv/*.csv)]
    CSV -->|America/New_York + QT labels| CACHE[(RAM DATA_CACHE)]

    H -->|hypothesis text| LLM[brain/llm_client.py\nOpenAI-compatible API]
    LLM -->|JSON: config + code| ENG[muscle/engine.py\nConfig & Finite Checks + AST Validators]
    ENG -->|pickle via stdin| SB[muscle/sandbox.py\nbubblewrap / Job Object + RLIMIT_AS]
    SB --> RUN[muscle/sandbox_runner.py\nRestricted builtins + smc_alphabet only]
    RUN -->|strict JSON via stdout| ENG
    CACHE --> ENG
    ENG -->|Figure PNG + trades_log.csv| H

    H & LLM --> AL[core/alerts.py\nLogging + Throttled Admin Alerts]
    AL --> U
```

---

## Project Structure

```text
backtester/
├── .env.example          # Environment variable template
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── main.py               # Entry point, auto-download, RAM cache, graceful shutdown
├── download_data.py      # Fetches 60d M5 candles from Yahoo Finance & merges atomically
├── core/
│   ├── config.py         # Pydantic BaseSettings & directory setup
│   └── alerts.py         # Standard logging + throttled Telegram alerts to ADMIN_ID
├── bot/
│   └── handlers.py       # Silent ADMIN_ID router, _backtest_lock, /start, /ping, /update_data
├── brain/
│   ├── llm_client.py     # Lazy AsyncOpenAI client, billing detection, JSON/code cleanup
│   └── prompts.py        # System prompt specifying Quarterly Theory & smc_alphabet API
├── muscle/
│   ├── engine.py         # DATA_CACHE, AST validators, finite checks, Figure() plot, stats
│   ├── sandbox.py        # OS isolation (Linux bubblewrap / Windows Job Object)
│   ├── sandbox_runner.py # Isolated strategy executor (JSON-only response, allow_nan=False)
│   ├── sandbox_check.py  # Self-verification CLI (`python -m muscle.sandbox_check`)
│   ├── smc_alphabet.py   # SMC & Quarterly Theory indicator library + RM trade simulator
│   └── time_theory.py    # NY timezone conversion & week / true_date / macro_q / micro_q labels
├── data/csv/.gitkeep     # Local M5 CSV storage (ignored by Git)
└── temp/.gitkeep         # Generated equity.png & trades_log.csv (ignored by Git)
```

---

## Quarterly Theory Timeframe Model

All timestamps are converted to **`America/New_York`**:

| Timeframe | Resample Rule | Quarter Label | Window Definition |
| --- | --- | --- | --- |
| `D1` | `1D` (offset 17:00 NY) | — | Candles only (TPD supported; no SMT/MSS/OB/PSP) |
| `H4` | `4h` (offset 17:00 NY) | `week` | Sunday 17:00 NY → Friday 17:00 NY (labeled with Monday's date) |
| `H1` | `1h` | `true_date` | 18:00 NY → next 18:00 NY (labeled with closing date) |
| `M15` | `15min` | `macro_q` | 6-hour quarters: `18–00`, `00–06`, `06–12`, `12–18` (`YYYY-MM-DD_Q1..Q4`) |
| `M5` | raw M5 | `micro_q` | Four 90-minute slices inside each macro quarter (`..._M1..M4`) |

---

## `muscle/smc_alphabet.py` Reference

| Function | Purpose |
| --- | --- |
| `resample_to_timeframe(df, freq)` | Resamples M5 data (`1D`, `4h`, `1h`, `15min`, `5min`) with DST-safe wall-clock offsets for `4h`/`1D` |
| `find_smt_chain(eur, gbp, chf, levels)` | Detects single or hierarchical SMT divergences (`≥ 1 pip` sweep; CHF inverted) |
| `trade_side_for_asset(smt_type, asset)` | Maps EUR/GBP SMT direction to asset trade side (inverts `CHF`) |
| `sweep_time(frames, smt, asset)` | Finds the exact sweep candle timestamp on the entry timeframe |
| `check_psp(ts, eur, gbp, chf, smt, tf)` | Precision Swing Point candle color divergence check |
| `check_tpd(ts, eur, gbp, chf, tf)` | Three-candle decorrelation filter (uses only `open` of the right candle) |
| `check_dfr(data, ts, side, price, tf)` | Dealing Range premium/discount filter (`H1` or `M15`) |
| `find_mss(data, start, side, ...)` | Market Structure Shift + breakout FVG within the SMT quarter |
| `find_fvg(data, start_idx, end_idx, type)` | 3-candle Fair Value Gap scanner |
| `find_ifvg(data, start, side, label)` | Inverted FVG closed through after sweep and retested |
| `find_bpr(data, start, side, label)` | Balanced Price Range (inverted FVG overlapped by same-side FVG) |
| `find_order_block_after(data, start, side, label)` | First valid engulfing Order Block at the quarter extreme |
| `find_breaker_block(data, start, side, label)` | Opposing Order Block broken by body close after sweep |
| `find_rejection_block(data, start, side, label)` | Two-candle long-wick (≥ 50%) liquidity rejection block |
| `find_propulsion_block(data, zone, side, label)` | Follow-up OB off a touched zone with 50% mean-threshold invalidation |
| `find_entry_levels(...)` | Resolves entry price, quarter-extreme SL, and test timestamp |
| `simulate_trade_with_rm(...)` | Fixed fractional risk simulator (SL checked before TP; optional forced exit via `invalidation`) |

---

## Setup

### 1. Prerequisites

- **Python 3.11+**
- A **Telegram** bot token (`@BotFather`) and your numeric user ID (`ADMIN_ID`)
- An API key for any **OpenAI-compatible LLM provider** (OpenRouter, DeepSeek, OpenAI, etc.)
- *(Strongly recommended on Linux)* **`bubblewrap`** for full filesystem & network sandboxing:
  ```bash
  sudo apt update && sudo apt install -y bubblewrap
  ```

### 2. Install & configure

```bash
git clone https://github.com/<your-username>/backtester.git
cd backtester

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
cp .env.example .env
```

Fill in `.env`:
- `TELEGRAM_TOKEN` — bot token from `@BotFather`
- `ADMIN_ID` — your numeric Telegram user ID (all other users are silently ignored)
- `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` — e.g. OpenRouter (`deepseek/deepseek-chat`), direct DeepSeek, or OpenAI (`gpt-4o-mini`)
- `ALERT_COOLDOWN_SEC` — cooldown between repeated Telegram error alerts (default `300`)

### 3. Download initial data & verify the sandbox

```bash
python download_data.py
python -m muscle.sandbox_check
```

`sandbox_check` verifies:
1. The reference strategy runs end-to-end inside the sandbox.
2. Memory exhaustion is cleanly caught and terminated at 2 GB.
3. *(Linux with `bubblewrap`)* `.env` is invisible and outbound network sockets are blocked even when bypassing the AST validator.

> **Ubuntu 24.04+ note:** If `bwrap` fails with a user-namespace permission error, check `sysctl kernel.apparmor_restrict_unprivileged_userns` or configure an AppArmor profile for `/usr/bin/bwrap`.

### 4. Run the bot

```bash
python main.py
```

If `data/csv/` is empty, the bot automatically downloads the latest 60 days of M5 data for `EURUSD=X`, `GBPUSD=X`, and `USDCHF=X` before starting polling.

---

## Commands & Example Prompts

**Commands:**
- `/start`, `/help` — quick overview
- `/ping` — LLM model, sandbox status (`bubblewrap` / Job Object), and loaded candle counts/date ranges
- `/update_data` — fetch the latest 60 days of M5 candles from Yahoo Finance and merge into your accumulated CSV history

**Example strategy messages** (English or Russian both work):
- *"Backtest a daily SMT with H1 MSS and FVG entry. Deposit 10000, risk 1%, RR 1:3."*
- *"Daily to 6h SMT chain, enter on M15 Breaker Block with PSP confirmation, risk 0.5%, RR 1:2."*
- *"H4 weekly SMT, enter on M15 Propulsion Block off an iFVG, filter by DFR, 1:2.5 RR."*

---

## Known Limitations

- **Yahoo Finance 60-day M5 cap:** `yfinance` returns at most 60 calendar days of 5-minute FX data per request. Running `/update_data` periodically merges new candles into `data/csv/*.csv` so your local dataset grows past 60 days over time.
- **No spread, commission, or slippage modeling:** `simulate_trade_with_rm` evaluates OHLC candle levels directly with conservative intra-bar SL-before-TP ordering.
- **Fixed asset trio:** The correlation logic (`SMT`, `PSP`, `TPD`) is built around `EURUSD`, `GBPUSD`, and inversely correlated `USDCHF`.
- **Single-user by design:** `ADMIN_ID` restricts access strictly to one owner; `temp/equity.png` and `temp/trades_log.csv` are overwritten on each run behind `asyncio.Lock()`.
- **Model compatibility:** Some reasoning models reject custom `temperature` values or wrap JSON inconsistently — if a model struggles to emit valid JSON, switch `LLM_MODEL` to a reliable coding/instruction model.

---

## Disclaimer

This software is provided strictly for **educational, engineering, and quantitative research purposes**. It does **not** constitute financial or investment advice, and historical backtest results (especially on free OHLC retail feeds without transaction costs) are **not** indicative of future trading performance. Never risk capital you cannot afford to lose.

---

## License

This project is licensed under the [MIT License](LICENSE).
