import asyncio
import html
import logging
import os
import traceback

from aiogram import F, Router, types
from aiogram.filters import Command
from aiogram.types import FSInputFile

from brain.llm_client import LLMBillingError, generate_strategy_code
from core.alerts import alerter
from core.config import config
from download_data import download_all_data
from muscle import sandbox
from muscle.engine import get_cache_stats, load_data_to_cache, run_backtest

logger = logging.getLogger(__name__)
router = Router(name="backtester_admin")

# Router-level allowlist: silently ignore all messages from non-admin users
router.message.filter(
    lambda msg: msg.from_user is not None and msg.from_user.id == config.ADMIN_ID
)

# Prevents concurrent backtests or overlapping CSV downloads from exhausting RAM / clobbering temp/
_backtest_lock = asyncio.Lock()


@router.message(Command("start", "help"))
async def cmd_start(message: types.Message) -> None:
    await message.answer(
        "<b>AI Backtester is ready.</b>\n\n"
        "Send a trading strategy hypothesis in plain text (English or any language) "
        "to translate it into sandboxed Python and backtest it on EUR/USD, GBP/USD, and USD/CHF M5 data.\n\n"
        "Commands:\n"
        "/ping — inspect RAM cache, active LLM model, and sandbox status\n"
        "/update_data — fetch fresh 60-day M5 candles and merge into local history",
        parse_mode="HTML",
    )


@router.message(Command("ping"))
async def cmd_ping(message: types.Message) -> None:
    stats = get_cache_stats()
    if sandbox.bwrap_path():
        sb_status = "🟢 bubblewrap (full OS isolation)"
    elif os.name == "nt":
        sb_status = "🟡 Windows Job Object (RAM limit)"
    else:
        sb_status = "🔴 no bubblewrap (install: sudo apt install bubblewrap)"

    lines = [
        "<b>Backtester status:</b> online\n",
        f"• LLM model: <code>{html.escape(config.LLM_MODEL)}</code>",
        f"• Sandbox: {sb_status}",
        "\n<b>Market data in RAM:</b>",
    ]
    for asset in ("EUR", "GBP", "CHF"):
        lines.append(f"• <b>{asset}:</b> {html.escape(stats.get(asset, 'not loaded'))}")

    await message.answer("\n".join(lines), parse_mode="HTML")


@router.message(Command("update_data"))
async def cmd_update_data(message: types.Message) -> None:
    if _backtest_lock.locked():
        await message.answer("⏳ Another backtest or data update is currently running. Please wait.")
        return

    async with _backtest_lock:
        status_msg = await message.answer("📥 Downloading fresh M5 candles from Yahoo Finance...")
        try:
            await asyncio.to_thread(download_all_data)
            await asyncio.to_thread(load_data_to_cache)
            stats = get_cache_stats()
            lines = ["✅ <b>Market data updated and reloaded into RAM:</b>\n"]
            for asset in ("EUR", "GBP", "CHF"):
                lines.append(f"• <b>{asset}:</b> {html.escape(stats.get(asset, '—'))}")
            await status_msg.edit_text("\n".join(lines), parse_mode="HTML")
        except Exception as exc:
            logger.exception("Error while running /update_data")
            await alerter.error(
                f"Market data update failed:\n{traceback.format_exc()}",
                key="update_data_failed",
            )
            await status_msg.edit_text(f"❌ Failed to update market data ({type(exc).__name__}). Check logs.")


@router.message(F.text)
async def handle_hypothesis(message: types.Message) -> None:
    if not message.text:
        return

    if _backtest_lock.locked():
        await message.answer("⏳ A previous backtest is still running. Please wait for it to finish.")
        return

    async with _backtest_lock:
        status_msg = await message.answer("🧠 Translating strategy hypothesis...")

        try:
            llm_response = await generate_strategy_code(message.text)

            if llm_response and isinstance(llm_response.get("non_strategy_reply"), str):
                reply_text = llm_response["non_strategy_reply"].strip()
                if reply_text:
                    await status_msg.edit_text(reply_text)
                    return

            if not llm_response or not isinstance(llm_response.get("code"), str):
                await status_msg.edit_text(
                    "Could not generate strategy code from that prompt. Please rephrase and try again."
                )
                return

            strategy_config = llm_response.get("config")
            code_str = llm_response["code"]

            await status_msg.edit_text("⚙️ Strategy generated. Running backtest in sandbox...")
            result = await asyncio.to_thread(run_backtest, code_str, strategy_config)

            if result.get("sandbox_alert"):
                await alerter.error(str(result["sandbox_alert"]), key="sandbox_runtime")

            if result.get("error"):
                err_txt = str(result["error"])[:3500]
                await status_msg.edit_text(f"Execution error:\n{err_txt}")
                return

            risk_str = f"{strategy_config['risk_pct'] * 100:.2f}".rstrip("0").rstrip(".")
            report = (
                f"<b>Backtest complete</b>\n\n"
                f"Starting balance: ${strategy_config['deposit']:.2f}\n"
                f"Final balance: ${result['final_deposit']:.2f}\n"
                f"Net PnL: <b>${result['total_pnl']:.2f}</b>\n\n"
                f"Max drawdown (MDD): <b>{result['mdd']:.2f}%</b>\n\n"
                f"Win rate: <b>{result['winrate']:.1f}%</b>\n"
                f"Total trades: {result['total_trades']} ({result['wins']}✅ / {result['losses']}❌)\n"
                f"Early exits (Closed): {result.get('closed', 0)}\n\n"
                f"Risk per trade: {risk_str}%\n"
                f"Risk-to-Reward: 1:{strategy_config['tp_ratio']}"
            )

            await message.answer_photo(
                photo=FSInputFile(result["plot_path"]),
                caption=report,
                parse_mode="HTML",
            )
            if os.path.exists(result["log_path"]):
                await message.answer_document(
                    document=FSInputFile(result["log_path"]),
                    caption="📄 Trades log (trades_log.csv)",
                )

            try:
                await status_msg.delete()
            except Exception:
                pass

        except LLMBillingError:
            await status_msg.edit_text(
                "🚨 LLM API billing or authentication error. Check your API key, credits, or quota."
            )
        except Exception as exc:
            logger.exception("Unhandled failure while processing hypothesis")
            await alerter.error(
                f"Unhandled backtest failure:\n{traceback.format_exc()}",
                key=f"handler_{type(exc).__name__}",
            )
            await status_msg.edit_text(f"❌ Internal error ({type(exc).__name__}). Details logged.")
