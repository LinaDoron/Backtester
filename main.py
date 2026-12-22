import asyncio
import html
import logging
import os
import sys

from aiogram import Bot, Dispatcher

from bot.handlers import router
from core.alerts import alerter
from core.config import config
from download_data import download_all_data, expected_csv_paths
from brain.llm_client import close_llm_client
from muscle.engine import load_data_to_cache


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)


async def ensure_data_loaded() -> None:
    paths = expected_csv_paths()
    missing = [p for p in paths.values() if not os.path.exists(p)]
    if missing:
        logging.getLogger(__name__).info(
            "Local CSV market data not found; downloading initial 60d M5 history..."
        )
        await asyncio.to_thread(download_all_data)
    await asyncio.to_thread(load_data_to_cache)


async def run_bot() -> None:
    setup_logging()
    logger = logging.getLogger(__name__)

    await ensure_data_loaded()

    bot = Bot(token=config.TELEGRAM_TOKEN)
    alerter.attach_bot(bot)

    dp = Dispatcher()
    dp.include_router(router)

    try:
        try:
            await bot.send_message(
                chat_id=config.ADMIN_ID,
                text=(
                    f"<b>Backtester</b> is online.\n"
                    f"Data loaded into RAM | Model: <code>{html.escape(config.LLM_MODEL)}</code>"
                ),
                parse_mode="HTML",
            )
        except Exception as exc:
            logger.warning("Failed to send startup message: %s", exc)

        logger.info("Backtester started | llm=%s (%s)", config.LLM_MODEL, config.LLM_BASE_URL)
        await bot.delete_webhook(drop_pending_updates=True)
        await dp.start_polling(bot)
    finally:
        await close_llm_client()
        alerter.detach_bot()
        await bot.session.close()
        logger.info("Backtester stopped cleanly.")


def main() -> None:
    try:
        asyncio.run(run_bot())
    except KeyboardInterrupt:
        pass
    except Exception:
        logging.getLogger(__name__).critical("Fatal crash in Backtester", exc_info=True)
        raise


if __name__ == "__main__":
    main()
