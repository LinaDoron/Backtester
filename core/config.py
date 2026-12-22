from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    # Telegram
    TELEGRAM_TOKEN: str
    ADMIN_ID: int

    # Alerts
    ALERT_COOLDOWN_SEC: int = 300

    # LLM (OpenAI-compatible endpoint)
    LLM_API_KEY: str
    LLM_BASE_URL: str = "https://openrouter.ai/api/v1"
    LLM_MODEL: str = "deepseek/deepseek-chat"

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("ALERT_COOLDOWN_SEC")
    @classmethod
    def validate_cooldown(cls, value: int) -> int:
        if value < 0:
            raise ValueError("ALERT_COOLDOWN_SEC must be >= 0")
        return value

    @property
    def csv_dir(self) -> Path:
        return BASE_DIR / "data" / "csv"

    @property
    def temp_dir(self) -> Path:
        return BASE_DIR / "temp"


config = Settings()
config.csv_dir.mkdir(parents=True, exist_ok=True)
config.temp_dir.mkdir(parents=True, exist_ok=True)
