import json
import logging
import re

from openai import APIStatusError, AsyncOpenAI

from brain.prompts import SYSTEM_PROMPT
from core.alerts import alerter
from core.config import config

logger = logging.getLogger(__name__)

_llm_client: AsyncOpenAI | None = None
_FENCE_RE = re.compile(r"^\s*```[A-Za-z0-9_+-]*[ \t]*\n(.*?)\n?[ \t]*```\s*$", re.DOTALL)


def _get_client() -> AsyncOpenAI:
    global _llm_client
    if _llm_client is None:
        _llm_client = AsyncOpenAI(
            base_url=config.LLM_BASE_URL,
            api_key=config.LLM_API_KEY,
            timeout=60.0,
            max_retries=2,
        )
    return _llm_client


async def close_llm_client() -> None:
    global _llm_client
    if _llm_client is not None:
        await _llm_client.close()
        _llm_client = None


class LLMBillingError(RuntimeError):
    """Raised on authentication failure, exhausted credits, or quota errors."""


def _is_billing_error(err: APIStatusError) -> bool:
    if err.status_code in (401, 402):
        return True
    text = str(err).lower()
    return any(word in text for word in ("insufficient", "credit", "balance", "payment", "quota"))


def _strip_fence(text: str) -> str:
    match = _FENCE_RE.match(text)
    return match.group(1) if match else text


def _clean_code(code: str) -> str:
    code = _strip_fence(code.strip())
    lines = code.split("\n")
    if lines and lines[0].strip().lower() in ("python", "py"):
        lines = lines[1:]
    return "\n".join(lines).strip() + "\n"


def _extract_json(raw: str) -> str:
    text = _strip_fence(raw.strip())
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        return text
    return text[start : end + 1]


async def generate_strategy_code(user_text: str) -> dict | None:
    client = _get_client()
    try:
        response = await client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ],
            temperature=0.1,
        )
    except APIStatusError as exc:
        if _is_billing_error(exc):
            msg = f"LLM billing or API key error (HTTP {exc.status_code}, model={config.LLM_MODEL})"
            await alerter.critical(msg, key="llm_billing")
            raise LLMBillingError(msg) from exc
        await alerter.error(
            f"LLM API returned HTTP {exc.status_code}: {exc}",
            key=f"llm_http_{exc.status_code}",
        )
        return None
    except Exception as exc:
        logger.exception("LLM request failed")
        await alerter.error(
            f"LLM connection failure ({config.LLM_MODEL}): {type(exc).__name__}: {exc}",
            key=f"llm_conn_{type(exc).__name__}",
        )
        return None

    content = response.choices[0].message.content if response.choices else None
    if not content or not content.strip():
        await alerter.error(
            f"LLM ({config.LLM_MODEL}) returned an empty response",
            key="llm_empty",
        )
        return None

    raw_response = content.strip()
    try:
        parsed_data = json.loads(_extract_json(raw_response))
    except json.JSONDecodeError:
        logger.warning("LLM returned non-JSON response: %s", raw_response[:200])
        return {"non_strategy_reply": raw_response[:500]}

    if isinstance(parsed_data, dict) and isinstance(parsed_data.get("code"), str):
        parsed_data["code"] = _clean_code(parsed_data["code"])
    return parsed_data if isinstance(parsed_data, dict) else None
