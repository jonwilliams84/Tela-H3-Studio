"""Localized presentation messages for native dialogs and the startup console."""
from functools import lru_cache
import json
from pathlib import Path

LOCALES = Path(__file__).resolve().parent / "static" / "locales"


def request_language(accept_language: str) -> str:
    """English-only build: every request resolves to English."""
    return "en"


@lru_cache(maxsize=8)
def _dictionary(locale: str) -> dict:
    return json.loads((LOCALES / f"{locale}.json").read_text(encoding="utf-8"))


def message(key: str, locale: str = "en") -> str:
    locale = locale if locale in ("zh-CN", "zh-TW", "en") else "en"
    return _dictionary(locale).get(key, key)
