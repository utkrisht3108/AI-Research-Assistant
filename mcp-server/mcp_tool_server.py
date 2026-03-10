from __future__ import annotations

from typing import Any, Dict

from deep_translator import GoogleTranslator
from fastmcp import FastMCP

mcp = FastMCP("Translation Tools (FastMCP)")

SUPPORTED_LANGUAGES = {
    "en": "english",
    "es": "spanish",
    "fr": "french",
    "it": "italian",
}

@mcp.tool
def detect_language(text: str) -> Dict[str, Any]:
    """
    Detect the language of the given text.
    Returns the detected language code and whether it is supported.
    """
    detected = GoogleTranslator(source="auto", target="en").detect(text)
    code = str(detected).lower()[:2] if detected else "en"

    if code in SUPPORTED_LANGUAGES:
        return {
            "language_code": code,
            "language_name": SUPPORTED_LANGUAGES[code],
            "supported": True,
        }
    return {
        "language_code": code,
        "language_name": code,
        "supported": False,
        "error": f"Language '{code}' is not supported. Supported languages: {', '.join(SUPPORTED_LANGUAGES.values())}.",
    }


@mcp.tool
def translate_text(text: str, source_lang: str, target_lang: str) -> Dict[str, Any]:
    """
    Translate text between supported languages (en, es, fr, it).
    Returns the translated text along with source and target language info.
    """
    source_lang = source_lang.strip().lower()[:2]
    target_lang = target_lang.strip().lower()[:2]

    if source_lang not in SUPPORTED_LANGUAGES:
        return {"error": f"Unsupported source language: {source_lang}"}
    if target_lang not in SUPPORTED_LANGUAGES:
        return {"error": f"Unsupported target language: {target_lang}"}

    if source_lang == target_lang:
        return {
            "translated_text": text,
            "source_lang": source_lang,
            "target_lang": target_lang,
        }

    translated = GoogleTranslator(
        source=SUPPORTED_LANGUAGES[source_lang],
        target=SUPPORTED_LANGUAGES[target_lang],
    ).translate(text)

    return {
        "translated_text": translated,
        "source_lang": source_lang,
        "target_lang": target_lang,
    }


if __name__ == "__main__":
    mcp.run(transport="http", host="0.0.0.0", port=9000)

