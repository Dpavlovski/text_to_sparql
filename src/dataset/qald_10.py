import json
from pathlib import Path
from typing import Any

from loguru import logger

from src.config.settings import settings


def get_question_string(question_list: list[dict], target_lang: str) -> str | None:
    """The question text in `target_lang`, matched by its language tag only (no positional guessing)."""
    for entry in question_list:
        if entry.get("language") == target_lang and entry.get("string", "").strip():
            return entry["string"].strip()
    return None


def load_qald_raw(path: str | Path | None = None) -> list[dict[str, Any]]:
    file_path = settings.resolve_path(path or settings.qald_json_path)
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f).get("questions", [])


def load_qald_json(lang: str = "en", path: str | Path | None = None) -> list[dict[str, Any]]:
    """
    QALD questions for one language, each with its gold id, query and answers.

    Questions without a translation in `lang` are skipped and counted, never replaced by the
    English text: a silent fallback would mix languages inside a "per-language" score.
    """
    rows, missing = [], []
    for q in load_qald_raw(path):
        text = get_question_string(q["question"], lang)
        if text is None:
            missing.append(q["id"])
            continue
        rows.append({
            "id": str(q["id"]),
            "question": text,
            "language": lang,
            "ground_truth_sparql": q.get("query", {}).get("sparql"),
            "answers": q.get("answers", []),
        })

    if missing:
        logger.warning(f"{len(missing)} questions have no '{lang}' translation and are excluded: {missing}")
    logger.info(f"Loaded {len(rows)} questions for language '{lang}'")
    return rows
