"""Personal dictionary: user-learned word corrections for transcription.

The console learns ``{said, meant}`` pairs when the user edits STT output
(e.g. whisper wrote "bus agent", the user corrected it to "BizAgent").
Pairs reach the transcriber two ways:

- **hotword prompt** — the ``meant`` terms bias whisper via ``initial_prompt``
  (soft hint; helps the model prefer in-vocabulary spellings).
- **replacement pass** — deterministic, case-insensitive whole-phrase
  replacement of ``said`` with ``meant`` applied to the transcript (hard
  guarantee that a learned correction sticks).

Everything here is pure string handling: no backend imports, fully unit
testable.
"""

from __future__ import annotations

import json
import re
from typing import Iterable

# Hard caps so a runaway client cannot balloon the prompt or the work.
MAX_ENTRIES = 500
MAX_TERM_CHARS = 120
MAX_PROMPT_TERMS = 32
MAX_PROMPT_CHARS = 600


def _clean_term(value) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.split()).strip()[:MAX_TERM_CHARS]


def parse_dictionary(raw) -> list[dict]:
    """Parse + validate a dictionary payload into ``[{said, meant}]``.

    Accepts a JSON string, an iterable of mappings, or ``None``. Invalid
    entries are skipped (never raise): a bad entry must not break
    transcription. Deduplicates on case-insensitive ``said`` (first wins).
    """
    if raw is None or raw == "":
        return []
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", "replace")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (ValueError, TypeError):
            return []
    if not isinstance(raw, (list, tuple)):
        return []

    entries: list[dict] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        said = _clean_term(item.get("said"))
        meant = _clean_term(item.get("meant"))
        if not said or not meant:
            continue
        if said.casefold() == meant.casefold():
            continue  # a no-op "correction" would only churn the text
        key = said.casefold()
        if key in seen:
            continue
        seen.add(key)
        entries.append({"said": said, "meant": meant})
        if len(entries) >= MAX_ENTRIES:
            break
    return entries


def apply_replacements(text: str, entries: Iterable[dict]) -> tuple[str, int]:
    """Replace every ``said`` phrase with ``meant`` (case-insensitive, whole-word).

    Longest ``said`` first so "business agent" wins over "agent"-style
    fragments. Returns ``(new_text, replacements_made)``. Applying twice is
    idempotent: once ``said`` is gone it cannot match again.
    """
    text = text or ""
    made = 0
    for entry in sorted(entries, key=lambda e: len(e.get("said", "")), reverse=True):
        said = entry.get("said", "")
        meant = entry.get("meant", "")
        if not said or not meant:
            continue
        pattern = re.compile(r"(?<!\w)" + re.escape(said) + r"(?!\w)", re.IGNORECASE)
        text, n = pattern.subn(meant, text)
        made += n
    return text, made


def hotword_prompt(entries: Iterable[dict], base: str | None = None) -> str:
    """Build a whisper ``initial_prompt`` biasing the model toward dictionary terms.

    Unique ``meant`` terms only (the correct spellings are what whisper needs
    to hear), capped so the prompt stays a hint rather than a context hog.
    """
    terms: list[str] = []
    seen: set[str] = set()
    for entry in entries:
        meant = entry.get("meant", "")
        if not meant:
            continue
        key = meant.casefold()
        if key in seen:
            continue
        seen.add(key)
        terms.append(meant)
        if len(terms) >= MAX_PROMPT_TERMS:
            break
    if not terms:
        return base or ""
    prompt = ", ".join(terms)
    if base:
        prompt = f"{base.rstrip('. ')} {prompt}" if base.strip() else prompt
    return prompt[:MAX_PROMPT_CHARS]