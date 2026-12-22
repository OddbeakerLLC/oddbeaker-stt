"""Personal-dictionary tests: parse/validate, replacement pass, hotword prompt,
and the /transcribe ``replacements`` contract."""

import io
import json

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from oddbeaker_stt.config import Settings
from oddbeaker_stt.dictionary import (
    apply_replacements,
    hotword_prompt,
    parse_dictionary,
)
from oddbeaker_stt.service import create_app


def _settings(**kw):
    return Settings(stt_backend="null", llm_backend="null", **kw)


# --- parse_dictionary -------------------------------------------------------


def test_parse_dictionary_accepts_json_string_and_list():
    raw = json.dumps([{"said": "bus agent", "meant": "BizAgent"}])
    entries = parse_dictionary(raw)
    assert entries == [{"said": "bus agent", "meant": "BizAgent"}]
    assert parse_dictionary([{"said": "a", "meant": "b"}]) == [
        {"said": "a", "meant": "b"}
    ]


def test_parse_dictionary_rejects_garbage_without_raising():
    assert parse_dictionary(None) == []
    assert parse_dictionary("") == []
    assert parse_dictionary("not json at all") == []
    assert parse_dictionary({"said": "x"}) == []
    assert parse_dictionary([None, 42, {}, {"said": "", "meant": "y"}]) == []


def test_parse_dictionary_dedupes_case_insensitive_said():
    entries = parse_dictionary(
        [{"said": "Bus Agent", "meant": "One"}, {"said": "bus agent", "meant": "Two"}]
    )
    assert len(entries) == 1
    assert entries[0]["meant"] == "One"


def test_parse_dictionary_drops_noop_pairs():
    assert parse_dictionary([{"said": "BizAgent", "meant": "bizagent"}]) == []


def test_parse_dictionary_caps_entries():
    raw = [{"said": f"w{i}", "meant": f"m{i}"} for i in range(2000)]
    assert len(parse_dictionary(raw)) == 500


# --- apply_replacements -------------------------------------------------------


def test_apply_replacements_basic_case_and_punctuation():
    entries = [{"said": "bus agent", "meant": "BizAgent"}]
    text, n = apply_replacements("Ask the Bus agent about it.", entries)
    assert text == "Ask the BizAgent about it."
    assert n == 1


def test_apply_replacements_longest_phrase_wins():
    entries = [
        {"said": "agent", "meant": "AGENT"},
        {"said": "business agent", "meant": "BizAgent"},
    ]
    text, n = apply_replacements("the business agent spoke", entries)
    assert text == "the BizAgent spoke"
    assert n == 1


def test_apply_replacements_respects_word_boundaries():
    entries = [{"said": "cat", "meant": "CAT"}]
    text, _ = apply_replacements("concatenate the cat", entries)
    assert text == "concatenate the CAT"


def test_apply_replacements_is_idempotent():
    entries = [{"said": "bus agent", "meant": "BizAgent"}]
    once, _ = apply_replacements("bus agent bus agent", entries)
    twice, n = apply_replacements(once, entries)
    assert twice == once
    assert n == 0


def test_apply_replacements_empty_inputs():
    assert apply_replacements("", [{"said": "a", "meant": "b"}]) == ("", 0)
    assert apply_replacements("hello", []) == ("hello", 0)


# --- hotword_prompt -----------------------------------------------------------


def test_hotword_prompt_joins_unique_meant_terms():
    prompt = hotword_prompt(
        [{"said": "bus agent", "meant": "BizAgent"},
         {"said": "biz agent", "meant": "BizAgent"},
         {"said": "odd beaker", "meant": "Oddbeaker"}]
    )
    assert prompt == "BizAgent, Oddbeaker"


def test_hotword_prompt_empty_without_entries():
    assert hotword_prompt([]) == ""


# --- /transcribe contract -------------------------------------------------------


def _wav_bytes(seconds=0.2, rate=16000):
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(rate * seconds), dtype=np.float32), rate, format="WAV")
    return buf.getvalue()


def test_transcribe_without_replacements_unchanged():
    client = TestClient(create_app(_settings()))
    r = client.post("/transcribe", files={"file": ("a.wav", _wav_bytes(), "audio/wav")})
    assert r.status_code == 200
    body = r.json()
    assert body["verbatim"] == "this is a null transcription"
    assert body["dictionary_applied"] == 0


def test_transcribe_applies_replacement_pass():
    client = TestClient(create_app(_settings()))
    replacements = json.dumps([{"said": "this is", "meant": "BizAgent"}])
    r = client.post(
        "/transcribe",
        files={"file": ("a.wav", _wav_bytes(), "audio/wav")},
        data={"replacements": replacements},
    )
    assert r.status_code == 200
    body = r.json()
    assert "BizAgent" in body["verbatim"]
    assert "this is" not in body["verbatim"]
    assert body["dictionary_applied"] >= 1


def test_transcribe_invalid_replacements_field_is_ignored():
    client = TestClient(create_app(_settings()))
    r = client.post(
        "/transcribe",
        files={"file": ("a.wav", _wav_bytes(), "audio/wav")},
        data={"replacements": "not json"},
    )
    assert r.status_code == 200
    assert r.json()["verbatim"] == "this is a null transcription"