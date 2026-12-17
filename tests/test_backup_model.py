from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from displacement.triage_and_enrich import BackupModel, GeminiTriage, ProvenanceError
from tests.conftest import load_json
from tests.test_triage_enrich import _gemini, _noop

GOOD = load_json("gemini_triage.json")
THREAD = GOOD["verbatim_quote"]


def _backup(content: str, seen: list[httpx.Request], status: int = 200) -> BackupModel:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(status, json={"choices": [{"message": {"content": content}}]})

    return BackupModel(
        api_key="secret",
        base_url="https://llm.example/v1/",
        model="deepseek/test",
        transport=httpx.MockTransport(handler),
    )


def _ask(gemini: GeminiTriage):
    return asyncio.run(gemini.triage(THREAD, "acme-corp.example"))


def test_backup_is_not_called_while_gemini_works():
    seen: list[httpx.Request] = []
    gemini, _ = _gemini([GOOD])
    gemini.backup = _backup(json.dumps(GOOD), seen)
    assert _ask(gemini)[1] == "gemini-4-hydrogen"
    assert seen == []


def test_backup_takes_over_and_spent_quota_is_remembered():
    seen: list[httpx.Request] = []
    gemini, interactions = _gemini([RuntimeError("429 quota")] * 4, sleeper=_noop)
    gemini.backup = _backup(f"```json\n{json.dumps(GOOD)}\n```", seen)
    for _ in range(2):
        result, model = _ask(gemini)
        assert (model, result.severity) == ("deepseek/test", 5)
    assert len(interactions.calls) == 4
    assert str(seen[0].url) == "https://llm.example/v1/chat/completions"
    assert seen[0].headers["authorization"] == "Bearer secret"


def test_backup_works_without_a_gemini_key():
    gemini = GeminiTriage(api_key=None, backup=_backup(json.dumps(GOOD), []))
    assert gemini.ready()
    assert _ask(gemini)[1] == "deepseek/test"


def test_backup_quotes_are_checked_too():
    invented = json.dumps({**GOOD, "verbatim_quote": "We are leaving Datadog."})
    with pytest.raises(ProvenanceError):
        _ask(GeminiTriage(api_key=None, backup=_backup(invented, [])))


def test_rejected_backup_key_raises():
    with pytest.raises(httpx.HTTPStatusError):
        _ask(GeminiTriage(api_key=None, backup=_backup("", [], status=401)))
