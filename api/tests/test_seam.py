"""The Gemini model seam, offline: mocked responses, schema conversion,
grounding citations, token usage, retries, auth errors, and thinking config."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import httpx
from pydantic import BaseModel

from engine.llm.gemini import (
    GEMINI_URL,
    Seam,
    gemini_schema,
    parse_fenced,
)
from lib.result import Err, Ok
from tests.fakes import _no_sleep


class Thing(BaseModel):
    name: str
    count: int
    note: str | None = None


def _reply(
    text: str,
    *,
    finish: str = "STOP",
    prompt_tokens: int = 10,
    out_tokens: int = 20,
    thought_tokens: int = 0,
    grounding: dict[str, object] | None = None,
) -> httpx.Response:
    cand: dict[str, object] = {
        "content": {"parts": [{"text": text}]},
        "finishReason": finish,
    }
    if grounding is not None:
        cand["groundingMetadata"] = grounding
    return httpx.Response(
        200,
        json={
            "candidates": [cand],
            "usageMetadata": {
                "promptTokenCount": prompt_tokens,
                "candidatesTokenCount": out_tokens,
                "thoughtsTokenCount": thought_tokens,
            },
            "modelVersion": "gemini-3.5-flash-lite",
        },
    )


@dataclass
class StubTransport:
    responses: list[httpx.Response]
    urls: list[str] = field(default_factory=list)
    bodies: list[dict[str, object]] = field(default_factory=list)
    headers: list[dict[str, str]] = field(default_factory=list)

    async def post(self, url: str, *, json: object, headers: dict[str, str]) -> httpx.Response:
        assert isinstance(json, dict)
        self.urls.append(url)
        self.bodies.append(json)
        self.headers.append(headers)
        return self.responses.pop(0)


def test_valid_json_answer_and_usage() -> None:
    stub = StubTransport([_reply('{"name": "ok", "count": 2}', prompt_tokens=15, out_tokens=30)])
    seam = Seam(api_key="g-key", transport=stub, sleep=_no_sleep)
    got = asyncio.run(
        seam.complete_json(
            "interview", Thing, system="sys", user="usr", model="gemini-3.5-flash-lite"
        )
    )
    assert isinstance(got, Ok)
    assert got.value == Thing(name="ok", count=2)
    assert stub.urls[0] == GEMINI_URL.format(model="gemini-3.5-flash-lite")
    assert stub.headers[0]["x-goog-api-key"] == "g-key"
    entry = seam.ledger[-1]
    assert entry.provider == "google-gemini:gemini-3.5-flash-lite"
    assert (entry.input_tokens, entry.output_tokens) == (15, 30)
    assert entry.ok is True


def test_invalid_json_is_repaired_once() -> None:
    stub = StubTransport([_reply("not json"), _reply('{"name": "fixed", "count": 1}')])
    seam = Seam(api_key="g-key", transport=stub, sleep=_no_sleep)
    got = asyncio.run(
        seam.complete_json("interview", Thing, system="s", user="u", model="gemini-3.5-flash-lite")
    )
    assert isinstance(got, Ok)
    assert got.value.name == "fixed"
    assert len(stub.bodies) == 2


def test_repair_is_bounded() -> None:
    stub = StubTransport([_reply("bad"), _reply("still bad")])
    seam = Seam(api_key="g-key", transport=stub, sleep=_no_sleep)
    got = asyncio.run(
        seam.complete_json("interview", Thing, system="s", user="u", model="gemini-3.5-flash-lite")
    )
    assert isinstance(got, Err)
    assert got.error.kind == "repair_exhausted"
    assert len(stub.bodies) == 2


def test_max_tokens_truncation_fails_cleanly() -> None:
    stub = StubTransport([_reply('{"name": "cut', finish="MAX_TOKENS")])
    seam = Seam(api_key="g-key", transport=stub, sleep=_no_sleep)
    got = asyncio.run(
        seam.complete_json("interview", Thing, system="s", user="u", model="gemini-3.5-flash-lite")
    )
    assert isinstance(got, Err)
    assert got.error.kind == "truncated"


def test_transient_503_retries_then_succeeds() -> None:
    stub = StubTransport(
        [
            httpx.Response(503, json={"error": {"status": "UNAVAILABLE"}}),
            _reply('{"name":"ok","count":1}'),
        ]
    )
    seam = Seam(api_key="g-key", transport=stub, sleep=_no_sleep)
    got = asyncio.run(
        seam.complete_json("interview", Thing, system="s", user="u", model="gemini-3.5-flash-lite")
    )
    assert isinstance(got, Ok)
    assert len(stub.bodies) == 2


def test_429_returns_rate_limit_error() -> None:
    stub = StubTransport(
        [
            httpx.Response(
                429, json={"error": {"status": "RESOURCE_EXHAUSTED", "message": "quota"}}
            ),
            httpx.Response(
                429, json={"error": {"status": "RESOURCE_EXHAUSTED", "message": "quota"}}
            ),
            httpx.Response(
                429, json={"error": {"status": "RESOURCE_EXHAUSTED", "message": "quota"}}
            ),
        ]
    )
    seam = Seam(api_key="g-key", transport=stub, sleep=_no_sleep)
    got = asyncio.run(
        seam.complete_json("interview", Thing, system="s", user="u", model="gemini-3.5-flash-lite")
    )
    assert isinstance(got, Err)
    assert got.error.kind == "rate_limit"
    assert len(stub.bodies) == 3


def test_no_key_never_calls() -> None:
    stub = StubTransport([])
    seam = Seam(api_key="", transport=stub, sleep=_no_sleep)
    got = asyncio.run(
        seam.complete_json("interview", Thing, system="s", user="u", model="gemini-3.5-flash-lite")
    )
    assert isinstance(got, Err)
    assert got.error.kind == "no_key"
    assert stub.bodies == []


def test_auth_failure_returns_transport_error_without_retry() -> None:
    stub = StubTransport([httpx.Response(401, json={"error": {"status": "UNAUTHENTICATED"}})])
    seam = Seam(api_key="bad", transport=stub, sleep=_no_sleep)
    got = asyncio.run(
        seam.complete_json("interview", Thing, system="s", user="u", model="gemini-3.5-flash-lite")
    )
    assert isinstance(got, Err)
    assert got.error.kind == "transport"
    assert len(stub.bodies) == 1


def test_grounding_citations_preserve_only_returned_snippets() -> None:
    grounding = {
        "groundingChunks": [
            {"web": {"uri": "https://a.example", "title": "Source A"}},
            {"web": {"uri": "https://b.example", "title": "Source B"}},
        ],
        "groundingSupports": [
            {"segment": {"text": "Revenue grew 42% in 2025."}, "groundingChunkIndices": [0]}
        ],
    }
    stub = StubTransport([_reply("```json\n{}\n```", grounding=grounding)])
    seam = Seam(api_key="g-key", transport=stub, sleep=_no_sleep)
    got = asyncio.run(
        seam.complete_text(
            "research",
            lambda r: Ok(r.citations),
            system="s",
            user="u",
            model="gemini-3.5-flash-lite",
            tools=[{"googleSearch": {}}],
        )
    )
    assert isinstance(got, Ok)
    assert len(got.value) == 2
    assert got.value[0].url == "https://a.example"
    assert got.value[0].content == "Revenue grew 42% in 2025."
    # Missing snippet MUST stay empty so research.verify() never treats it as verified evidence.
    assert got.value[1].url == "https://b.example"
    assert got.value[1].content == ""


def test_vision_image_sent_as_inline_data() -> None:
    stub = StubTransport([_reply("```html\n<section/>\n```\n```css\n.s{}\n```")])
    seam = Seam(api_key="g-key", transport=stub, sleep=_no_sleep)
    got = asyncio.run(
        seam.complete_text(
            "improve",
            lambda r: parse_fenced(r.text, "html", "css"),
            system="s",
            user="u",
            model="gemini-3.5-flash-lite",
            images=("data:image/png;base64,AAAA",),
        )
    )
    assert isinstance(got, Ok)
    parts = stub.bodies[0]["contents"][0]["parts"]  # type: ignore[index]
    assert parts[1] == {"inlineData": {"mimeType": "image/png", "data": "AAAA"}}


def test_thinking_budget_and_schema_conversion() -> None:
    schema = gemini_schema(Thing.model_json_schema())
    assert isinstance(schema, dict)
    assert schema["type"] == "OBJECT"
    assert "additionalProperties" not in schema
    assert schema["properties"]["note"]["nullable"] is True

    stub = StubTransport([_reply('{"name":"a","count":1}'), _reply('{"name":"b","count":2}')])
    seam = Seam(
        api_key="g-key",
        transport=stub,
        sleep=_no_sleep,
        default_reasoning="low",
        default_reasoning_max_tokens=512,
    )
    asyncio.run(
        seam.complete_json("interview", Thing, system="s", user="u", model="gemini-3.5-flash-lite")
    )
    asyncio.run(
        seam.complete_json(
            "direction",
            Thing,
            system="s",
            user="u",
            model="gemini-3.5-flash-lite",
            reasoning="medium",
        )
    )
    assert stub.bodies[0]["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 512}  # type: ignore[index]
    assert stub.bodies[1]["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 512}  # type: ignore[index]


def test_budget_guard_refuses_when_spent_or_raising() -> None:
    stub = StubTransport([_reply('{"name":"a","count":1}')])
    seam = Seam(api_key="g-key", transport=stub, sleep=_no_sleep, allow=lambda: False)
    got = asyncio.run(
        seam.complete_json("interview", Thing, system="s", user="u", model="gemini-3.5-flash-lite")
    )
    assert isinstance(got, Err) and got.error.kind == "budget"
    assert stub.bodies == []

    def boom() -> bool:
        raise RuntimeError("boom")

    seam.allow = boom
    got2 = asyncio.run(
        seam.complete_json("interview", Thing, system="s", user="u", model="gemini-3.5-flash-lite")
    )
    assert isinstance(got2, Err) and got2.error.kind == "budget"
