"""The model seam — Google Gemini (official ``generateContent`` API) for all text,
vision, JSON, and search-grounded research calls, plus Cloudflare Workers AI
for ``@cf/*`` slide image generation.

Logging rule: the ledger records ids, sizes, timings and token counts. Never a
prompt, never an answer, never an API key.
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal, Protocol

import httpx
from pydantic import BaseModel, Field, ValidationError

from engine.models import LedgerEntry, Stage
from lib.result import Err, Ok, Result, err, ok

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
CLOUDFLARE_AI_URL = "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
_CF_ACCOUNT_ID = re.compile(r"^[A-Za-z0-9-]+$")
_MODEL_ID = re.compile(r"^[A-Za-z0-9._-]+$")
CLOUDFLARE_FLUX_STEPS = 4

# One corrective pass per call, then fail visibly.
MAX_REPAIRS = 1
IMAGE_VERSION = "image.v1"
MAX_IMAGE_B64 = 16_000_000  # ~12 MB decoded
# Transport retries for transient upstream errors (429 / 5xx) only.
MAX_TRANSPORT_RETRIES = 2
RETRYABLE = frozenset({429, 500, 502, 503, 504})

ReasoningEffort = Literal["minimal", "low", "medium", "high"]
FailKind = Literal["transport", "truncated", "refused", "rate_limit"]

_EFFORT_BUDGET: dict[ReasoningEffort, int] = {
    "minimal": 0,
    "low": 512,
    "medium": 2048,
    "high": 8192,
}


@dataclass(frozen=True)
class ModelError:
    """An expected model-call failure."""

    kind: Literal[
        "transport",
        "truncated",
        "refused",
        "rate_limit",
        "invalid",
        "repair_exhausted",
        "no_key",
        "budget",
    ]
    detail: str


@dataclass(frozen=True)
class Citation:
    """A citation returned by search grounding. ``content`` holds only verified
    supporting snippet text; empty string when the provider returned no snippet."""

    url: str
    title: str
    content: str


@dataclass(frozen=True)
class Reply:
    """What a model said: its text, plus any grounding citations."""

    text: str
    citations: tuple[Citation, ...] = ()
    images: tuple[str, ...] = ()


class Transport(Protocol):
    """The network boundary. ``httpx.AsyncClient`` satisfies it; tests stub it."""

    async def post(self, url: str, *, json: object, headers: dict[str, str]) -> httpx.Response: ...


# --- Gemini wire shapes. Parsed once, here, at entry. ------------------------


class _Part(BaseModel):
    text: str | None = None
    thought: bool = False


class _Content(BaseModel):
    parts: list[_Part] = Field(default_factory=list)


class _WebChunk(BaseModel):
    uri: str = ""
    title: str = ""


class _GroundingChunk(BaseModel):
    web: _WebChunk | None = None


class _Segment(BaseModel):
    text: str = ""


class _GroundingSupport(BaseModel):
    segment: _Segment | None = None
    groundingChunkIndices: list[int] = Field(default_factory=list)  # noqa: N815


class _GroundingMetadata(BaseModel):
    groundingChunks: list[_GroundingChunk] = Field(default_factory=list)  # noqa: N815
    groundingSupports: list[_GroundingSupport] = Field(default_factory=list)  # noqa: N815


class _Candidate(BaseModel):
    content: _Content = Field(default_factory=_Content)
    finishReason: str | None = None  # noqa: N815
    groundingMetadata: _GroundingMetadata | None = None  # noqa: N815


class _UsageMetadata(BaseModel):
    promptTokenCount: int = 0  # noqa: N815
    candidatesTokenCount: int = 0  # noqa: N815
    thoughtsTokenCount: int = 0  # noqa: N815
    cachedContentTokenCount: int = 0  # noqa: N815


class _GeminiResponse(BaseModel):
    candidates: list[_Candidate] = Field(default_factory=list)
    usageMetadata: _UsageMetadata = Field(default_factory=_UsageMetadata)  # noqa: N815
    modelVersion: str = ""  # noqa: N815


class _CloudflareResult(BaseModel):
    image: str = ""


class _CloudflareResponse(BaseModel):
    success: bool = False
    result: _CloudflareResult | None = None


# --- helpers -----------------------------------------------------------------


def _gateway_error(response: httpx.Response) -> str:
    """The API's own error status/code and short message. Never prompts or keys."""
    try:
        body = response.json()
    except (json.JSONDecodeError, ValueError):
        return ""
    error = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return ""
    code = error.get("status") or error.get("code") or ""
    msg = str(error.get("message", ""))[:120]
    return f"{code} {msg}".strip()


_GEMINI_TYPES = {
    "object": "OBJECT",
    "array": "ARRAY",
    "string": "STRING",
    "integer": "INTEGER",
    "number": "NUMBER",
    "boolean": "BOOLEAN",
}


def gemini_schema(schema: object, defs: dict[str, object] | None = None) -> object:
    """Convert a Pydantic JSON Schema into Gemini's ``responseSchema`` dialect.

    Resolves local ``$ref`` pointers, strips unsupported keys (``$defs``,
    ``$schema``, ``title``, ``additionalProperties``, ``default``), collapses
    nullable ``anyOf`` unions to ``nullable: true``, and maps types to uppercase.
    """
    if isinstance(schema, dict):
        root_defs = defs if defs is not None else {}
        if "$defs" in schema and isinstance(schema["$defs"], dict):
            root_defs = {**root_defs, **schema["$defs"]}
        if "$ref" in schema and isinstance(schema["$ref"], str):
            ref_name = schema["$ref"].rsplit("/", 1)[-1]
            target = root_defs.get(ref_name)
            if isinstance(target, dict):
                return gemini_schema(target, root_defs)
        if "anyOf" in schema and isinstance(schema["anyOf"], list):
            non_null = [
                item
                for item in schema["anyOf"]
                if not (isinstance(item, dict) and item.get("type") == "null")
            ]
            nullable = len(non_null) < len(schema["anyOf"])
            if len(non_null) == 1:
                resolved = gemini_schema(non_null[0], root_defs)
                if isinstance(resolved, dict) and nullable:
                    return {**resolved, "nullable": True}
                return resolved
        out: dict[str, object] = {}
        for key, value in schema.items():
            if key in ("$defs", "$schema", "title", "additionalProperties", "default"):
                continue
            if key == "type" and isinstance(value, str):
                out["type"] = _GEMINI_TYPES.get(value, value.upper())
            elif key == "properties" and isinstance(value, dict):
                out["properties"] = {k: gemini_schema(v, root_defs) for k, v in value.items()}
            elif key == "items":
                out["items"] = gemini_schema(value, root_defs)
            elif key in ("enum", "required", "description", "minItems", "maxItems", "nullable"):
                out[key] = value
        return out
    if isinstance(schema, list):
        return [gemini_schema(item, defs) for item in schema]
    return schema


def _data_url_part(url: str) -> dict[str, object] | None:
    """Convert a ``data:image/...;base64,...`` URL into a Gemini ``inlineData`` part."""
    if not url.startswith("data:image/"):
        return None
    head, sep, data = url.partition(",")
    if not sep or not head.endswith(";base64") or not data:
        return None
    mime = head[len("data:") : -len(";base64")]
    return {"inlineData": {"mimeType": mime, "data": data}}


def _citations_of(meta: _GroundingMetadata | None) -> tuple[Citation, ...]:
    """Extract grounding citations preserving only actual returned snippet text.

    Chunks with no supporting ``segment.text`` receive ``content=""`` so
    downstream verbatim quote checks never accept them as verified evidence.
    """
    if meta is None or not meta.groundingChunks:
        return ()
    snippets: dict[int, list[str]] = {}
    for sup in meta.groundingSupports:
        if sup.segment and sup.segment.text.strip():
            for idx in sup.groundingChunkIndices:
                snippets.setdefault(idx, []).append(sup.segment.text.strip())
    out: list[Citation] = []
    for idx, chunk in enumerate(meta.groundingChunks):
        if chunk.web is None or not chunk.web.uri:
            continue
        content = "\n".join(snippets.get(idx, []))
        out.append(Citation(url=chunk.web.uri, title=chunk.web.title, content=content))
    return tuple(out)


_FENCE = re.compile(r"```([a-zA-Z]*)[ \t]*\n(.*?)```", re.DOTALL)


def parse_fenced(text: str, *langs: str) -> Result[dict[str, str], str]:
    """Pull one fenced block per language out of a text answer."""
    found: dict[str, str] = {}
    for lang, body in _FENCE.findall(text):
        key = lang.lower()
        if key in langs and key not in found:
            found[key] = body.strip()
    missing = [lang for lang in langs if lang not in found]
    if missing:
        return err(f"answer has no fenced block for: {', '.join(missing)}")
    return ok(found)


TIMEOUT_S = 120.0


def _default_transport() -> Transport:
    return httpx.AsyncClient(timeout=TIMEOUT_S)


def _utcnow() -> datetime:
    return datetime.now(UTC)


@dataclass
class Seam:
    """The one model call site (Gemini for text/JSON/vision/search; Cloudflare for ``@cf/*``)."""

    api_key: str
    transport: Transport = field(default_factory=_default_transport)
    base_url: str = GEMINI_URL
    ledger: list[LedgerEntry] = field(default_factory=list)
    deck_id: str = ""
    now: Callable[[], datetime] = _utcnow
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    allow: Callable[[], bool] | None = None
    # Kept as an ignored compatibility field for callers passing mappings.
    providers: Mapping[str, str] = field(default_factory=dict)
    cloudflare_account_id: str = ""
    cloudflare_api_token: str = ""
    default_reasoning: ReasoningEffort | None = None
    default_reasoning_max_tokens: int | None = None

    @property
    def spent_usd(self) -> float:
        return sum(entry.cost_usd for entry in self.ledger)

    async def complete_json[T: BaseModel](
        self,
        stage: Stage,
        schema: type[T],
        *,
        system: str,
        user: str,
        model: str,
        prefix: str | None = None,
        prompt_version: str = "",
        max_tokens: int = 8000,
        reasoning: ReasoningEffort | None = None,
        slide_id: str | None = None,
        images: tuple[str, ...] = (),
    ) -> Result[T, ModelError]:
        """One call, validated against ``schema``, with one repair."""

        def parse(reply: Reply) -> Result[T, str]:
            try:
                return ok(schema.model_validate(json.loads(reply.text)))
            except (ValidationError, json.JSONDecodeError) as exc:
                return err(str(exc)[:2000])

        gen_extra: dict[str, object] = {
            "responseMimeType": "application/json",
            "responseSchema": gemini_schema(schema.model_json_schema()),
        }
        return await self._with_repair(
            stage,
            parse,
            system=system,
            user=user,
            model=model,
            prefix=prefix,
            prompt_version=prompt_version,
            max_tokens=max_tokens,
            reasoning=reasoning,
            slide_id=slide_id,
            gen_extra=gen_extra,
            tools=None,
            images=images,
        )

    async def complete_text[T](
        self,
        stage: Stage,
        parse: Callable[[Reply], Result[T, str]],
        *,
        system: str,
        user: str,
        model: str,
        prefix: str | None = None,
        prompt_version: str = "",
        max_tokens: int = 8000,
        reasoning: ReasoningEffort | None = None,
        slide_id: str | None = None,
        tools: list[dict[str, object]] | None = None,
        images: tuple[str, ...] = (),
    ) -> Result[T, ModelError]:
        """One call whose answer we parse ourselves, with one repair."""
        return await self._with_repair(
            stage,
            parse,
            images=images,
            system=system,
            user=user,
            model=model,
            prefix=prefix,
            prompt_version=prompt_version,
            max_tokens=max_tokens,
            reasoning=reasoning,
            slide_id=slide_id,
            gen_extra={},
            tools=tools,
        )

    async def _cloudflare_image(
        self,
        prompt: str,
        *,
        model: str,
        slide_id: str | None = None,
    ) -> Result[bytes, ModelError]:
        """One generated image from Cloudflare Workers AI (@cf/* models).

        Single attempt (no automatic retries), strict Base64 validation, and
        a 16 MB encoded cap. Never logs credentials.
        """
        account_id = self.cloudflare_account_id.strip()
        token = self.cloudflare_api_token.strip()
        if not account_id or not token:
            return err(
                ModelError(
                    "no_key",
                    "CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN are required for @cf/ models",
                )
            )
        if not _CF_ACCOUNT_ID.fullmatch(account_id):
            return err(ModelError("invalid", "invalid CLOUDFLARE_ACCOUNT_ID format"))
        refused = self._refused()
        if refused is not None:
            return err(refused)

        started = time.monotonic()
        entry = LedgerEntry(
            at=self.now(),
            deck_id=self.deck_id,
            stage="image",
            slide_id=slide_id,
            model=model,
            prompt_version=IMAGE_VERSION,
            attempt=1,
            provider="cloudflare-workers-ai",
        )
        self.ledger.append(entry)

        def fail(kind: Literal["transport", "invalid"], detail: str) -> Err[ModelError]:
            entry.ok = False
            entry.error_kind = kind
            entry.latency_ms = int((time.monotonic() - started) * 1000)
            return err(ModelError(kind, detail))

        url = CLOUDFLARE_AI_URL.format(account_id=account_id, model=model)
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        body: dict[str, object] = {"prompt": prompt, "steps": CLOUDFLARE_FLUX_STEPS}
        try:
            response = await self.transport.post(url, json=body, headers=headers)
        except httpx.HTTPError as exc:
            return fail("transport", f"image endpoint failed: {type(exc).__name__}")

        entry.http_status = response.status_code
        entry.latency_ms = int((time.monotonic() - started) * 1000)
        if response.status_code != 200:
            return fail("transport", f"image endpoint failed: HTTP {response.status_code}")

        try:
            data = _CloudflareResponse.model_validate(response.json())
        except (ValidationError, json.JSONDecodeError) as exc:
            entry.error_code = "shape"
            return fail("transport", f"unexpected image response shape: {type(exc).__name__}")

        if not data.success or data.result is None or not data.result.image:
            return fail("invalid", "no image in Cloudflare response")

        raw_b64 = data.result.image.strip()
        if raw_b64.startswith("data:image/"):
            head, _, raw_b64 = raw_b64.partition(",")
            if not head.endswith(";base64") or not raw_b64:
                return fail("invalid", "malformed image data URL in Cloudflare response")
        if len(raw_b64) > MAX_IMAGE_B64:
            return fail("invalid", "generated image exceeds size limit")
        try:
            decoded = base64.b64decode(raw_b64, validate=True)
        except ValueError:
            return fail("invalid", "malformed base64 image data in Cloudflare response")
        return ok(decoded)

    async def complete_image(
        self,
        prompt: str,
        *,
        model: str,
        aspect: str,
        slide_id: str | None = None,
    ) -> Result[bytes, ModelError]:
        """Generate one slide image via Cloudflare Workers AI (``@cf/*`` models only)."""
        del aspect
        if model.startswith("@cf/"):
            return await self._cloudflare_image(prompt, model=model, slide_id=slide_id)
        return err(
            ModelError("invalid", "only Cloudflare Workers AI @cf/* image models are supported")
        )

    def _thinking_budget(self, reasoning: ReasoningEffort | None) -> int | None:
        if self.default_reasoning_max_tokens is not None:
            return self.default_reasoning_max_tokens
        effort = reasoning if reasoning is not None else self.default_reasoning
        return _EFFORT_BUDGET[effort] if effort is not None else None

    async def _with_repair[T](
        self,
        stage: Stage,
        parse: Callable[[Reply], Result[T, str]],
        *,
        system: str,
        user: str,
        model: str,
        prefix: str | None,
        prompt_version: str,
        max_tokens: int,
        reasoning: ReasoningEffort | None,
        slide_id: str | None,
        gen_extra: dict[str, object],
        tools: list[dict[str, object]] | None,
        images: tuple[str, ...] = (),
    ) -> Result[T, ModelError]:
        if not self.api_key:
            return err(ModelError("no_key", "GEMINI_API_KEY is not set"))
        if not _MODEL_ID.fullmatch(model):
            return err(ModelError("invalid", f"invalid Gemini model id: {model}"))

        system_text = f"{prefix}\n\n{system}" if prefix else system
        user_parts: list[dict[str, object]] = [{"text": user}]
        for img_url in images:
            part = _data_url_part(img_url)
            if part is not None:
                user_parts.append(part)

        contents: list[dict[str, object]] = [{"role": "user", "parts": user_parts}]
        gen_config: dict[str, object] = {"maxOutputTokens": max_tokens, **gen_extra}
        budget = self._thinking_budget(reasoning)
        if budget is not None:
            gen_config["thinkingConfig"] = {"thinkingBudget": budget}

        body: dict[str, object] = {
            "systemInstruction": {"parts": [{"text": system_text}]},
            "contents": contents,
            "generationConfig": gen_config,
        }
        if tools:
            body["tools"] = tools

        url = self.base_url.format(model=model)
        problem = ""
        for attempt in range(1, MAX_REPAIRS + 2):
            refused = self._refused()
            if refused is not None:
                return err(refused)
            sent = await self._send(
                url,
                body,
                stage=stage,
                model=model,
                prompt_version=prompt_version,
                slide_id=slide_id,
                attempt=attempt,
            )
            if isinstance(sent, Err):
                return sent
            parsed = parse(sent.value)
            if isinstance(parsed, Ok):
                return parsed
            problem = parsed.error
            entry = self.ledger[-1]
            entry.ok = False
            entry.error_kind = "invalid"
            if attempt <= MAX_REPAIRS:
                contents = [
                    *contents,
                    {"role": "model", "parts": [{"text": sent.value.text}]},
                    {
                        "role": "user",
                        "parts": [
                            {
                                "text": (
                                    "Your previous answer did not pass validation:\n"
                                    f"{problem}\n\n"
                                    "Return a corrected complete answer only."
                                )
                            }
                        ],
                    },
                ]
                body = {**body, "contents": contents}
        return err(ModelError("repair_exhausted", problem))

    def _refused(self) -> ModelError | None:
        if self.allow is None:
            return None
        try:
            allowed = self.allow()
        except Exception as exc:
            return ModelError("budget", f"the budget check failed: {type(exc).__name__}")
        return None if allowed else ModelError("budget", "the deck's budget is spent")

    async def _send(
        self,
        url: str,
        body: dict[str, object],
        *,
        stage: Stage,
        model: str,
        prompt_version: str,
        slide_id: str | None,
        attempt: int,
    ) -> Result[Reply, ModelError]:
        """One HTTP exchange against Gemini, with bounded backoff, and its ledger entry."""
        started = time.monotonic()
        entry = LedgerEntry(
            at=self.now(),
            deck_id=self.deck_id,
            stage=stage,
            slide_id=slide_id,
            model=model,
            prompt_version=prompt_version,
            attempt=attempt,
            provider="google-gemini",
        )
        self.ledger.append(entry)

        def fail(kind: FailKind, detail: str) -> Err[ModelError]:
            entry.ok = False
            entry.error_kind = kind
            entry.latency_ms = int((time.monotonic() - started) * 1000)
            return err(ModelError(kind, detail))

        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
        response: httpx.Response | None = None
        last = "no attempt"
        for retry in range(MAX_TRANSPORT_RETRIES + 1):
            try:
                response = await self.transport.post(url, json=body, headers=headers)
            except httpx.HTTPError as exc:
                response = None
                last = type(exc).__name__
            else:
                if response.status_code not in RETRYABLE:
                    break
                last = f"HTTP {response.status_code}"
            if retry < MAX_TRANSPORT_RETRIES:
                await self.sleep(2.0 * (retry + 1))
        if response is not None:
            entry.http_status = response.status_code
            entry.error_code = _gateway_error(response)
        if response is None or response.status_code != 200:
            if response is not None and response.status_code == 429:
                return fail("rate_limit", f"Gemini rate limit reached: {entry.error_code}")
            status = last if response is None else f"HTTP {response.status_code}"
            return fail("transport", f"model endpoint failed: {status} {entry.error_code}")

        try:
            data = _GeminiResponse.model_validate(response.json())
        except (ValidationError, json.JSONDecodeError) as exc:
            entry.error_code = entry.error_code or "shape"
            return fail("transport", f"unexpected response shape: {type(exc).__name__}")

        usage = data.usageMetadata
        entry.input_tokens = usage.promptTokenCount
        entry.output_tokens = usage.candidatesTokenCount
        entry.reasoning_tokens = usage.thoughtsTokenCount
        entry.cached_tokens = usage.cachedContentTokenCount
        entry.latency_ms = int((time.monotonic() - started) * 1000)
        if data.modelVersion:
            entry.provider = f"google-gemini:{data.modelVersion}"

        if not data.candidates:
            return fail("refused", "no candidates returned")
        choice = data.candidates[0]
        if choice.finishReason == "MAX_TOKENS":
            return fail("truncated", "the answer hit max_tokens")
        if choice.finishReason in ("SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST"):
            return fail("refused", f"the model refused ({choice.finishReason})")

        text = "".join(p.text for p in choice.content.parts if p.text and not p.thought)
        if not text:
            entry.error_code = entry.error_code or f"empty:{choice.finishReason or ''}"
            return fail("transport", "the answer was empty")

        citations = _citations_of(choice.groundingMetadata)
        return ok(Reply(text, citations))
