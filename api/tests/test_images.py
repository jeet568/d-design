"""Slide imagery, offline: Cloudflare Workers AI @cf/* decoding, error handling,
and Gemini text separation."""

from __future__ import annotations

import asyncio
import base64
import io
from pathlib import Path

import httpx
from PIL import Image

from engine import Seam
from engine.components import images
from engine.design.sampler import look_for
from engine.design.theme import build
from engine.llm.gemini import GEMINI_URL, MAX_IMAGE_B64
from engine.studio import build as studio
from lib.result import Err, Ok
from tests.fakes import Studio, _no_sleep
from tests.test_studio import _story


def test_a_failed_image_leaves_no_empty_slot(tmp_path: Path) -> None:
    theme = build(look_for("img-test", words="a pitch", language="editorial"))
    transport = Studio(no_picture=True)
    built = asyncio.run(
        studio.build(
            Seam(
                api_key="g-key",
                transport=transport,
                sleep=_no_sleep,
                cloudflare_account_id="acct-123",
                cloudflare_api_token="cf-tok",
            ),
            _story(3),
            theme,
            model="gemini-3.5-flash-lite",
            title="A pitch",
            work_file=str(tmp_path / "qa.html"),
            shots_dir=str(tmp_path),
            budget_usd=1.0,
            image_model="@cf/black-forest-labs/flux-1-schnell",
        )
    )
    assert transport.calls.count("image") == 1
    assert all("<img" not in s.html for s in built.slides)
    assert all(s.qa.status == "passed" for s in built.slides)


def test_treat_refuses_what_is_not_an_image() -> None:
    assert images.treat(b"not an image", "3:2").__class__.__name__ == "Err"
    gif = io.BytesIO()
    Image.new("RGB", (10, 10)).save(gif, "GIF")
    assert images.treat(gif.getvalue(), "3:2").__class__.__name__ == "Err"


def test_strip_keeps_bytes_out_of_prompts() -> None:
    html = '<dd-image aspect="1:1"></dd-image>'
    filled = images.fill(html, images.data_url(b"abc"))
    assert "<img" in filled
    assert images.strip(filled) == html
    assert images.fill(html, "https://evil.example/x.png") == html


class _StubTransport:
    def __init__(self, responses: list[httpx.Response]) -> None:
        self.responses = list(responses)
        self.requests: list[tuple[str, object, dict[str, str]]] = []

    async def post(self, url: str, *, json: object, headers: dict[str, str]) -> httpx.Response:
        self.requests.append((url, json, headers))
        return self.responses.pop(0)


def _png_b64() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (10, 20, 30)).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def test_cloudflare_image_decodes_raw_base64_and_records_provider() -> None:
    model = "@cf/black-forest-labs/flux-1-schnell"
    stub = _StubTransport(
        [httpx.Response(200, json={"success": True, "result": {"image": _png_b64()}})]
    )
    seam = Seam(
        api_key="g-key",
        transport=stub,
        sleep=_no_sleep,
        cloudflare_account_id="acct-123",
        cloudflare_api_token="cf-tok",
    )
    got = asyncio.run(seam.complete_image("a red square", model=model, aspect="1:1", slide_id="s1"))
    assert isinstance(got, Ok)
    assert isinstance(images.treat(got.value, "1:1"), Ok)
    assert len(stub.requests) == 1
    url, body, headers = stub.requests[0]
    assert url == f"https://api.cloudflare.com/client/v4/accounts/acct-123/ai/run/{model}"
    assert headers["Authorization"] == "Bearer cf-tok"
    assert body == {"prompt": "a red square", "steps": 4}
    assert seam.ledger[-1].provider == "cloudflare-workers-ai"
    assert seam.ledger[-1].model == model
    assert seam.ledger[-1].ok is True


def test_cloudflare_image_missing_credentials_returns_no_key() -> None:
    stub = _StubTransport([])
    seam = Seam(api_key="g-key", transport=stub, sleep=_no_sleep)
    got = asyncio.run(
        seam.complete_image("p", model="@cf/black-forest-labs/flux-1-schnell", aspect="1:1")
    )
    assert isinstance(got, Err)
    assert got.error.kind == "no_key"
    assert stub.requests == []


def test_cloudflare_image_http_error_does_not_retry() -> None:
    stub = _StubTransport([httpx.Response(500, json={"success": False})])
    seam = Seam(
        api_key="g-key",
        transport=stub,
        sleep=_no_sleep,
        cloudflare_account_id="acct-123",
        cloudflare_api_token="cf-tok",
    )
    got = asyncio.run(
        seam.complete_image("p", model="@cf/black-forest-labs/flux-1-schnell", aspect="1:1")
    )
    assert isinstance(got, Err)
    assert got.error.kind == "transport"
    assert len(stub.requests) == 1
    assert seam.ledger[-1].ok is False
    assert seam.ledger[-1].provider == "cloudflare-workers-ai"


def test_cloudflare_image_rejects_bad_payloads() -> None:
    bad_cases = [
        (httpx.Response(200, content=b"not json"), "transport"),
        (httpx.Response(200, json={"success": False, "result": {"image": "AA=="}}), "invalid"),
        (httpx.Response(200, json={"success": True, "result": {"image": "!!!bad!!!"}}), "invalid"),
        (
            httpx.Response(
                200, json={"success": True, "result": {"image": "A" * (MAX_IMAGE_B64 + 1)}}
            ),
            "invalid",
        ),
    ]
    for resp, want_kind in bad_cases:
        stub = _StubTransport([resp])
        seam = Seam(
            api_key="g-key",
            transport=stub,
            sleep=_no_sleep,
            cloudflare_account_id="acct-123",
            cloudflare_api_token="cf-tok",
        )
        got = asyncio.run(
            seam.complete_image("p", model="@cf/black-forest-labs/flux-1-schnell", aspect="1:1")
        )
        assert isinstance(got, Err)
        assert got.error.kind == want_kind
        assert seam.ledger[-1].ok is False


def test_non_cf_image_rejected_and_text_uses_gemini() -> None:
    stub = _StubTransport(
        [httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "hello"}]}}]})]
    )
    seam = Seam(
        api_key="g-key",
        transport=stub,
        sleep=_no_sleep,
        cloudflare_account_id="acct-123",
        cloudflare_api_token="cf-tok",
    )
    img = asyncio.run(seam.complete_image("p", model="non-cf-model", aspect="1:1"))
    assert isinstance(img, Err)
    assert img.error.kind == "invalid"
    txt = asyncio.run(
        seam.complete_text(
            "interview", lambda r: Ok(r.text), system="s", user="u", model="gemini-3.5-flash-lite"
        )
    )
    assert isinstance(txt, Ok)
    assert stub.requests[0][0] == GEMINI_URL.format(model="gemini-3.5-flash-lite")
    assert stub.requests[0][2]["x-goog-api-key"] == "g-key"
