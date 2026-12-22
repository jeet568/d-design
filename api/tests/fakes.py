"""Offline stand-ins for the Gemini model seam and Cloudflare image model."""

from __future__ import annotations

import base64
import io
import json as jsonlib
import re
from dataclasses import dataclass, field

import httpx
from PIL import Image

from benchtools import files
from engine.compose.document import Frame
from engine.studio.design import fallback


async def _no_sleep(_: float) -> None:
    return None


def _ok(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "content": {"parts": [{"text": content}]},
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 10},
            "modelVersion": "gemini-3.5-flash-lite",
        },
    )


def _text(user: str, name: str) -> str:
    for line in user.splitlines():
        if line.startswith(f"- {name}: "):
            return str(jsonlib.loads(line.split(": ", 1)[1]))
    return ""


def _names(user: str) -> list[str]:
    return [
        line.split(":")[0].strip("- ").strip()
        for line in user.splitlines()
        if line.startswith("- ") and ': "' in line
    ]


def _job(body: dict[str, object]) -> tuple[str, str]:
    sys_inst = body.get("systemInstruction")
    system = ""
    if isinstance(sys_inst, dict):
        parts = sys_inst.get("parts")
        if isinstance(parts, list):
            system = " ".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
    contents = body.get("contents")
    assert isinstance(contents, list)
    last_parts = contents[-1]["parts"] if isinstance(contents[-1], dict) else []
    user = str(last_parts[0].get("text", "")) if isinstance(last_parts, list) and last_parts else ""
    openings = (
        ("You are the art director", "direct"),
        ("You are the creative director", "improve"),
        ("You repair one slide", "repair"),
        ("You are the design director", "review"),
    )
    job = next((name for opening, name in openings if opening in system), "compose")
    return job, user


def _slide(user: str, *, off_canvas: bool = False) -> str:
    body = "".join(f'<p class="x" data-field="{n}">{_text(user, n)}</p>' for n in _names(user))
    boxes = ""
    if "chart of" in user or "<dd-chart" in user:
        boxes += '<dd-chart class="v"></dd-chart>'
    if " visual" in user and "dd-visual" in user:
        boxes += '<dd-visual class="v"></dd-visual>'
    if "has a picture" in user or "<dd-image" in user:
        boxes += '<dd-image aspect="3:2" class="i"></dd-image>'
    off = "left:1800px;top:500px;width:900px"
    where = off if off_canvas else "left:160px;top:160px;width:1200px"
    css = (
        f".c{{position:absolute;{where};display:grid;gap:var(--s-3)}}"
        ".x{font-size:var(--t-h2);color:var(--c-ink)}"
        ".v{width:900px;height:480px}.i{width:600px;height:400px}"
    )
    html = f'<section class="s"><div class="c">{body}{boxes}</div></section>'
    return f"```html\n{html}\n```\n```css\n{css}\n```"


@dataclass
class Studio:
    calls: list[str] = field(default_factory=list)
    broken: bool = False
    prompts: list[str] = field(default_factory=list)
    no_picture: bool = False

    async def post(self, url: str, *, json: object, headers: dict[str, str]) -> httpx.Response:
        del headers
        assert isinstance(json, dict)
        if "cloudflare.com" in url:
            self.calls.append("image")
            self.prompts.append(str(json.get("prompt", "")))
            if self.no_picture:
                return httpx.Response(200, json={"success": False, "result": None})
            return _picture()
        job, user = _job(json)
        self.calls.append(job)
        if job == "direct":
            ids = re.findall(r"^\[(s\d+)\]", user, re.M)
            plan = {
                "concept": "one bold idea",
                "slides": [
                    {
                        "id": i,
                        "hero": "headline",
                        "ground": "ground",
                        "image": n == 1,
                        "idea": "The headline huge on the left.",
                    }
                    for n, i in enumerate(ids)
                ],
            }
            return _ok(jsonlib.dumps(plan))
        if job == "review":
            ids = re.findall(r"s\d\d", user.split("Ids in order:")[-1])
            redo = [{"id": ids[1], "note": "make the headline the hero"}] if len(ids) > 1 else []
            scores = {
                k: 6 for k in ("consistency", "hierarchy", "detail", "readability", "innovation")
            }
            return _ok(jsonlib.dumps({"verdict": "close", "scores": scores, "redo": redo}))
        answer = _slide(user, off_canvas=self.broken)
        if job == "improve":
            answer = "```critique\n- bigger\n```\n" + answer
        return _ok(answer)


def _picture() -> httpx.Response:
    out = io.BytesIO()
    Image.new("RGB", (900, 600), (40, 90, 120)).save(out, "PNG")
    data = base64.b64encode(out.getvalue()).decode()
    return httpx.Response(200, json={"success": True, "result": {"image": data}})


def sample_frames(n: int = 99) -> tuple[list[Frame], dict[str, dict[str, str]]]:
    outline = files.load("pitch-devtools").outline
    assert outline is not None
    frames, fields = [], {}
    for plan in outline.slides[:n]:
        made = fallback(plan.model_copy(update={"chart": None, "visual": None}))
        frames.append(Frame(plan.id, made.html, made.css))
        fields[plan.id] = {f.name: f.text for f in plan.fields}
    return frames, fields
