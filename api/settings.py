"""The only module that reads the environment (docs/v4/engine.md -> Layout).

Everything under ``engine`` takes what it needs as arguments. Model ids are
pinned here: a change is a config change, and it re-runs the bench
(docs/v4/spec.md -> Risks, "Model drift").
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ReasoningEffort = Literal["minimal", "low", "medium", "high"]
_REASONING_EFFORTS: dict[str, ReasoningEffort] = {
    "minimal": "minimal",
    "low": "low",
    "medium": "medium",
    "high": "high",
}

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Read ``KEY=value`` lines into the environment, never overriding it.

    ponytail: eight lines instead of a dotenv dependency. Ceiling: no quoting
    or interpolation. Upgrade path: python-dotenv, with a ledger row.
    """
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and key and not key.startswith("#"):
            os.environ.setdefault(key, value.strip().strip("\"'"))


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    # Gemini model ids for all three text roles.
    model_writing: str = "gemini-3.5-flash-lite"
    model_design: str = "gemini-3.5-flash-lite"
    model_cheap: str = "gemini-3.5-flash-lite"
    # Slide images via Cloudflare Workers AI (@cf/*); "" turns images off.
    model_image: str = "@cf/black-forest-labs/flux-1-schnell"
    cloudflare_account_id: str = ""
    cloudflare_api_token: str = ""
    reasoning_effort: ReasoningEffort | None = None
    reasoning_max_tokens: int | None = None
    deck_budget_usd: float = 5.0
    daily_cap_usd: float = 3.0  # per user per UTC day; not a credit system (2026-10-08)
    auth_url: str = ""  # BETTER_AUTH_URL: the web app; its JWKS and the JWT issuer
    auth_disabled: bool = False  # AUTH_DISABLED=1: a laptop run with no accounts
    data_dir: Path = REPO_ROOT / "data"  # the file store (store/files.py); gitignored
    # Neon `app` (pooled); set = the SQL store (store/tenant.py -> open_store).
    database_url: str = ""

    @property
    def providers(self) -> dict[str, str]:
        """Kept empty for backward compatibility (single Gemini text provider)."""
        return {}


def _model(role: str, pinned: str) -> str:
    """MODEL_<ROLE> if set, else MODEL (one model for every text role), else the pin."""
    return os.environ.get(f"MODEL_{role}") or os.environ.get("MODEL") or pinned


def _reasoning_max_tokens() -> int | None:
    """Optional REASONING_MAX_TOKENS hard cap; empty/unset leaves effort mode alone."""
    raw = os.environ.get("REASONING_MAX_TOKENS", "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid REASONING_MAX_TOKENS={raw!r}; expected positive integer"
        ) from exc
    if value < 1:
        raise ValueError(f"Invalid REASONING_MAX_TOKENS={raw!r}; expected positive integer")
    return value


def _reasoning_effort() -> ReasoningEffort | None:
    """Optional REASONING_EFFORT env var; empty/unset leaves per-call defaults alone."""
    raw = os.environ.get("REASONING_EFFORT", "").strip().lower()
    if not raw:
        return None
    if raw not in _REASONING_EFFORTS:
        raise ValueError(
            f"Invalid REASONING_EFFORT={raw!r}; expected one of: minimal, low, medium, high"
        )
    return _REASONING_EFFORTS[raw]


def load() -> Settings:
    _load_dotenv(REPO_ROOT / ".env")
    return Settings(
        gemini_api_key=os.environ.get("GEMINI_API_KEY", ""),
        model_writing=_model("WRITING", Settings.model_writing),
        model_design=_model("DESIGN", Settings.model_design),
        model_cheap=_model("CHEAP", Settings.model_cheap),
        model_image=os.environ.get("MODEL_IMAGE", Settings.model_image),
        cloudflare_account_id=os.environ.get("CLOUDFLARE_ACCOUNT_ID", ""),
        cloudflare_api_token=os.environ.get("CLOUDFLARE_API_TOKEN", ""),
        reasoning_effort=_reasoning_effort(),
        reasoning_max_tokens=_reasoning_max_tokens(),
        daily_cap_usd=float(os.environ.get("DAILY_CAP_USD", str(Settings.daily_cap_usd))),
        auth_url=os.environ.get("BETTER_AUTH_URL", "").rstrip("/"),
        auth_disabled=os.environ.get("AUTH_DISABLED", "") == "1",
        data_dir=Path(os.environ.get("DATA_DIR", str(Settings.data_dir))),
        database_url=os.environ.get("APP_DATABASE_URL", ""),
    )
