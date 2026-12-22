"""MODEL picks one model for every text role; MODEL_<ROLE> still wins."""

from __future__ import annotations

from pathlib import Path

import pytest

import settings


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep tests independent of a developer's local repo-root ``.env``."""
    monkeypatch.setattr(settings, "REPO_ROOT", tmp_path)
    for name in (
        "MODEL",
        "MODEL_WRITING",
        "MODEL_DESIGN",
        "MODEL_CHEAP",
        "REASONING_EFFORT",
        "REASONING_MAX_TOKENS",
    ):
        monkeypatch.delenv(name, raising=False)


def test_model_sets_every_text_role(monkeypatch: pytest.MonkeyPatch) -> None:
    for role in ("WRITING", "DESIGN", "CHEAP"):
        monkeypatch.delenv(f"MODEL_{role}", raising=False)
    monkeypatch.setenv("MODEL", "openai/gpt-6")
    monkeypatch.setenv("MODEL_CHEAP", "openai/gpt-6-mini")
    loaded = settings.load()
    assert (loaded.model_writing, loaded.model_design, loaded.model_cheap) == (
        "openai/gpt-6",
        "openai/gpt-6",
        "openai/gpt-6-mini",
    )


def test_unset_model_keeps_the_pins(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "MODEL",
        "MODEL_WRITING",
        "MODEL_DESIGN",
        "MODEL_CHEAP",
        "REASONING_EFFORT",
        "REASONING_MAX_TOKENS",
    ):
        monkeypatch.delenv(name, raising=False)
    loaded = settings.load()
    assert loaded.model_writing == settings.Settings.model_writing
    assert loaded.model_cheap == settings.Settings.model_cheap


def test_reasoning_effort_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    assert settings.load().reasoning_effort is None
    monkeypatch.setenv("REASONING_EFFORT", "low")
    assert settings.load().reasoning_effort == "low"
    monkeypatch.setenv("REASONING_EFFORT", "invalid")
    with pytest.raises(ValueError, match="REASONING_EFFORT"):
        settings.load()


def test_reasoning_max_tokens_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    assert settings.load().reasoning_max_tokens is None
    monkeypatch.setenv("REASONING_MAX_TOKENS", "512")
    assert settings.load().reasoning_max_tokens == 512
    monkeypatch.setenv("REASONING_MAX_TOKENS", "0")
    with pytest.raises(ValueError, match="REASONING_MAX_TOKENS"):
        settings.load()
    monkeypatch.setenv("REASONING_MAX_TOKENS", "abc")
    with pytest.raises(ValueError, match="REASONING_MAX_TOKENS"):
        settings.load()
