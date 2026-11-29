"""Tests for scripts/bakeoff_scripts.py safety guards and offline execution ($0 spend)."""

from __future__ import annotations

import json
import pytest

from scripts.bakeoff_scripts import (
    _build_live_writer_client,
    build_parser,
    main as bakeoff_main,
    validate_bakeoff_out_dir,
)


def test_bakeoff_refuses_protected_and_non_empty_dirs(tmp_path):
    for bad in ("plans", "weekly-state", "adhoc-weekly-2026-W48"):
        with pytest.raises(ValueError, match="protected"):
            validate_bakeoff_out_dir(tmp_path / bad)

    existing = tmp_path / "nonempty"
    existing.mkdir()
    (existing / "keep.txt").write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty"):
        validate_bakeoff_out_dir(existing)


def test_bakeoff_offline_and_baseline_comparison(hermes_env, tmp_path):
    base_out = tmp_path / "bakeoff-base"
    assert (
        bakeoff_main(
            [
                "--out-dir",
                str(base_out),
                "--home",
                str(hermes_env),
                "--days",
                "28",
                "--min-strip-panels",
                "3",
            ]
        )
        == 0
    )

    out = tmp_path / "bakeoff-scratch"
    rc = bakeoff_main(
        [
            "--out-dir",
            str(out),
            "--home",
            str(hermes_env),
            "--days",
            "28",
            "--min-strip-panels",
            "3",
            "--baseline-plan-dir",
            str(base_out / "plan"),
        ]
    )
    assert rc == 0
    md = (out / "comparison.md").read_text(encoding="utf-8")
    assert "## Baseline (`baseline`)" in md
    assert "## Candidate (`offline`)" in md
    data = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    assert data["mode"] == "offline"
    assert data["baseline"]["mode"] == "baseline"
    usage = (data.get("llm_usage") or {}).get("writer") or {}
    assert (usage.get("calls") or 0) == 0


def test_bakeoff_live_client_does_not_default_to_localhost_api(monkeypatch):
    import sys
    from types import ModuleType

    from adapters.hermes.plugin_llm import PluginLLMClient
    from adapters.hermes.weekly_cli import StrictHostWriter

    class FakePluginLlm:
        def __init__(self, *, plugin_id: str = ""):
            self.plugin_id = plugin_id

        def complete(
            self,
            messages,
            *,
            provider=None,
            model=None,
            strict_route=False,
            reasoning_effort=None,
        ):
            raise AssertionError("not called in construction test")

    fake_mod = ModuleType("agent.plugin_llm")
    fake_mod.PluginLlm = FakePluginLlm  # type: ignore[attr-defined]
    fake_pkg = ModuleType("agent")
    fake_pkg.plugin_llm = fake_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "agent", fake_pkg)
    monkeypatch.setitem(sys.modules, "agent.plugin_llm", fake_mod)
    monkeypatch.delenv("HERMES_QA_BASE_URL", raising=False)
    args = build_parser().parse_args(
        [
            "--out-dir",
            "scratch-out",
            "--live-llm",
            "--writer-provider",
            "openai-codex",
            "--writer-model",
            "gpt-6.2-astra",
            "--writer-reasoning-effort",
            "high",
        ]
    )
    client = _build_live_writer_client(args)
    assert isinstance(client, PluginLLMClient)
    assert isinstance(client.llm, StrictHostWriter)
    assert client.llm.provider == "openai-codex"
    assert client.llm.model == "gpt-6.2-astra"
    assert client.llm.reasoning_effort == "high"


def test_bakeoff_defaults_to_meaning_wording_story_mode(tmp_path):
    from adapters.hermes.pipeline import PipelineConfig

    args = build_parser().parse_args(["--out-dir", "scratch-out"])
    assert args.wording == "meaning"
    cfg = PipelineConfig(data_dir=tmp_path, wording=args.wording)
    assert cfg.wording == "meaning"
