"""Tests for scripts/bakeoff_scripts.py safety guards and offline execution ($0 spend)."""

from __future__ import annotations

import json
import pytest

from scripts.bakeoff_scripts import main as bakeoff_main, validate_bakeoff_out_dir


def test_bakeoff_refuses_protected_and_non_empty_dirs(tmp_path):
    for bad in ("plans", "weekly-state", "adhoc-weekly-2026-W48"):
        with pytest.raises(ValueError, match="protected"):
            validate_bakeoff_out_dir(tmp_path / bad)

    existing = tmp_path / "nonempty"
    existing.mkdir()
    (existing / "keep.txt").write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty"):
        validate_bakeoff_out_dir(existing)


def test_bakeoff_offline_runs_with_zero_llm_calls(hermes_env, tmp_path):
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
        ]
    )
    assert rc == 0
    assert (out / "comparison.md").is_file()
    data = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    assert data["mode"] == "offline"
    usage = (data.get("llm_usage") or {}).get("writer") or {}
    assert (usage.get("calls") or 0) == 0
