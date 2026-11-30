"""CLI strict writer route flags for ``hermes reel plan`` and ``hermes reel render``."""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from adapters.hermes.reel_cli import reel_command, register_cli
from adapters.hermes.render_cli import kit_command
from adapters.hermes.weekly_cli import StrictHostWriter


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    register_cli(parser)
    return parser


def _make_llm(recorded: list[dict], *, strict_compatible: bool = True):
    if strict_compatible:

        def complete(
            messages,
            *,
            provider=None,
            model=None,
            temperature=None,
            max_tokens=None,
            timeout=None,
            agent_id=None,
            profile=None,
            purpose=None,
            task=None,
            strict_route=False,
            reasoning_effort=None,
        ):
            recorded.append({
                "provider": provider,
                "model": model,
                "strict_route": strict_route,
                "reasoning_effort": reasoning_effort,
                "timeout": timeout,
            })
            return SimpleNamespace(text="{}", usage=None)

    else:

        def complete(messages, *, max_tokens=None, timeout=None):
            recorded.append({
                "provider": None,
                "model": None,
                "strict_route": False,
                "reasoning_effort": None,
                "timeout": timeout,
            })
            return SimpleNamespace(text="{}", usage=None)

    return SimpleNamespace(complete=complete)


def _setup_cleared_render_plan(tmp_path):
    plan_dir = tmp_path / "plan"
    assets_dir = tmp_path / "assets"
    plan_dir.mkdir()
    sheet = tmp_path / "kensei.png"
    Image.new("RGB", (64, 64), "blue").save(sheet)

    parser = _build_parser()
    assert kit_command(
        parser.parse_args(["kit", "add", "kensei", "--name", "Kensei", "--style", "anime",
                           "--sheet", str(sheet), "--assets-dir", str(assets_dir)]),
        lambda: assets_dir,
    ) == 0
    assert kit_command(
        parser.parse_args(["kit", "approve", "kensei", "--style", "anime", "--yes", "--assets-dir", str(assets_dir)]),
        lambda: assets_dir,
    ) == 0

    ir = {
        "logline": "Tight pin",
        "panels": [
            {
                "id": "p1",
                "shot": "wide",
                "cast": ["Kensei"],
                "caption": "Step one.",
                "lines": [],
                "pose": "standing",
                "expression": "calm",
                "setting": "desk",
            }
        ],
    }
    (plan_dir / "script-ir-1.json").write_text(json.dumps(ir), encoding="utf-8")
    return plan_dir, assets_dir


def test_plan_pins_strict_writer_route(monkeypatch, tmp_path):
    from adapters.hermes import pipeline as pipeline_mod

    recorded: list[dict] = []
    seen_writers = []

    def fake_run_pipeline(config):
        seen_writers.append(config.writer_llm)
        config.writer_llm.complete_json(prompt="Write beat", payload={"ok": True}, stage="story")
        return SimpleNamespace(episodes=[], ir=None, problems=[], cast_diagnostics=[])

    monkeypatch.setattr(pipeline_mod, "run_pipeline", fake_run_pipeline)
    ctx = SimpleNamespace(llm=_make_llm(recorded))
    args = _build_parser().parse_args([
        "plan",
        "--dry-run",
        "--data-dir",
        str(tmp_path / "out"),
        "--writer-provider",
        "openai-codex",
        "--writer-model",
        "gpt-6.2-astra",
        "--writer-reasoning-effort",
        "high",
    ])
    assert reel_command(args, ctx=ctx) == 0
    assert len(seen_writers) == 1
    assert isinstance(seen_writers[0].llm, StrictHostWriter)
    assert recorded == [{
        "provider": "openai-codex",
        "model": "gpt-6.2-astra",
        "strict_route": True,
        "reasoning_effort": "high",
        "timeout": 30.0,
    }]


@pytest.mark.parametrize(
    "extra_argv",
    [
        ["--writer-provider", "openai-codex"],
        ["--writer-model", "gpt-6.2-astra"],
        ["--writer-reasoning-effort", "high"],
        ["--writer-provider", "openai-codex", "--writer-model", "gpt-6.2-astra", "--writer-reasoning-effort", "xhigh"],
        ["--writer-provider", "openai-codex", "--writer-model", "gpt-6.2-astra"],
    ],
)
def test_plan_rejects_incomplete_or_unqualified_writer_flags(monkeypatch, tmp_path, capsys, extra_argv):
    from adapters.hermes import pipeline as pipeline_mod

    entered = []
    recorded = []
    monkeypatch.setattr(pipeline_mod, "run_pipeline", lambda cfg: entered.append(cfg))
    ctx = SimpleNamespace(llm=_make_llm(recorded))
    args = _build_parser().parse_args(["plan", "--dry-run", "--data-dir", str(tmp_path / "out"), *extra_argv])
    assert reel_command(args, ctx=ctx) == 2
    assert entered == []
    assert recorded == []
    assert capsys.readouterr().out.strip() != ""


def test_plan_without_writer_flags_preserves_raw_ctx_llm(monkeypatch, tmp_path):
    from adapters.hermes import pipeline as pipeline_mod

    recorded: list[dict] = []
    seen_writers = []
    raw_llm = _make_llm(recorded, strict_compatible=False)

    def fake_run_pipeline(config):
        seen_writers.append(config.writer_llm)
        config.writer_llm.complete_json(prompt="Write beat", payload={"ok": True}, stage="story")
        return SimpleNamespace(episodes=[], ir=None, problems=[], cast_diagnostics=[])

    monkeypatch.setattr(pipeline_mod, "run_pipeline", fake_run_pipeline)
    args = _build_parser().parse_args(["plan", "--dry-run", "--data-dir", str(tmp_path / "out")])
    assert reel_command(args, ctx=SimpleNamespace(llm=raw_llm)) == 0
    assert seen_writers[0].llm is raw_llm
    assert recorded[0]["strict_route"] is False


_PASSING_VISION = {
    "on_model": {"Kensei": True},
    "extra_people": 0,
    "text_in_image": False,
    "heads": {"Kensei": [0.1, 0.3, 0.3, 0.5]},
    "free": [[0.4, 0.05, 0.95, 0.4]],
    "keep_out": [],
}


class _FakeTreatment:
    has_villain = False
    villain_name = ""
    villain_look = ""
    fillers = []
    repairs = []

    @staticmethod
    def sequence(ir_obj):
        return [(str(p.get("id")), None) for p in ir_obj["panels"]]

    @staticmethod
    def as_dict():
        return {"fillers": [], "repairs": []}

    @staticmethod
    def panel_direction(_panel_id):
        return None


def _fake_make_generator(out_dir, rendered_panels=None):
    def _factory(*_a, **_kw):
        def _gen(prompt, _references, _aspect):
            idx = len(rendered_panels) + 1 if rendered_panels is not None else 1
            out_path = out_dir / f"gen-{idx}.png"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (64, 64), "white").save(out_path)
            if rendered_panels is not None:
                rendered_panels.append(prompt)
            return out_path

        return _gen

    return _factory


def test_render_pins_director_keeps_vision_on_raw_llm(monkeypatch, tmp_path):
    import adapters.hermes.render_cli as render_cli_mod
    from adapters.hermes import vision as vision_mod
    from canon import director as director_mod
    from canon import export as export_mod
    from canon import providers as providers_mod

    plan_dir, assets_dir = _setup_cleared_render_plan(tmp_path)
    recorded: list[dict] = []
    vision_llms = []
    rendered_panels = []

    raw_llm = _make_llm(recorded)
    ctx = SimpleNamespace(llm=raw_llm, dispatch_tool=lambda *_a, **_kw: "{}")

    def fake_host_vision(_dispatch, *, llm=None):
        vision_llms.append(llm)
        return lambda _path, _q: dict(_PASSING_VISION)

    def fake_direct(_ir, *, complete_json=None, **_kw):
        assert complete_json is not None
        complete_json(prompt="Direct", payload={"ok": True}, stage="director")
        return _FakeTreatment()

    monkeypatch.setattr(providers_mod, "make_generator", _fake_make_generator(tmp_path / "gen", rendered_panels))
    monkeypatch.setattr(vision_mod, "host_vision", fake_host_vision)
    monkeypatch.setattr(director_mod, "direct", fake_direct)
    monkeypatch.setattr(
        render_cli_mod,
        "_letter_and_verify_panel",
        lambda path, *_a, **_kw: (Image.open(path), {"passed": True}),
    )
    monkeypatch.setattr(
        export_mod,
        "export_episode",
        lambda *_a, **_kw: SimpleNamespace(
            files={k: str(tmp_path / f"{k}.jpg") for k in (
                "page", "chapter-pdf", "strip", "x-wide", "linkedin-portrait", "discord", "caption", "sidecar"
            )}
        ),
    )

    args = _build_parser().parse_args([
        "render",
        "--plan-dir",
        str(plan_dir),
        "--assets-dir",
        str(assets_dir),
        "--out",
        str(tmp_path / "render-out"),
        "--writer-provider",
        "openai-codex",
        "--writer-model",
        "gpt-6.2-astra",
        "--writer-reasoning-effort",
        "high",
    ])
    rc = render_cli_mod.render_command(args, ctx=ctx, default_dir=lambda: assets_dir)
    assert rc == 0
    assert len(rendered_panels) == 1
    assert vision_llms == [raw_llm]
    assert recorded == [{
        "provider": "openai-codex",
        "model": "gpt-6.2-astra",
        "strict_route": True,
        "reasoning_effort": "high",
        "timeout": 30.0,
    }]


def test_render_rejects_unqualified_writer_before_image_spend(monkeypatch, tmp_path, capsys):
    from canon import providers as providers_mod

    plan_dir, assets_dir = _setup_cleared_render_plan(tmp_path)
    generator_calls = []
    monkeypatch.setattr(providers_mod, "make_generator", lambda *_a, **_kw: generator_calls.append(1))

    recorded: list[dict] = []
    ctx = SimpleNamespace(llm=_make_llm(recorded), dispatch_tool=lambda *_a, **_kw: "{}")
    args = _build_parser().parse_args([
        "render",
        "--plan-dir",
        str(plan_dir),
        "--assets-dir",
        str(assets_dir),
        "--writer-provider",
        "openai-codex",
        "--writer-model",
        "gpt-6.2-astra",
        "--writer-reasoning-effort",
        "xhigh",
    ])
    from adapters.hermes.render_cli import render_command

    assert render_command(args, ctx=ctx, default_dir=lambda: assets_dir) == 2
    assert generator_calls == []
    assert recorded == []
    assert "unqualified" in capsys.readouterr().out


def test_render_without_writer_flags_uses_raw_ctx_llm(monkeypatch, tmp_path):
    import adapters.hermes.render_cli as render_cli_mod
    from adapters.hermes import vision as vision_mod
    from canon import director as director_mod
    from canon import export as export_mod
    from canon import providers as providers_mod

    plan_dir, assets_dir = _setup_cleared_render_plan(tmp_path)
    recorded: list[dict] = []
    raw_llm = _make_llm(recorded, strict_compatible=False)
    ctx = SimpleNamespace(llm=raw_llm, dispatch_tool=lambda *_a, **_kw: "{}")

    def fake_direct(_ir, *, complete_json=None, **_kw):
        complete_json(prompt="Direct", payload={"ok": True}, stage="director")
        return _FakeTreatment()

    monkeypatch.setattr(providers_mod, "make_generator", _fake_make_generator(tmp_path / "gen"))
    monkeypatch.setattr(vision_mod, "host_vision", lambda *_a, **_kw: (lambda *_x: dict(_PASSING_VISION)))
    monkeypatch.setattr(director_mod, "direct", fake_direct)
    monkeypatch.setattr(render_cli_mod, "_letter_and_verify_panel", lambda path, *_a, **_kw: (Image.open(path), {"passed": True}))
    monkeypatch.setattr(
        export_mod,
        "export_episode",
        lambda *_a, **_kw: SimpleNamespace(
            files={k: str(tmp_path / f"{k}.jpg") for k in (
                "page", "chapter-pdf", "strip", "x-wide", "linkedin-portrait", "discord", "caption", "sidecar"
            )}
        ),
    )

    args = _build_parser().parse_args([
        "render",
        "--plan-dir",
        str(plan_dir),
        "--assets-dir",
        str(assets_dir),
        "--out",
        str(tmp_path / "render-out"),
    ])
    assert render_cli_mod.render_command(args, ctx=ctx, default_dir=lambda: assets_dir) == 0
    assert recorded[0]["strict_route"] is False
