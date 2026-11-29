#!/usr/bin/env python3
"""Offline/gated script-quality bake-off runner ($0 spend by default).

Runs script planning (zero image generation) into an isolated ``--out-dir`` and
writes ``comparison.json`` + ``comparison.md`` summarizing thread/quest grouping,
synopsis fields, concept mappings, panel counts, lines, and grounding metrics.

By default this script runs in ``--offline`` mode (``use_model=False``, 0 LLM calls).
Pass ``--live-llm`` ONLY after explicit operator approval.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


_PROTECTED_DIR_NAMES = frozenset({"plans", "weekly-state"})


def _looks_protected(resolved: Path) -> bool:
    for part in resolved.parts:
        low = part.lower()
        if low in _PROTECTED_DIR_NAMES or low.startswith("adhoc-weekly-"):
            return True
    return False


def validate_bakeoff_out_dir(
    out_dir: Path,
    *,
    home: Path | None = None,
    allow_existing: bool = False,
) -> Path:
    """Enforce that ``out_dir`` is disjoint from live artifacts and protected dirs."""
    resolved = out_dir.expanduser().resolve()
    if _looks_protected(resolved):
        raise ValueError(
            f"refusing protected output directory {resolved}; pick a dedicated scratch path"
        )
    hermes_home = (home or Path(os.environ.get("HERMES_HOME", "~/.hermes")).expanduser()).resolve()
    if resolved == hermes_home or hermes_home in resolved.parents or resolved in hermes_home.parents:
        raise ValueError(f"output directory {resolved} must not overlap HERMES_HOME {hermes_home}")
    for static_root in (REPO_ROOT, REPO_ROOT.parent / "agent-reel", REPO_ROOT.parent / "agent-reel-wt-weekly"):
        if static_root.exists():
            sr = static_root.resolve()
            if resolved == sr or resolved in sr.parents:
                raise ValueError(f"output directory {resolved} must not overwrite repo root {sr}")
    if resolved.exists() and not allow_existing:
        if resolved.is_file() or any(resolved.iterdir()):
            raise ValueError(
                f"output directory {resolved} already exists and is non-empty; pass a fresh path or --allow-existing-out"
            )
    return resolved


def summarise_plan_dir(plan_dir: Path, *, mode: str) -> dict[str, Any]:
    """Extract comparable script metrics, panels, and synopsis details from a plan folder."""
    metrics_path = plan_dir / "metrics.json"
    metrics: Mapping[str, Any] = {}
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    episodes_summary: list[dict[str, Any]] = []
    for ir_path in sorted(plan_dir.glob("script-ir-*.json")):
        ir = json.loads(ir_path.read_text(encoding="utf-8"))
        ep_num = ir.get("number")
        panels = ir.get("panels") or []
        story_path = plan_dir / f"episode-{ep_num}-story.json"
        story = json.loads(story_path.read_text(encoding="utf-8")) if story_path.is_file() else {}
        syn = story.get("synopsis") if isinstance(story, Mapping) else {}
        script_path = plan_dir / f"episode-{ep_num}-script.md"
        script_md = script_path.read_text(encoding="utf-8") if script_path.is_file() else ""
        panel_rows = [
            {
                "id": p.get("id", ""),
                "role": p.get("role", ""),
                "caption": p.get("caption", ""),
                "lines": [
                    {"speaker": row.get("speaker", ""), "text": row.get("text", "")}
                    for row in (p.get("lines") or [])
                    if isinstance(row, Mapping)
                ],
            }
            for p in panels
            if isinstance(p, Mapping)
        ]
        episodes_summary.append(
            {
                "number": ep_num,
                "title": ir.get("logline", ""),
                "arc_type": ir.get("arc_type", ""),
                "conflict_key": (ir.get("frame") or {}).get("conflict", {}).get("key", ""),
                "panels": len(panels),
                "panel_details": panel_rows,
                "captions_kept": sum(1 for p in panels if str(p.get("caption") or "").strip()),
                "lines_kept": sum(len(p.get("lines") or []) for p in panels),
                "synopsis": dict(syn) if isinstance(syn, Mapping) else {},
                "concept_mappings": list(
                    ir.get("concept_mappings")
                    or (syn.get("concept_mappings") if isinstance(syn, Mapping) else [])
                    or []
                ),
                "editor": list(story.get("editor") or []) if isinstance(story, Mapping) else [],
                "editor_scores": [
                    row.get("score")
                    for row in (story.get("editor") or [])
                    if isinstance(row, Mapping)
                ],
                "jargon_dropped": story.get("jargon_dropped", 0) if isinstance(story, Mapping) else 0,
                "grounding": ir.get("grounding") or {},
                "script_md": script_md,
            }
        )
    return {
        "mode": mode,
        "plan_dir": str(plan_dir),
        "outcome": metrics.get("outcome", ""),
        "outcome_reason": metrics.get("outcome_reason", ""),
        "threads": metrics.get("threads", 0),
        "arcs": metrics.get("arcs", 0),
        "episodes": episodes_summary,
        "skipped_stories": metrics.get("skipped_stories", []),
        "llm_usage": metrics.get("llm_usage", {}),
    }


def _render_section_lines(label: str, summary: Mapping[str, Any]) -> list[str]:
    lines = [
        f"## {label} (`{summary.get('mode', '')}`)",
        "",
        f"- Plan dir: `{summary.get('plan_dir', '')}`",
        f"- Outcome: `{summary.get('outcome', '')}`"
        + (f" (`{summary.get('outcome_reason')}`)" if summary.get("outcome_reason") else ""),
        f"- Threads: {summary.get('threads', 0)} | Arcs: {summary.get('arcs', 0)}",
    ]
    writer_usage = (summary.get("llm_usage") or {}).get("writer") or {}
    if isinstance(writer_usage, Mapping) and writer_usage:
        lines.append(
            f"- Writer usage: {writer_usage.get('calls', 0)} calls | "
            f"prompt_tokens={writer_usage.get('prompt_tokens', 0)} | "
            f"completion_tokens={writer_usage.get('completion_tokens', 0)} | "
            f"max_prompt_tokens={writer_usage.get('max_prompt_tokens_per_call', 0)}"
        )
    lines.append("")
    for ep in summary.get("episodes") or ():
        lines.extend(
            [
                f"### Episode {ep.get('number')}: {ep.get('title') or '(untitled)'}",
                f"- Shape: `{ep.get('arc_type') or 'default'}` | Conflict: `{ep.get('conflict_key') or 'none'}`",
                f"- Panels: {ep.get('panels', 0)} | Captions kept: {ep.get('captions_kept', 0)} | "
                f"Lines kept: {ep.get('lines_kept', 0)} | Editor scores: {ep.get('editor_scores', [])}",
            ]
        )
        syn = ep.get("synopsis") or {}
        if isinstance(syn, Mapping) and syn.get("fields"):
            fields = syn["fields"]
            lines.append(f"- Hook: {fields.get('hook', '')}")
            lines.append(f"- Logline: {fields.get('logline', '')}")
            if syn.get("refused"):
                lines.append(f"- Synopsis refused: `{syn['refused']}`")
        if syn.get("panel_anchors"):
            lines.append(f"- Panel anchors: {syn['panel_anchors']}")
        if ep.get("concept_mappings"):
            lines.append("- Concept mappings:")
            for cm in ep["concept_mappings"]:
                lines.append(
                    f"  - `{cm.get('source', '')}` -> {cm.get('plain', '')}"
                    + (f" ({cm.get('metaphor')})" if cm.get("metaphor") else "")
                )
        for idx, p in enumerate(ep.get("panel_details") or (), start=1):
            lines.append(f"- **Panel {idx} ({p.get('role')})**: {p.get('caption') or '_(no caption)_'}")
            for row in p.get("lines") or ():
                lines.append(f"  - {row.get('speaker')}: {row.get('text')}")
        lines.append("")
    if summary.get("skipped_stories"):
        lines.append(f"### {label} Skipped Stories")
        for row in summary["skipped_stories"][:10]:
            lines.append(f"- `{row.get('key')}`: {row.get('reason')}")
        lines.append("")
    return lines


def render_comparison_markdown(
    summary: Mapping[str, Any],
    *,
    baseline: Mapping[str, Any] | None = None,
) -> str:
    """Format a readable side-by-side bake-off summary report."""
    lines = ["# Script Bake-Off Report", ""]
    if baseline is not None:
        lines.extend(_render_section_lines("Baseline", baseline))
        lines.extend(_render_section_lines("Candidate", summary))
    else:
        lines.extend(_render_section_lines("Candidate", summary))
    return "\n".join(lines)


def _activate_hermes_site_packages(agent_dir: Path, home_dir: Path | None) -> None:
    """Add committed Hermes venv site-packages read-only without running hermes_bootstrap."""
    import site

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    agent_str = str(agent_dir)
    if agent_str not in sys.path:
        sys.path.insert(1, agent_str)
    try:
        from pm.environments import committed_venv, site_packages
    except ImportError:
        return

    roots = [agent_dir]
    if home_dir is not None:
        roots.append(home_dir / "hermes-agent")
    for root in roots:
        if not root.is_dir():
            continue
        env = committed_venv(root)
        if env is not None:
            sp = site_packages(env)
            if sp.is_dir():
                site.addsitedir(str(sp))
                break

    repo_str = str(REPO_ROOT)
    sys.path[:] = [
        repo_str,
        agent_str,
        *[p for p in sys.path if p not in (repo_str, agent_str)],
    ]


def _build_live_writer_client(args: argparse.Namespace) -> Any:
    """Build the live writer client: OpenAI-compat URL if given, else Hermes PluginLlm."""
    llm_base_url = str(getattr(args, "llm_base_url", "") or "").strip()
    writer_model = str(getattr(args, "writer_model", "") or "").strip()
    writer_provider = str(getattr(args, "writer_provider", "") or "").strip()
    effort = str(getattr(args, "writer_reasoning_effort", "") or "").strip() or None
    max_calls = 300 if getattr(args, "format", "strip") == "chapter" else 150

    if llm_base_url:
        from adapters.hermes.llm import OpenAICompatLLMClient

        return OpenAICompatLLMClient(
            base_url=llm_base_url,
            api_key=os.environ.get("HERMES_QA_API_KEY") or None,
            model=writer_model or "auto",
        )

    hermes_agent_dir = str(getattr(args, "hermes_agent_dir", "") or "").strip()
    if hermes_agent_dir:
        agent_dir = Path(hermes_agent_dir).expanduser().resolve()
        home_raw = str(getattr(args, "home", "") or "").strip()
        home_dir = Path(home_raw).expanduser().resolve() if home_raw else None
        _activate_hermes_site_packages(agent_dir, home_dir)

    from agent.plugin_llm import PluginLlm
    from adapters.hermes.plugin_llm import PluginLLMClient
    from adapters.hermes.weekly_cli import (
        StrictHostWriter,
        is_qualified_strict_writer_route,
        supports_strict_host_llm,
    )

    host_llm: Any = PluginLlm(plugin_id="agent-reel")
    if writer_provider or writer_model:
        if not supports_strict_host_llm(host_llm, reasoning_effort=effort):
            raise RuntimeError("host PluginLlm does not support strict_route parameters")
        if not is_qualified_strict_writer_route(writer_provider, writer_model, effort):
            raise ValueError(
                f"unqualified strict writer route: provider={writer_provider!r} model={writer_model!r} effort={effort!r}"
            )
        host_llm = StrictHostWriter(host_llm, writer_provider, writer_model, effort)
    return PluginLLMClient(host_llm, max_calls=max_calls)


def _parse_day(value: str) -> float | None:
    if not value:
        return None
    from datetime import datetime, timezone

    return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()


def run_bakeoff(args: argparse.Namespace) -> int:
    from adapters.hermes.pipeline import PipelineConfig, run_pipeline
    from adapters.hermes.reel_cli import _kit_voices
    from canon.episode import EpisodeIR
    from canon.events import KIND_MESSAGE_USER
    from canon.series_cast import load_cast_config

    _ = (EpisodeIR, KIND_MESSAGE_USER)  # keep imports validated at startup
    out_dir = validate_bakeoff_out_dir(
        Path(args.out_dir),
        home=Path(args.home).expanduser() if args.home else None,
        allow_existing=bool(args.allow_existing_out),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    plan_dir = out_dir / "plan"
    state_dir = out_dir / "state"
    snap_dir = out_dir / "snapshots"
    use_model = bool(args.live_llm)
    cast_path = Path(args.cast_config).expanduser() if args.cast_config else None
    assets_path = Path(args.assets_dir).expanduser() if args.assets_dir else None
    resolved_assets = assets_path
    if resolved_assets is None and cast_path is not None and cast_path.is_file():
        resolved_assets = load_cast_config(cast_path).assets_dir

    old_home = os.environ.get("HERMES_HOME")
    if args.home:
        os.environ["HERMES_HOME"] = str(Path(args.home).expanduser().resolve())
    writer_llm = None
    try:
        if use_model:
            try:
                writer_llm = _build_live_writer_client(args)
            except Exception as exc:
                print(f"live writer setup failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                return 2

        cfg = PipelineConfig(
            data_dir=plan_dir,
            snapshot_root=snap_dir,
            state_dir=state_dir,
            days=args.days,
            since=_parse_day(args.since),
            until=_parse_day(args.until),
            episodes=args.episodes,
            format=args.format,
            strip_panels=args.panels,
            tone=str(getattr(args, "tone", "") or "auto"),
            wording=str(getattr(args, "wording", "") or "meaning"),
            strict_captions=bool(getattr(args, "strict_captions", False)),
            real_lines=not bool(getattr(args, "no_real_lines", False)),
            voices=_kit_voices(resolved_assets),
            use_model=use_model,
            writer_llm=writer_llm,
            all_profiles=bool(args.all_profiles),
            harnesses=tuple(h.strip() for h in str(args.harness).split(",") if h.strip()),
            cast_config=cast_path,
            assets_dir=resolved_assets,
            builtin_kits_dir=(REPO_ROOT / "kits") if cast_path is not None else None,
            min_strip_panels=args.min_strip_panels,
        )
        run_pipeline(cfg)
    finally:
        if args.home:
            if old_home is None:
                os.environ.pop("HERMES_HOME", None)
            else:
                os.environ["HERMES_HOME"] = old_home

    mode = "live-llm" if use_model else "offline"
    summary = summarise_plan_dir(plan_dir, mode=mode)
    baseline_dir_raw = str(getattr(args, "baseline_plan_dir", "") or "").strip()
    baseline_summary = (
        summarise_plan_dir(Path(baseline_dir_raw).expanduser(), mode="baseline")
        if baseline_dir_raw
        else None
    )
    payload: dict[str, Any] = dict(summary)
    if baseline_summary is not None:
        payload["baseline"] = baseline_summary
    (out_dir / "comparison.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "comparison.md").write_text(
        render_comparison_markdown(summary, baseline=baseline_summary), encoding="utf-8"
    )
    print(f"bakeoff ({mode}) complete -> {out_dir / 'comparison.md'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run script-only bake-off ($0 offline by default).")
    parser.add_argument("--out-dir", required=True, help="Fresh output directory outside plans/weekly-state.")
    parser.add_argument("--home", default="", help="Optional HERMES_HOME override.")
    parser.add_argument("--hermes-agent-dir", default="", help="Optional Hermes checkout dir for PluginLlm.")
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--since", default="")
    parser.add_argument("--until", default="")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--format", default="strip", choices=("strip", "chapter"))
    parser.add_argument("--panels", type=int, default=0)
    parser.add_argument("--min-strip-panels", type=int, default=4)
    parser.add_argument("--tone", default="auto")
    parser.add_argument(
        "--wording",
        default="meaning",
        choices=("meaning", "strict"),
        help="Rewording mode ('meaning' enables full story_mode matching reel_cli.py).",
    )
    parser.add_argument("--strict-captions", action="store_true")
    parser.add_argument("--no-real-lines", action="store_true")
    parser.add_argument("--harness", default="hermes")
    parser.add_argument("--all-profiles", action="store_true")
    parser.add_argument("--cast-config", default="")
    parser.add_argument("--assets-dir", default="")
    parser.add_argument("--baseline-plan-dir", default="", help="Optional read-only baseline plan folder.")
    parser.add_argument("--writer-provider", default="")
    parser.add_argument("--writer-model", default="")
    parser.add_argument("--writer-reasoning-effort", default="")
    parser.add_argument("--llm-base-url", default="", help="Optional OpenAI-compat URL instead of host PluginLlm.")
    parser.add_argument("--allow-existing-out", action="store_true")
    parser.add_argument(
        "--live-llm",
        action="store_true",
        help="Opt in to live LLM calls (requires explicit operator approval; off by default).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        return run_bakeoff(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
