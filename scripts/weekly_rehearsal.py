"""Weekly claim/receipt controller shared by the native CLI and inert tests.

No subprocess, credentials, or scheduler is discovered here. The caller supplies
an invocation boundary; only synthetic transports have been qualified.
"""
from __future__ import annotations

import hashlib
import io
from contextlib import redirect_stdout
import json
import re
from pathlib import Path
from typing import Callable

JOB = "weekly-reel"


def explicit_route(value: str) -> bool:
    """Do not let inherited/automatic route selectors masquerade as pinned names."""
    return (bool(value.strip()) and value == value.strip() and
            value.casefold() not in {'auto', 'default', 'inherit', 'inherited', 'main', 'none'})


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _render_inputs(plan: Path) -> dict[str, str | None]:
    """Inputs read by render episode 1 with --literal; bind optional absence too.

    render_command reads the IR and trace (episode_time). Its director-only
    _story_text reads that same trace, and story JSON is only read without
    --literal. Keep this list aligned with the fixed invocation below.
    """
    return {name: _digest(plan / name) if (plan / name).is_file() else None
            for name in ("script-ir-1.json", "episode-1-trace.json")}


def _asset_inputs(assets: Path) -> dict[str, str]:
    """Freeze kit/style/settings bytes, but allow explicit approval repair and caches."""
    repo = Path(__file__).resolve().parents[1]
    inputs = {}
    for label, base in (('user', assets), ('builtin', repo)):
        paths = [p for name in ('kits', 'styles') for p in (base / name).rglob('*') if p.is_file()]
        if label == 'user' and (base / 'settings.json').is_file():
            paths.append(base / 'settings.json')
        for path in sorted(paths):
            inputs[label + '/' + path.relative_to(base).as_posix()] = _digest(path)
    return inputs


def _save(path: Path, state: dict) -> dict:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)
    return state


def _is_structured_no_story(plan_dir: Path, rc: int) -> bool:
    """Confirm a clean empty-window plan via structured metrics rather than stdout wording."""
    if rc != 1:
        return False
    metrics_path = plan_dir / "metrics.json"
    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return False
    if not isinstance(metrics, dict):
        return False
    llm_usage = metrics.get("llm_usage")
    writer = llm_usage.get("writer") if isinstance(llm_usage, dict) else None
    if not isinstance(writer, dict):
        return False
    return (
        metrics.get("outcome") == "no_story"
        and metrics.get("outcome_reason") == "no_arc_in_window"
        and type(metrics.get("arcs")) is int
        and metrics.get("arcs") == 0
        and metrics.get("episodes") == []
        and type(metrics.get("panels")) is int
        and metrics.get("panels") == 0
        and type(metrics.get("quarantined")) is int
        and metrics.get("quarantined") == 0
        and metrics.get("problems") == ["no arc could be built from this window"]
        and type(writer.get("calls")) is int
        and writer.get("calls") == 0
    )


def _review_flag_count(render_dir: Path) -> int:
    """Review flags an exported render recorded, or 0 when nothing explains its exit.

    ``render`` exits 1 both for a finished episode that needs a human look and for a
    failed one. The sidecar tells them apart: flags are listed and no image failed to
    generate. Anything else is ambiguous and must not be reported as complete.
    """
    try:
        sidecar = json.loads((render_dir / "sidecar.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    if not isinstance(sidecar, dict):
        return 0
    flagged, report = sidecar.get("flagged"), sidecar.get("render")
    if not isinstance(flagged, list) or not isinstance(report, dict):
        return 0
    return len(flagged) if report.get("failures") == [] else 0


def run_weekly(*, root: Path, run_key: str, cast: Path, assets: Path,
               home: Path, occurrence: str, since: str, until: str,
               source: str, model: str, writer_provider: str, writer_model: str,
               writer_reasoning_effort: str | None = None,
               invoke: Callable[[list[str]], int]) -> dict:
    """One job/week, fail closed on interrupted planning or ambiguous rendering.

    A mkdir claim stays behind on hard termination. Never automatically delete a
    stale claim: operator investigation, not a timeout, determines ownership.
    """
    from datetime import date, datetime, timedelta, timezone

    start, end = date.fromisoformat(since), date.fromisoformat(until)
    instant = datetime.fromisoformat(occurrence.replace('Z', '+00:00'))
    if instant.utcoffset() is None:
        raise ValueError('occurrence requires timezone')
    instant = instant.astimezone(timezone.utc)
    if (start.isoformat() != since or end.isoformat() != until or
            end - start != timedelta(days=7) or end != instant.date() or
            run_key != instant.strftime('%G-W%V')):
        raise ValueError('require seven UTC dates ending on the scheduled occurrence date')
    if source not in {'openai', 'gemini', 'fal'} or not all(
            explicit_route(x) for x in (model, writer_provider, writer_model)):
        raise ValueError('explicit supported source and model bindings required')
    if writer_reasoning_effort is not None and (
            not isinstance(writer_reasoning_effort, str) or not explicit_route(writer_reasoning_effort)):
        raise ValueError('explicit supported source and model bindings required')
    occurrence = instant.isoformat()
    if not re.fullmatch(r"\d{4}-W(?:0[1-9]|[1-4]\d|5[0-3])", run_key):
        raise ValueError("run_key must be an explicit ISO week label")
    root, assets, home, cast = (p.resolve() for p in (root, assets, home, cast))
    for left, right in ((root, home), (root, assets), (assets, home)):
        if left == right or left in right.parents or right in left.parents:
            raise ValueError('weekly-only state and assets must be disjoint from history and each other')
    if root in cast.parents or cast == root:
        raise ValueError('weekly-only state cannot contain cast input')
    if root.exists() and any(p.name != JOB for p in root.iterdir()):
        raise ValueError('weekly-only root contains unrelated state')
    # Stable across weeks, outside every occurrence's evidence directory. Never
    # inherit REEL_STATE_DIR. Refuse redirected job/state paths before any write.
    planner_state = root / JOB / 'planner-state'
    # The series ledger lives here too, so chapters continue from week to week. Its file
    # name comes from the cast, hence every ledger already present is checked.
    if any(path.resolve() != path for path in
           (planner_state, planner_state / 'memory-facts.json', planner_state / 'aliases.json')) or any(
            path.resolve() != path for path in planner_state.glob('series*.json')):
        raise ValueError('weekly-only planner state cannot be redirected')
    from adapters.hermes.snapshot import DEFAULT_STATE_DIR, state_dir
    for foreign in (DEFAULT_STATE_DIR.resolve(), state_dir().resolve()):
        if root == foreign or root in foreign.parents or foreign in root.parents:
            raise ValueError('weekly-only state must be disjoint from legacy planner state')
    run = root / JOB / run_key
    run.mkdir(parents=True, exist_ok=True)
    lock = run / "claim"
    try:
        lock.mkdir()
    except FileExistsError:
        return {"phase": "busy", "job": JOB, "run_key": run_key}
    status = run / "status.json"
    try:
        binding = {"job": JOB, "run_key": run_key, "cast_sha256": _digest(cast),
                   "assets": str(assets.resolve()), "asset_inputs": _asset_inputs(assets),
                   "home": str(home.resolve()),
                   "planner_state": str(planner_state),
                   "occurrence": occurrence, "since": since, "until": until,
                   "source": source, "model": model,
                   "writer_provider": writer_provider, "writer_model": writer_model,
                   "writer_reasoning_effort": writer_reasoning_effort}
        if status.exists():
            state = json.loads(status.read_text(encoding="utf-8"))
            if state["binding"] != binding:
                raise ValueError("run inputs changed; refusing replay")
            if state["phase"] in {"complete", "no_story"}:
                return state
            if state["phase"] not in {"planned", "approval_refused"}:
                raise ValueError("incomplete or ambiguous run; operator reconciliation required")
        else:
            if any(p.name != "claim" for p in run.iterdir()):
                raise ValueError("untracked run artifacts; refusing replay")
            state = {"binding": binding, "phase": "planning"}
            _save(status, state)
            captured = io.StringIO()
            with redirect_stdout(captured):
                rc = invoke(["plan", "--dry-run", "--since", since, "--until", until, "--episodes", "1",
                             "--format", "strip", "--tone", "auto", "--cast-config", str(cast),
                             "--assets-dir", str(assets), "--data-dir", str(run / "plan"),
                             "--state-dir", str(planner_state), "--series-dir", str(planner_state)])
            plan_stdout = captured.getvalue()
            (run / "plan.stdout.txt").write_text(plan_stdout, encoding="utf-8")
            state["plan_rc"] = rc
            ir_path = run / "plan/script-ir-1.json"
            if not ir_path.exists():
                empty = _is_structured_no_story(run / "plan", rc)
                state["phase"] = "no_story" if empty else "plan_failed"
                return _save(status, state)
            if rc != 0:
                state["phase"] = "plan_failed"
                return _save(status, state)
            state.update(phase="planned", ir_sha256=_digest(ir_path),
                         render_inputs=_render_inputs(run / "plan"))
            _save(status, state)

        ir_path = run / "plan/script-ir-1.json"
        if _render_inputs(run / "plan") != state.get("render_inputs"):
            raise ValueError("saved episode changed; refusing render")
        ir = json.loads(ir_path.read_text(encoding="utf-8"))
        # Reuse shipped bound-kit resolver and hash-sensitive approvals before
        # crossing the render-start boundary. The render CLI repeats this gate.
        from canon.assets import Approvals, clear_to_render, load_kits, load_styles
        from canon.panel_prompt import episode_cast
        from canon.series_cast import resolve_bound_kits

        repo = Path(__file__).resolve().parents[1]
        kits = load_kits(repo / "kits", assets / "kits")
        resolved, problems = resolve_bound_kits(ir["cast_binding"], episode_cast(ir), kits)
        problems += clear_to_render(style=load_styles(repo / "styles", assets / "styles")["anime"],
                                    kits=list(resolved.values()),
                                    approvals=Approvals.load(assets / "approvals.json"),
                                    public=False, allow_untested_style=True)
        if problems:
            state.update(phase="approval_refused", problems=problems)
            return _save(status, state)
        state.pop("problems", None)
        state["phase"] = "render_started"
        _save(status, state)
        rc = invoke(["render", "--plan-dir", str(run / "plan"), "--episode", "1",
                     "--style", "anime", "--assets-dir", str(assets), "--source", source, "--model", model,
                     "--out", str(run / "render"), "--budget", "6", "--retries", "0",
                     "--no-fillers", "--literal"])
        state["render_rc"] = rc
        required = ("strip.jpg", "sidecar.json", "render-manifest.json")
        exported = all((run / "render" / name).is_file() for name in required)
        review_flags = _review_flag_count(run / "render") if exported and rc == 1 else 0
        if review_flags:
            state["review_flags"] = review_flags
        state["phase"] = "complete" if exported and (rc == 0 or review_flags) else "render_failed"
        return _save(status, state)
    finally:
        lock.rmdir()
