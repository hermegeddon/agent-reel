"""Native weekly launcher and cron tool. Source only: no install or credential discovery."""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
import inspect
import io
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace
from typing import Any

_JOB = "weekly-reel"
WEEKLY_TOOL_NAME = "reel_run_weekly"
WEEKLY_TOOL_SCHEMA: dict[str, Any] = {
    "name": WEEKLY_TOOL_NAME,
    "description": (
        "Execute the configured weekly Agent Reel run inside an active scheduled cron "
        "execution. Takes no arguments; occurrence, window, cast, assets, and strict "
        "writer route come exclusively from Hermes cron context and plugin settings."
    ),
    "parameters": {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    },
}

_CONCRETE_MODEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_WEEKLY_CONFIG_REQUIRED_KEYS = (
    "job_id",
    "root",
    "cast_config",
    "assets_dir",
    "home",
    "source",
    "model",
    "writer_provider",
    "writer_model",
)
_EXIT_BY_PHASE = {
    "complete": 0,
    "no_story": 0,
    "busy": 3,
    "approval_refused": 4,
}


def add_writer_route_args(parser: argparse.ArgumentParser) -> None:
    """Register optional strict writer-route flags for CLI commands."""
    parser.add_argument(
        "--writer-provider",
        default="",
        help="pin strict writer provider (requires --writer-model)",
    )
    parser.add_argument(
        "--writer-model",
        default="",
        help="pin strict writer model (requires --writer-provider)",
    )
    parser.add_argument(
        "--writer-reasoning-effort",
        default="",
        help="strict writer reasoning effort (e.g. high for openai-codex/gpt-6.2-astra)",
    )


def resolve_cli_writer(args: argparse.Namespace, *, ctx: Any) -> tuple[Any | None, str | None]:
    """Resolve optional strict writer flags against ``ctx.llm``, failing closed on invalid pins."""
    provider = str(getattr(args, "writer_provider", "") or "").strip()
    model = str(getattr(args, "writer_model", "") or "").strip()
    effort = str(getattr(args, "writer_reasoning_effort", "") or "").strip() or None
    raw_llm = getattr(ctx, "llm", None) if ctx is not None else None
    if not provider and not model and effort is None:
        return raw_llm, None
    if not provider or not model:
        return None, "both --writer-provider and --writer-model are required when pinning a writer route"
    if raw_llm is None:
        return None, "ctx.llm is unavailable in this process"
    writer = _resolve_writer(
        ctx=ctx,
        writer_provider=provider,
        writer_model=model,
        writer_reasoning_effort=effort,
        _inert_writer=None,
    )
    if writer is None:
        detail = f"{provider}/{model}" + (f" ({effort})" if effort else "")
        return None, f"strict writer route unavailable or unqualified: {detail}"
    return writer, None


def register_weekly_cli(subs: Any) -> None:
    weekly = subs.add_parser("weekly", help="Run one explicitly approved weekly occurrence locally")
    for name in (
        "root",
        "cast-config",
        "assets-dir",
        "home",
        "occurrence",
        "since",
        "until",
        "model",
        "writer-provider",
        "writer-model",
    ):
        weekly.add_argument("--" + name, required=True)
    # Host ignores --model; ComfyUI resolves workflow/URL from saved settings.
    # Do not offer either until their effective routing can be pinned explicitly.
    weekly.add_argument("--source", required=True, choices=("openai", "gemini", "fal"))
    weekly.add_argument("--writer-reasoning-effort", default=None)


class InertStrictWriter:
    """Explicit OFFLINE test interface, NOT an installed Hermes capability.

    A test supplies a single-route callable. Nothing discovers this on ctx.llm;
    there is no CLI escape hatch, credential route, retry or fallback here.
    """

    def __init__(
        self,
        complete_strict: Any,
        provider: str,
        model: str,
        reasoning_effort: str | None = None,
    ):
        self.complete_strict = complete_strict
        self.provider = provider
        self.model = model
        self.reasoning_effort = reasoning_effort

    def complete(self, **kwargs: Any) -> Any:
        if self.reasoning_effort is not None:
            return self.complete_strict(
                **kwargs,
                provider=self.provider,
                model=self.model,
                reasoning_effort=self.reasoning_effort,
            )
        return self.complete_strict(**kwargs, provider=self.provider, model=self.model)


class StrictHostWriter:
    """Pins every completion to ``ctx.llm.complete(..., strict_route=True)`` with no fallback."""

    def __init__(
        self,
        llm: Any,
        provider: str,
        model: str,
        reasoning_effort: str | None = None,
    ):
        self._llm = llm
        self.provider = provider
        self.model = model
        self.reasoning_effort = reasoning_effort
        self._failed = False

    def complete(self, **kwargs: Any) -> Any:
        if self._failed:
            raise RuntimeError("strict writer already failed in this run; refusing retry")
        for key in ("provider", "model", "strict_route", "reasoning_effort", "task", "profile"):
            kwargs.pop(key, None)
        call_kwargs: dict[str, Any] = {
            **kwargs,
            "provider": self.provider,
            "model": self.model,
            "strict_route": True,
        }
        if self.reasoning_effort is not None:
            call_kwargs["reasoning_effort"] = self.reasoning_effort
        if self.provider == "openai-codex":
            # Cover cold SDK startup without reducing the other writers' budgets.
            call_kwargs["timeout"] = 30.0
        try:
            return self._llm.complete(**call_kwargs)
        except BaseException:
            self._failed = True
            raise


def _ensure_repo_on_path() -> None:
    """Ensure top-level ``adapters``/``scripts`` resolve under directory-installed plugins."""
    repo = str(Path(__file__).resolve().parents[2])
    if repo not in sys.path:
        sys.path.insert(0, repo)


def is_qualified_strict_writer_route(
    provider: str,
    model: str,
    reasoning_effort: str | None,
) -> bool:
    """Match Hermes's fail-closed strict writer admission rules before planning."""
    _ensure_repo_on_path()
    from scripts.weekly_rehearsal import explicit_route

    if not explicit_route(provider) or not explicit_route(model):
        return False
    if provider == "deepseek" and reasoning_effort is None:
        return bool(_CONCRETE_MODEL_RE.fullmatch(model)) and model.casefold() != "latest"
    if provider == "openai-codex":
        return model == "gpt-6.2-astra" and reasoning_effort == "high"
    return False


def supports_strict_host_llm(llm: Any, *, reasoning_effort: str | None) -> bool:
    """Verify ``ctx.llm.complete`` declares explicit strict-route parameters."""
    complete = getattr(llm, "complete", None)
    if not callable(complete):
        return False
    try:
        params = inspect.signature(complete).parameters
    except (TypeError, ValueError):
        return False

    named_kinds = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    for required in ("messages", "provider", "model", "strict_route"):
        param = params.get(required)
        if param is None or param.kind not in named_kinds:
            return False
    if params["strict_route"].default is not False:
        return False
    if reasoning_effort is not None:
        effort_param = params.get("reasoning_effort")
        if effort_param is None or effort_param.kind not in named_kinds or effort_param.default is not None:
            return False
    return True


def _resolve_writer(
    *,
    ctx: Any,
    writer_provider: str,
    writer_model: str,
    writer_reasoning_effort: str | None,
    _inert_writer: InertStrictWriter | None,
) -> InertStrictWriter | StrictHostWriter | None:
    if _inert_writer is not None:
        expected = (writer_provider, writer_model, writer_reasoning_effort)
        actual = (_inert_writer.provider, _inert_writer.model, _inert_writer.reasoning_effort)
        if type(_inert_writer) is not InertStrictWriter or actual != expected:
            raise ValueError("inert route binding mismatch")
        return _inert_writer
    if not supports_strict_host_llm(ctx.llm, reasoning_effort=writer_reasoning_effort):
        return None
    if not is_qualified_strict_writer_route(writer_provider, writer_model, writer_reasoning_effort):
        return None
    return StrictHostWriter(ctx.llm, writer_provider, writer_model, writer_reasoning_effort)


def _execute_weekly(
    *,
    root: str | Path,
    cast_config: str | Path,
    assets_dir: str | Path,
    home: str | Path,
    occurrence: str,
    since: str,
    until: str,
    source: str,
    model: str,
    writer_provider: str,
    writer_model: str,
    writer_reasoning_effort: str | None,
    ctx: Any,
    _inert_writer: InertStrictWriter | None = None,
) -> tuple[dict[str, Any], int]:
    _ensure_repo_on_path()
    from adapters.hermes.reel_cli import register_cli, reel_command
    from scripts.weekly_rehearsal import JOB, explicit_route, run_weekly

    # No transcript, cast names, provider response bodies, paths or exception strings
    # enter the machine result. Detailed local plan output stays in the run directory.
    try:
        resolved_home = Path(home).expanduser().resolve()
        if not os.environ.get("HERMES_HOME") or Path(os.environ["HERMES_HOME"]).resolve() != resolved_home:
            raise ValueError("home mismatch")
        if ctx is None or getattr(ctx, "llm", None) is None or not callable(getattr(ctx, "dispatch_tool", None)):
            raise ValueError("host context missing")
        if not all(explicit_route(x) for x in (writer_provider, writer_model, model)):
            raise ValueError("explicit route names required")
        if writer_reasoning_effort is not None and not explicit_route(writer_reasoning_effort):
            raise ValueError("explicit route names required")

        writer = _resolve_writer(
            ctx=ctx,
            writer_provider=writer_provider,
            writer_model=writer_model,
            writer_reasoning_effort=writer_reasoning_effort,
            _inert_writer=_inert_writer,
        )
        if writer is None:
            return dict(job=JOB, phase="refused", reason="strict_writer_route_unavailable"), 2

        parsed_occurrence = datetime.fromisoformat(occurrence.replace("Z", "+00:00"))
        if parsed_occurrence.utcoffset() is None:
            raise ValueError("occurrence requires timezone")
        utc_occurrence = parsed_occurrence.astimezone(timezone.utc)
        run_key = utc_occurrence.strftime("%G-W%V")

        bound = SimpleNamespace(llm=writer, vision_llm=ctx.llm, dispatch_tool=ctx.dispatch_tool)
        parser = argparse.ArgumentParser()
        register_cli(parser)

        def invoke(argv: list[str]) -> int:
            return reel_command(parser.parse_args(argv), ctx=bound)

        # Suppress model/prompt-bearing handler diagnostics on either stream.
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            state = run_weekly(
                root=Path(root).expanduser(),
                run_key=run_key,
                cast=Path(cast_config).expanduser(),
                assets=Path(assets_dir).expanduser(),
                home=resolved_home,
                occurrence=utc_occurrence.isoformat(),
                since=since,
                until=until,
                source=source,
                model=model,
                writer_provider=writer_provider,
                writer_model=writer_model,
                writer_reasoning_effort=writer_reasoning_effort,
                invoke=invoke,
            )
        result = dict(job=JOB, run_key=run_key, phase=state["phase"])
        # A count only: the flag texts quote the vision model and stay in the run directory.
        if state.get("review_flags"):
            result["review_flags"] = int(state["review_flags"])
        return result, _EXIT_BY_PHASE.get(state["phase"], 5)
    except Exception:
        return dict(job=JOB, phase="refused"), 2


def weekly_command(
    args: argparse.Namespace,
    *,
    ctx: Any,
    _inert_writer: InertStrictWriter | None = None,
) -> int:
    result, code = _execute_weekly(
        root=args.root,
        cast_config=args.cast_config,
        assets_dir=args.assets_dir,
        home=args.home,
        occurrence=args.occurrence,
        since=args.since,
        until=args.until,
        source=args.source,
        model=args.model,
        writer_provider=args.writer_provider,
        writer_model=args.writer_model,
        writer_reasoning_effort=getattr(args, "writer_reasoning_effort", None),
        ctx=ctx,
        _inert_writer=_inert_writer,
    )
    print(json.dumps(result, sort_keys=True))
    return code


def _refused_json(reason: str | None = None) -> str:
    payload: dict[str, Any] = {"job": _JOB, "phase": "refused"}
    if reason is not None:
        payload["reason"] = reason
    return json.dumps(payload, sort_keys=True)


def _parse_cron_execution(ctx: Any) -> tuple[Any, datetime] | None:
    current_exec = getattr(ctx, "current_cron_execution", None)
    if not callable(current_exec):
        return None
    execution = current_exec()
    if execution is None:
        return None
    job_id = getattr(execution, "job_id", None)
    execution_id = getattr(execution, "execution_id", None)
    source = getattr(execution, "source", None)
    raw_instant = getattr(execution, "scheduled_instant", None)
    if not all(isinstance(v, str) and v.strip() for v in (job_id, execution_id, source, raw_instant)):
        return None
    if source.strip().casefold() == "direct":
        return None
    try:
        parsed = datetime.fromisoformat(raw_instant.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.utcoffset() is None:
        return None
    return execution, parsed.astimezone(timezone.utc)


def _load_weekly_plugin_config(ctx: Any) -> dict[str, Any] | None:
    get_config = getattr(ctx, "get_config", None)
    if not callable(get_config):
        return None
    cfg = get_config("weekly")
    if not isinstance(cfg, Mapping):
        return None
    normalized: dict[str, Any] = {}
    for key in _WEEKLY_CONFIG_REQUIRED_KEYS:
        value = cfg.get(key)
        if not isinstance(value, str) or not value.strip():
            return None
        normalized[key] = value.strip()
    for optional_key in ("writer_reasoning_effort", "profile"):
        value = cfg.get(optional_key)
        if value is None:
            normalized[optional_key] = None
        elif isinstance(value, str) and value.strip():
            normalized[optional_key] = value.strip()
        else:
            return None
    return normalized


def weekly_tool_handler(
    args: dict[str, Any] | None = None,
    *,
    ctx: Any,
    _inert_writer: InertStrictWriter | None = None,
) -> str:
    """In-process Hermes cron tool handler deriving window strictly from ``CronExecution``."""
    try:
        if args is not None and (not isinstance(args, Mapping) or len(args) > 0):
            return _refused_json("unexpected_tool_arguments")
        if ctx is None or not callable(getattr(ctx, "get_config", None)):
            return _refused_json("untrusted_cron_execution")
        parsed = _parse_cron_execution(ctx)
        if parsed is None:
            return _refused_json("untrusted_cron_execution")
        execution, utc_instant = parsed

        cfg = _load_weekly_plugin_config(ctx)
        if cfg is None:
            return _refused_json("weekly_config_unconfigured")
        if cfg["job_id"] != str(execution.job_id).strip():
            return _refused_json("cron_job_mismatch")
        if cfg["profile"] is not None:
            actual_profile = str(getattr(execution, "profile", "") or "").strip()
            if actual_profile != cfg["profile"]:
                return _refused_json("cron_profile_mismatch")

        until = utc_instant.date().isoformat()
        since = (utc_instant.date() - timedelta(days=7)).isoformat()
        result, _code = _execute_weekly(
            root=cfg["root"],
            cast_config=cfg["cast_config"],
            assets_dir=cfg["assets_dir"],
            home=cfg["home"],
            occurrence=utc_instant.isoformat(),
            since=since,
            until=until,
            source=cfg["source"],
            model=cfg["model"],
            writer_provider=cfg["writer_provider"],
            writer_model=cfg["writer_model"],
            writer_reasoning_effort=cfg["writer_reasoning_effort"],
            ctx=ctx,
            _inert_writer=_inert_writer,
        )
        return json.dumps(result, sort_keys=True)
    except Exception:
        return _refused_json()
