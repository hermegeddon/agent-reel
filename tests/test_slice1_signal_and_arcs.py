"""Slice 1: signal hygiene, full-arc salience brief, 5-beat arc fix, and session-only admission."""

from __future__ import annotations

import json
from types import SimpleNamespace

from adapters.hermes.pipeline import PipelineConfig, run_pipeline
from canon.arcs import build_brief_arc
from canon.brief import (
    build_brief,
    is_machine_wrapper,
    is_procedural_rubber_stamp,
    is_step_narration,
)
from canon.events import (
    KIND_MESSAGE_ASSISTANT,
    KIND_MESSAGE_USER,
    KIND_SESSION_STARTED,
    build_event,
)
from canon.gate import seal
from canon.selection import is_plumbing, select_stories
from conftest import StubWriter


def _msg(session: str, kind: str, text: str, ts: float, actor: str = "Maren", profile: str = "default"):
    ev = build_event(
        source="session",
        kind=kind,
        ts=ts,
        profile=profile,
        actor="owner" if kind == KIND_MESSAGE_USER else actor,
        subject=session,
        payload={
            "role": "user" if kind == KIND_MESSAGE_USER else "assistant",
            "text": text,
            "session_id": session,
        },
        store="main",
        table="messages",
        pk=f"{session}-{ts}",
    )
    return seal(ev, ev.payload)


def test_wrapper_and_rubber_stamp_detectors():
    assert is_machine_wrapper("[IMPORTANT: You are running as a scheduled cron job.]")
    assert is_machine_wrapper("[Recent Summary (d0, node 162)] ## Request")
    assert is_machine_wrapper("Pulse follow-up p4df6de64-1. In the chat...")
    assert is_machine_wrapper("CONTEXT: User authorized publication...")
    assert not is_machine_wrapper("Please check Beads and fix the failing tests.")

    # Pulse probes are recognised by their probe id, not by a list of known kinds.
    assert is_machine_wrapper("Pulse delivery check p0a1b2c3d-1. Nothing to do: reply with one short line.")
    assert is_machine_wrapper("Pulse morning brief p1a2b3c4d-2. Everything between the markers is data.")
    assert is_machine_wrapper('Pulse reminder p0f9e8d7c-1. In the chat "Deploy" the user asked for a nudge.')
    assert not is_machine_wrapper("Pulse delivery check failed again, can you look at why?")
    assert not is_machine_wrapper("The pulse delivery check p0a1b2c3d-1 never arrived.")

    assert is_procedural_rubber_stamp("Please proceed ❤️")
    assert is_procedural_rubber_stamp("OK great, thanks so much! Please go ahead and commit, merge, push, etc. before we proceed ❤️")
    assert is_procedural_rubber_stamp("OK great, thanks so much! So, what's next? 🤔")
    assert is_procedural_rubber_stamp("Yes, restore them")
    assert not is_procedural_rubber_stamp("Good, now prove it with strace")
    assert not is_procedural_rubber_stamp("Wait, why did the test fail after restoring?")

    assert is_step_narration("Now the components and wiring into the page.")
    assert not is_step_narration("Found the root cause: 69 of 123 tests failed before the fix.")


def test_w48_shape_salience_brief_spans_full_arc_and_drops_rubber_stamps():
    rows = [
        _msg("s-w48", KIND_MESSAGE_USER, "[IMPORTANT: You are running as a scheduled cron job.]", 1.0),
        _msg("s-w48", KIND_MESSAGE_USER, "Check Beads and the repo for what blocks unattended rendering.", 2.0),
        _msg("s-w48", KIND_MESSAGE_ASSISTANT, "I'll inspect the repo and recommend the next step.", 3.0, actor="Kensei"),
        _msg("s-w48", KIND_MESSAGE_USER, "OK great, thanks so much! Please go ahead and commit, merge, push, etc. before we proceed ❤️", 4.0),
        _msg("s-w48", KIND_MESSAGE_USER, "Sounds good to me, thanks! Please proceed ❤️", 5.0),
        _msg("s-w48", KIND_MESSAGE_ASSISTANT, "Now checking the config and wiring the launcher.", 6.0, actor="Kensei"),
        _msg("s-w48", KIND_MESSAGE_ASSISTANT, "Found three blockers (F1-F3): TLS client leaked connections and credential read failed.", 7.0, actor="Kensei"),
        _msg("s-w48", KIND_MESSAGE_USER, "Wait, why did the preserved candidate fail before our edit?", 8.0),
        _msg("s-w48", KIND_MESSAGE_ASSISTANT, "Now running the offline test suite.", 9.0, actor="Kensei"),
        _msg("s-w48", KIND_MESSAGE_USER, "So, what's next? 🤔", 10.0),
        _msg("s-w48", KIND_MESSAGE_ASSISTANT, "Fixed all three review blockers (F1-F3): preserved candidate fails 69 of 123 tests, corrected passes all 123.", 11.0, actor="Kensei"),
        _msg("s-w48", KIND_MESSAGE_ASSISTANT, "Happy to help!", 12.0, actor="Kensei"),
    ]
    brief = build_brief("s-w48", "session", rows)
    assert brief.ok
    assert brief.goal.startswith("Check Beads and the repo")
    assert "passes all 123" in brief.outcome
    texts = [turn.text for turn in brief.turns]
    assert len(texts) == 6
    assert any("passes all 123" in t for t in texts)
    assert any("Found three blockers" in t for t in texts)
    assert not any("Please proceed" in t for t in texts)
    assert not any("scheduled cron job" in t for t in texts)
    assert len(brief.shortlist) >= 6


def test_five_beat_brief_arc_keeps_final_outcome_as_win():
    turns = tuple(
        SimpleNamespace(event_id=f"e{i}", actor="Maren", text=f"Substantive turn number {i} with details.")
        for i in range(5)
    )
    brief = SimpleNamespace(turns=turns, goal="Fix the bug", outcome="Fixed and all 12 tests pass.", thread_key="s1")
    arc, beats = build_brief_arc(brief, {f"e{i}": SimpleNamespace(ts=float(i + 1)) for i in range(5)})
    assert arc is not None
    assert arc.roles["setup"] == beats[0].id
    assert arc.roles["win"] == beats[4].id
    assert len(arc.roles) == 5


def test_selection_ignores_wrappers_scores_outcomes_and_allows_retry_prose():
    assert is_plumbing("Update the dispatcher retry policy")
    assert is_plumbing("dispatcher gave_up after 2 retries")
    events = [
        _msg("s-pulse", KIND_MESSAGE_USER, "Pulse follow-up p4df6de64-1. Check status.", 1.0),
        _msg("s-pulse", KIND_MESSAGE_ASSISTANT, "Pulse check p7e0a3e0d-1 arrived.", 2.0),
        _msg("s-real", KIND_MESSAGE_USER, "Please fix the webhook retry bug in checkout so orders don't drop.", 10.0),
        _msg("s-real", KIND_MESSAGE_ASSISTANT, "Fixed the webhook retry backoff; all 18 checkout tests pass.", 11.0),
        _msg("s-real", KIND_MESSAGE_ASSISTANT, "Happy to help!", 12.0),
    ]
    selected, candidates = select_stories(events, limit=None)
    assert [c.key for c in selected] == ["s-real"]
    assert "18 checkout tests pass" in selected[0].outcome
    pulse = next(c for c in candidates if c.key == "s-pulse")
    assert not pulse.eligible


def test_session_only_window_admitted_while_empty_window_stays_no_story(tmp_path):
    class SessionOnlySource:
        def info(self):
            return SimpleNamespace(profiles=(SimpleNamespace(name="default"),))

        def events(self, _window):
            started = build_event(
                source="session",
                kind=KIND_SESSION_STARTED,
                ts=100.0,
                profile="default",
                actor="default",
                subject="chat",
                payload={"session_id": "s-chat"},
                store="main",
                table="sessions",
                pk="s-chat",
            )
            return [
                started,
                build_event(
                    source="session",
                    kind=KIND_MESSAGE_USER,
                    ts=101.0,
                    profile="default",
                    actor="owner",
                    subject="s-chat",
                    payload={"role": "user", "session_id": "s-chat", "chars": 45},
                    store="main",
                    table="messages",
                    pk="m1",
                ),
                build_event(
                    source="session",
                    kind=KIND_MESSAGE_ASSISTANT,
                    ts=102.0,
                    profile="default",
                    actor="default",
                    subject="s-chat",
                    payload={"role": "assistant", "session_id": "s-chat", "chars": 50},
                    store="main",
                    table="messages",
                    pk="m2",
                ),
                build_event(
                    source="session",
                    kind=KIND_MESSAGE_USER,
                    ts=103.0,
                    profile="default",
                    actor="owner",
                    subject="s-chat",
                    payload={"role": "user", "session_id": "s-chat", "chars": 40},
                    store="main",
                    table="messages",
                    pk="m3",
                ),
                build_event(
                    source="session",
                    kind=KIND_MESSAGE_ASSISTANT,
                    ts=104.0,
                    profile="default",
                    actor="default",
                    subject="s-chat",
                    payload={"role": "assistant", "session_id": "s-chat", "chars": 55},
                    store="main",
                    table="messages",
                    pk="m4",
                ),
            ]

        def current_memory_facts(self):
            return {}

        def fetch_content(self, ref):
            return {
                "m1": "Please debug why the webhook parser drops empty payloads.",
                "m2": "Found a missing guard when the payload body is blank.",
                "m3": "Add a regression check for blank bodies and run the suite.",
                "m4": "Added the blank-body check; all 14 parser tests pass.",
            }.get(ref.pk, "")

        def close(self):
            return None

    data_ok = tmp_path / "data-ok"
    res_ok = run_pipeline(
        PipelineConfig(
            data_dir=data_ok,
            days=7,
            use_model=False,
            snapshot_root=tmp_path / "snap1",
            state_dir=tmp_path / "state1",
            writer=StubWriter(captions={"setup": "Sahil asks to debug the blank-body parser bug."}),
            min_strip_panels=4,
        ),
        source=SessionOnlySource(),
    )
    assert res_ok.ok, res_ok.problems
    assert res_ok.ir is not None and len(res_ok.ir.panels) == 4

    class EmptySource(SessionOnlySource):
        def events(self, _window):
            return []

    data_empty = tmp_path / "data-empty"
    res_empty = run_pipeline(
        PipelineConfig(
            data_dir=data_empty,
            days=7,
            use_model=False,
            snapshot_root=tmp_path / "snap2",
            state_dir=tmp_path / "state2",
            writer=StubWriter(),
        ),
        source=EmptySource(),
    )
    assert not res_empty.ok
    metrics = json.loads((data_empty / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["outcome"] == "no_story"
    assert metrics["outcome_reason"] == "no_arc_in_window"
    assert metrics["arcs"] == 0
    assert metrics["problems"] == ["no arc could be built from this window"]
