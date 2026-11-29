"""Slice 2: hybrid synopsis anchors, role-mapped story context, jargon repair, and synonym grounding."""

from __future__ import annotations

from types import SimpleNamespace

from adapters.hermes.pipeline import _merge_rewrite_notes
from canon.episode import LLMDialogueWriter, _compact_evidence, support_events
from canon.facts import build_facts
from canon.grounding import ClaimGate
from canon.reallines import candidates
from canon.story import write_synopsis


def test_sentence_case_title_normalization_and_existing_title_preserved():
    def title_case_model(**_k):
        return {
            "title": "The Broken Share Race",
            "logline": "Kensei found the share bug.",
            "want": "Sahil wants the share bug fixed.",
            "ending": "All 12 checks pass.",
        }

    class CheckerGate:
        def check(self, line, evidence, layer="caption"):
            if "Share" in line or "Race" in line or "Broken" in line:
                return SimpleNamespace(supported=False, reason="unbacked name:Share")
            return SimpleNamespace(supported=True, reason="ok")

    syn = write_synopsis(
        title_case_model,
        title="fallback",
        facts_text="Sahil wants the race fixed.\nAll 12 checks pass.",
        brief_text="Sahil: fix the share race.",
        gate=CheckerGate(),
    )
    assert syn.fields["title"] == "The broken share race"
    assert "title" not in syn.refused

    # When a real Proper Noun appears in evidence (like Severian), keep its casing.
    def named_model(**_k):
        return {"title": "How Severian Beat The Clock", "logline": "Severian won."}

    class StrictNameGate:
        def check(self, line, evidence, layer="caption"):
            if "Clock" in line:
                return SimpleNamespace(supported=False, reason="unbacked name:Clock")
            return SimpleNamespace(supported=True, reason="ok")

    syn2 = write_synopsis(
        named_model,
        title="fallback",
        facts_text="Severian finished first.",
        brief_text="Severian won cleanly.",
        gate=StrictNameGate(),
    )
    assert syn2.fields["title"] == "How Severian beat the clock"


def test_hybrid_panel_anchors_validate_chronology_and_fallback_on_invalid():
    shortlist = [
        {"event_id": "e1", "actor": "Sahil", "text": "Fix the bug."},
        {"event_id": "e2", "actor": "Kensei", "text": "Found a clue."},
        {"event_id": "e3", "actor": "Kensei", "text": "Hit a blocker."},
        {"event_id": "e4", "actor": "Kensei", "text": "Fixed the guard."},
        {"event_id": "e5", "actor": "Kensei", "text": "All 20 tests pass."},
    ]
    roles = ["setup", "hidden_problem", "climax", "win"]

    def good_model(**_k):
        return {
            "title": "Four beats cleanly",
            "logline": "Kensei fixed it.",
            "panel_anchors": {
                "setup": "e1",
                "hidden_problem": "e3",
                "climax": "e4",
                "win": "e5",
            },
        }

    syn = write_synopsis(
        good_model,
        title="t",
        facts_text="f",
        brief_text="b",
        shortlist=shortlist,
        target_roles=roles,
    )
    assert syn.panel_anchors == {
        "setup": "e1",
        "hidden_problem": "e3",
        "climax": "e4",
        "win": "e5",
    }

    def backwards_model(**_k):
        return {
            "logline": "Kensei fixed it.",
            "panel_anchors": {
                "setup": "e4",
                "hidden_problem": "e2",
                "climax": "e3",
                "win": "e5",
            },
        }

    syn_bad = write_synopsis(
        backwards_model,
        title="t",
        facts_text="f",
        brief_text="b",
        shortlist=shortlist,
        target_roles=roles,
    )
    assert syn_bad.panel_anchors == {}


def test_facts_best_clause_prefers_results_and_skips_table_dividers():
    from canon.events import KIND_MESSAGE_ASSISTANT, KIND_MESSAGE_USER, build_event
    from canon.gate import seal

    e_goal = seal(
        build_event(
            source="session",
            kind=KIND_MESSAGE_USER,
            ts=1.0,
            profile="default",
            actor="owner",
            subject="s",
            payload={"role": "user", "text": "Fix the test suite failures."},
            store="main",
            table="messages",
            pk="1",
        ),
        {"text": "Fix the test suite failures."},
    )
    e_turn = seal(
        build_event(
            source="session",
            kind=KIND_MESSAGE_ASSISTANT,
            ts=2.0,
            profile="default",
            actor="default",
            subject="s",
            payload={
                "role": "assistant",
                "text": "Still comparing the branches. Found 69 failures blocking release.",
            },
            store="main",
            table="messages",
            pk="2",
        ),
        {"text": "Still comparing the branches. Found 69 failures blocking release."},
    )
    outcome_text = "| Check | Status |\n|---|---|\nAll 123 tests pass cleanly."
    e_out = seal(
        build_event(
            source="session",
            kind=KIND_MESSAGE_ASSISTANT,
            ts=3.0,
            profile="default",
            actor="default",
            subject="s",
            payload={"role": "assistant", "text": outcome_text},
            store="main",
            table="messages",
            pk="3",
        ),
        {"text": outcome_text},
    )
    brief = SimpleNamespace(
        goal="Fix the test suite failures.",
        goal_event_id=e_goal.id,
        outcome=outcome_text,
        outcome_event_id=e_out.id,
        turns=(SimpleNamespace(event_id=e_turn.id, text=e_turn.payload["text"]),),
    )
    facts = build_facts(
        brief,
        {e_goal.id: e_goal, e_turn.id: e_turn, e_out.id: e_out},
    )
    turn_fact = next(f for f in facts if f.kind == "turn")
    assert "69 failures" in turn_fact.object
    assert "Still comparing" not in turn_fact.object
    outcome_sentences = [f.sentence for f in facts if f.kind == "outcome"]
    assert not any("---" in s for s in outcome_sentences)
    assert any("123 tests pass" in s for s in outcome_sentences)


def test_compact_evidence_preserves_closing_result():
    text = ("Preamble word " * 70) + "FINAL RESULT: all 123 checks pass cleanly."
    compacted = _compact_evidence(text, head=340, tail=440)
    assert compacted.startswith("Preamble word")
    assert " ... " in compacted
    assert "123 checks pass cleanly." in compacted


def test_concept_group_grounding_and_hallucination_block():
    class AcceptingJudge:
        def __init__(self):
            self.calls = 0

        def complete_json(self, **_k):
            self.calls += 1
            return {"supported": True, "unbacked": []}

    judge = AcceptingJudge()
    gate = ClaimGate(judge, cast=("Sahil", "Kensei"), meaning=True)

    # Hallucination shares no content word and no concept group -> 0 judge calls.
    bad = gate.check(
        "The rocket garden sailed over the moonlit harbour.",
        "Committed 000146a to the worktree and verified sqlite schema.",
        layer="dialogue",
    )
    assert not bad.supported
    assert judge.calls == 0

    # Plain-English translation bridges commit<->saved & worktree<->folder to reach judge.
    good = gate.check(
        "They fixed the issue and saved that folder copy safely.",
        "Committed 000146a in the upstream worktree.",
        layer="dialogue",
    )
    assert good.supported
    assert judge.calls == 1

    # support_events ranks commit/worktree evidence when dialogue says saved/folder.
    pool = {
        "ev1": "Unrelated planning note from earlier morning.",
        "ev2": "Committed 000146a on the worktree with zero regressions.",
    }
    ids, _ = support_events("They saved that folder copy safely.", ["ev1"], pool, list(pool))
    assert ids[0] == "ev2"


def test_reallines_unwraps_plain_emphasis_backticks_and_rejects_paths():
    line_pool = candidates(
        "Wait, that `actually` broke! Check `adapters/hermes/pipeline.py` right now.",
        limit=5,
    )
    assert any("Wait, that actually broke!" in line for line in line_pool)
    assert not any("pipeline.py" in line for line in line_pool)


def test_story_writer_story_beat_and_editor_note_merging():
    seen = []

    class Model:
        def complete_json(self, *, prompt, payload, **_k):
            seen.append(payload)
            return {
                "panels": [
                    {
                        "key": item["key"],
                        "caption": "Commit a1b2c3d landed." if item["key"] == "setup" else "Night falls.",
                        "lines": [],
                    }
                    for item in payload["panels"]
                ]
            }

    writer = LLMDialogueWriter(
        Model(),
        ["default"],
        story={
            "synopsis": "S",
            "synopsis_fields": {"want": "Fix bug.", "stakes": "Checks stall.", "ending": "Green."},
            "voices": {"Kensei": "calm", "narrator": "dry"},
            "jobs": {"setup": "open", "win": "close"},
            "notes": {},
        },
    )
    panels = [
        {"role": "setup", "key": "setup", "speakers": ["Kensei"], "evidence": "a" * 900},
        {"role": "win", "key": "win", "speakers": ["Kensei"], "evidence": "done"},
    ]
    writer.write(panels)
    assert seen[0]["panels"][0]["story_beat"] == "Fix bug. Checks stall."
    assert "setup" in writer.jargon_panels

    merged = _merge_rewrite_notes(
        [SimpleNamespace(id="arc1-p1", role="setup"), SimpleNamespace(id="arc1-p2", role="win")],
        [
            {"panel": "arc1-p1", "issue": "too vague"},
            {"panel": "p1", "issue": "reads like a readout"},
        ],
        writer.jargon_panels,
    )
    assert "too vague; reads like a readout;" in merged["setup"]
    assert "rewrite in plain English" in merged["setup"]
