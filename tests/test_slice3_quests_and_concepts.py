"""Slice 3: cross-session quest threading, 3-char panel cast cap, story-matched ConceptMap & director motifs."""

from __future__ import annotations

from canon.assets import StyleCard
from canon.canon import build_canon
from canon.director import direct
from canon.episode import EpisodeIR, plan_episode
from canon.events import (
    KIND_MESSAGE_ASSISTANT,
    KIND_MESSAGE_USER,
    build_event,
)
from canon.facts import build_facts
from canon.gate import seal
from canon.ideas import draw_for_story, shortlist_conflicts
from canon.panel_prompt import build_panel_request
from canon.selection import select_stories
from canon.story import write_synopsis
from canon.threads import build_threads, session_quest_groups
from eval.trace_replay import replay
from adapters.hermes.pipeline import episode_trace


def _msg(
    session: str,
    kind: str,
    text: str,
    ts: float,
    *,
    profile: str = "default",
    harness: str = "",
    git_branch: str = "",
):
    payload = {
        "role": "user" if kind == KIND_MESSAGE_USER else "assistant",
        "text": text,
        "session_id": session,
    }
    if harness:
        payload["harness"] = harness
    if git_branch:
        payload["git_branch"] = git_branch
    actor = "owner" if kind == KIND_MESSAGE_USER else profile
    ev = build_event(
        source="message",
        kind=kind,
        ts=ts,
        profile=profile,
        actor=actor,
        subject=session,
        payload=payload,
        store="main",
        table="messages",
        pk=f"{session}-{ts}-{kind}",
    )
    return seal(ev, ev.payload)


def test_directory_six_hour_idle_split_and_branch_override():
    # <6h stays together; >=6h post-completion starts a new quest; shared feature branch keeps unified.
    h = 3600.0
    events = [
        _msg("claude-code:repoA", KIND_MESSAGE_USER, "Fix parser bug one.", 10.0, harness="claude-code"),
        _msg("claude-code:repoA", KIND_MESSAGE_ASSISTANT, "Bug one fixed.", 20.0, harness="claude-code"),
        _msg("claude-code:repoA", KIND_MESSAGE_USER, "Also tighten parser error check.", 4 * h, harness="claude-code"),
        _msg("claude-code:repoA", KIND_MESSAGE_ASSISTANT, "All 5 checks pass.", 4 * h + 10, harness="claude-code"),
        # Now 7h idle gap after completion -> splits to #q2
        _msg("claude-code:repoA", KIND_MESSAGE_USER, "New quest: add dark theme toggle.", 11.5 * h, harness="claude-code"),
        _msg("claude-code:repoA", KIND_MESSAGE_ASSISTANT, "Theme toggle added and passing.", 11.5 * h + 10, harness="claude-code"),
    ]
    groups = session_quest_groups(events)
    assert sorted(groups) == ["claude-code:repoA#q1", "claude-code:repoA#q2"]
    assert len(groups["claude-code:repoA#q1"]) == 4
    assert len(groups["claude-code:repoA#q2"]) == 2

    # When both parts explicitly share the same feature branch, do not split on 6h gap.
    branched = [
        _msg("claude-code:repoB", KIND_MESSAGE_USER, "Start feat/quest-alpha work.", 10.0, git_branch="feat/quest-alpha"),
        _msg("claude-code:repoB", KIND_MESSAGE_ASSISTANT, "First step done.", 20.0, git_branch="feat/quest-alpha"),
        _msg("claude-code:repoB", KIND_MESSAGE_USER, "Resume feat/quest-alpha next day.", 10 * h, git_branch="feat/quest-alpha"),
        _msg("claude-code:repoB", KIND_MESSAGE_ASSISTANT, "Quest alpha complete.", 10 * h + 10, git_branch="feat/quest-alpha"),
    ]
    assert list(session_quest_groups(branched)) == ["claude-code:repoB"]


def test_cross_session_union_guards_branches_beads_continuation_and_14d_cap():
    day = 86400.0
    # Continuation ref local-<hex> + Beads epic reel-msm & reel-msm.1 unite within 14d, while >14d stays separate.
    s1 = "local-a1b2c3d4e5f6"
    s2 = "local-998877665544"
    s3 = "local-001122334455"
    s_main1 = "local-main11111111"
    s_main2 = "local-main22222222"
    events = [
        _msg(s1, KIND_MESSAGE_USER, "Start reel-msm parser refactor.", 100.0),
        _msg(s1, KIND_MESSAGE_ASSISTANT, "First step of reel-msm done.", 110.0),
        _msg(s2, KIND_MESSAGE_USER, f"Continuing from {s1} on reel-msm.1.", 2 * day),
        _msg(s2, KIND_MESSAGE_ASSISTANT, "All 20 parser tests pass.", 2 * day + 10),
        # Beyond 14-day cap -> must NOT unite even though it mentions reel-msm.2!
        _msg(s3, KIND_MESSAGE_USER, "Follow up reel-msm.2 much later.", 20 * day),
        _msg(s3, KIND_MESSAGE_ASSISTANT, "Follow-up complete.", 20 * day + 10),
        # Default `main` branch + English hyphenated words must NEVER unite unrelated sessions!
        _msg(s_main1, KIND_MESSAGE_USER, "Use dry-run and claude-code with gpt-5 on main.", 300.0, git_branch="main"),
        _msg(s_main1, KIND_MESSAGE_ASSISTANT, "Dry-run passed.", 310.0, git_branch="main"),
        _msg(s_main2, KIND_MESSAGE_USER, "Check read-only claude-code flags with gpt-5 on main.", 400.0, git_branch="main"),
        _msg(s_main2, KIND_MESSAGE_ASSISTANT, "Read-only passed.", 410.0, git_branch="main"),
    ]
    threads = [t for t in build_threads(events) if t.kind == "session"]
    keys = {t.key: t for t in threads}
    assert s1 in keys and keys[s1].size == 4  # s1 + s2 united
    assert s2 not in keys
    assert s3 not in keys  # only 2 events, kept separate beyond 14d
    assert "local-main11111111" not in keys  # <3 events, stayed separate

    selected, _ = select_stories(events, limit=None)
    assert any(c.key == s1 and len(c.event_ids) == 4 for c in selected)
    assert any(c.key == s_main1 and len(c.event_ids) == 2 for c in selected)
    assert any(c.key == s_main2 and len(c.event_ids) == 2 for c in selected)


def test_ensemble_four_cast_caps_panel_at_three_and_builds_prompt(tmp_path):
    # Four distinct characters appearing in speakers + cast must still satisfy panel_prompt <= 3 limit.
    from canon.assets import CharacterKit
    from canon.arcs import build_brief_arc
    from canon.brief import build_brief

    evs = [
        _msg("q-ens", KIND_MESSAGE_USER, "Check ensemble failure across profiles.", 1.0, profile="owner"),
        _msg("q-ens", KIND_MESSAGE_ASSISTANT, "Kensei found the lock leak.", 2.0, profile="default"),
        _msg("q-ens", KIND_MESSAGE_ASSISTANT, "Octacon patched the database guard.", 3.0, profile="coder"),
        _msg("q-ens", KIND_MESSAGE_ASSISTANT, "Quan verified all 18 tests pass cleanly.", 4.0, profile="reviewer"),
    ]
    brief = build_brief("q-ens", "session", evs)
    ev_map = {e.id: e for e in evs}
    arc, beats = build_brief_arc(brief, ev_map)
    assert arc is not None
    cast_map = {"default": "Kensei", "coder": "Octacon", "reviewer": "Quan", "owner": "Sahil"}
    actors_by_event = {
        evs[0].id: "Sahil",
        evs[1].id: "Kensei",
        evs[2].id: "Octacon",
        evs[3].id: "Quan",
    }
    evidence_map = {e.id: e.payload["text"] for e in evs}

    class StubAll:
        name = "stub"

        def write(self, panels):
            return {
                p["key"]: {
                    "caption": "Sahil waits while the fix lands.",
                    "lines": [["Kensei", "Found it."], ["Octacon", "Patched."]],
                }
                for p in panels
            }

    ir = plan_episode(
        arc,
        beats,
        build_canon(evs, beats),
        writer=StubAll(),
        hero="Sahil",
        evidence=evidence_map,
        brief=brief,
        actors_by_event=actors_by_event,
        cast_map=cast_map,
        facts=build_facts(brief, ev_map, display=cast_map, hero="Sahil"),
    )
    sheet = tmp_path / "sheet.png"
    sheet.write_bytes(b"png")
    style = StyleCard(
        key="manga", name="Manga", title="Manga", prompt_block="Ink",
        negative_block="", staging_rules="", refs=(), tested_on=(),
        licence="mit", status="approved", source="builtin", summary="Ink",
    )
    kits = {
        name.lower(): CharacterKit(
            key=name.lower(), name=name, role="cast", description=name,
            sheets={"manga": sheet}, real_person=False, owner=(name == "Sahil"),
            public_consent=True, licence="mit", source="user",
        )
        for name in ("Sahil", "Kensei", "Octacon", "Quan")
    }
    for panel in ir.panels:
        assert len(panel.cast) <= 3
        req = build_panel_request(panel.as_dict(), style=style, kits=kits)
        assert len(req.cast) <= 3


def test_story_matched_idea_deck_concept_map_trace_replay_and_director_motifs():
    choices = shortlist_conflicts("Sahil", 1, k=6, avoid={"conflicts": ["false-victory"]})
    assert len(choices) == 6
    assert all(c["key"] != "false-victory" for c in choices)
    picked = choices[0]["key"]
    frame = draw_for_story("Sahil", 1, conflict_key=picked, arc_type="mystery")
    assert frame["conflict"]["key"] == picked
    assert frame["genre"]["key"] in {
        "whodunnit", "noir-procedural", "gothic-mystery", "cyber-noir", "courtroom-drama"
    }

    def syn_model(**_k):
        return {
            "title": "The hidden worktree",
            "logline": "Kensei traced the stale folder.",
            "want": "Sahil wants the stale folder fixed.",
            "ending": "All 14 checks pass.",
            "conflict_key": picked,
            "concept_mappings": [
                {
                    "source": "sqlite schema",
                    "plain": "ledger layout",
                    "metaphor": "the station blueprint",
                    "visual": "glowing brass blueprint table",
                },
                {
                    "source": "invented_hallucination_xyz",
                    "plain": "should be dropped",
                    "visual": "ignored",
                },
            ],
        }

    syn = write_synopsis(
        syn_model,
        title="fallback",
        facts_text="Sahil wants the sqlite schema fixed.",
        brief_text="Kensei fixed the sqlite schema; 14 checks pass.",
        conflict_choices=choices,
        enable_concepts=True,
    )
    assert syn.conflict_key == picked
    assert len(syn.concept_mappings) == 1
    assert syn.concept_mappings[0]["plain"] == "ledger layout"
    assert syn.concept_mappings[0]["visual"] == "glowing brass blueprint table"

    # End-to-end replay preserves ConceptMap support without mutating evidence_pool sha256.
    ev1 = _msg("s-c", KIND_MESSAGE_USER, "Fix the sqlite schema mismatch.", 10.0)
    ev2 = _msg("s-c", KIND_MESSAGE_ASSISTANT, "Found stale entries in the sqlite schema.", 20.0)
    ev3 = _msg("s-c", KIND_MESSAGE_ASSISTANT, "Patched sqlite schema; all 14 checks pass.", 30.0)
    from canon.arcs import build_brief_arc
    from canon.brief import build_brief

    brief = build_brief("s-c", "session", [ev1, ev2, ev3])
    ev_map = {e.id: e for e in (ev1, ev2, ev3)}
    arc, beats = build_brief_arc(brief, ev_map)
    assert arc is not None
    evidence_map = {e.id: e.payload["text"] for e in (ev1, ev2, ev3)}

    class ConceptWriter:
        name = "stub"

        def write(self, panels):
            return {
                p["key"]: {
                    "caption": "Kensei fixed the mismatch." if p["role"] == "win" else "Checking the issue.",
                    "lines": [["Kensei", "The ledger layout was out of date."]]
                    if p["role"] == "hidden_problem"
                    else [],
                }
                for p in panels
            }

    from canon.grounding import ClaimGate

    gate = ClaimGate(None, cast=("Sahil", "Kensei"), meaning=True, concept_mappings=syn.concept_mappings)
    ir = plan_episode(
        arc,
        beats,
        build_canon([ev1, ev2, ev3], beats),
        writer=ConceptWriter(),
        hero="Sahil",
        grounder=gate,
        evidence=evidence_map,
        brief=brief,
        actors_by_event={ev1.id: "Sahil", ev2.id: "Kensei", ev3.id: "Kensei"},
        cast_map={"default": "Kensei", "owner": "Sahil"},
        facts=build_facts(brief, ev_map, hero="Sahil"),
        concept_mappings=syn.concept_mappings,
    )
    assert isinstance(ir, EpisodeIR) and ir.concept_mappings
    trace = episode_trace(
        ir, arc, beats, [f.as_dict() for f in build_facts(brief, ev_map)], evidence_map
    )
    assert trace["evidence_pool"].get("concept_mappings")
    assert replay(trace)["ok"]

    # Director prompt adds visual_motifs ONLY when supplied.
    seen_prompts = []
    seen_payloads = []

    def dir_model(**kwargs):
        seen_prompts.append(kwargs["prompt"])
        seen_payloads.append(kwargs["payload"])
        return {"villain": {"name": "The Drift", "look": "fog"}, "world": "dock", "panels": [], "fillers": []}

    direct(ir.as_dict(), story_text="x", complete_json=dir_model, motifs=["glowing brass blueprint table"])
    assert "visual_motifs" in seen_payloads[0]
    assert "glowing brass blueprint table" in seen_payloads[0]["visual_motifs"]


def test_quest_grouping_rejects_paths_handles_metrics_hubs_and_wrapper_sessions():
    from canon.brief import is_machine_wrapper

    assert is_machine_wrapper("[ASYNC DELEGATION BATCH COMPLETE — deleg_a0b4f8c6] results ready")
    assert is_machine_wrapper("Pulse report pe8f49712-1. Pulse went through.")
    assert is_machine_wrapper("User explicitly authorizes ONE further bounded repair.")

    events = [
        _msg("s-path-1", KIND_MESSAGE_USER, "Inspect ~/.codex/sessions and claude/projects.", 10.0),
        _msg("s-path-2", KIND_MESSAGE_USER, "Check Sahil-SS9/agent-reel and fix/launcher-final.xml.", 20.0),
        _msg("s-metric-1", KIND_MESSAGE_USER, "Benchmark astra-900k on acumatica-dev2 for fake-e2e.", 30.0),
        _msg("s-metric-2", KIND_MESSAGE_USER, "Run review-oct26 against astra-900k and fake-e2e.", 40.0),
        # Machine wrapper digest session referencing multiple sessions must not glue them together.
        _msg(
            "s-wrap",
            KIND_MESSAGE_USER,
            "[ASYNC DELEGATION BATCH COMPLETE — deleg_a0b4f8c6] checked s-path-1 and s-path-2 on reel-c2m.",
            50.0,
        ),
        _msg("s-wrap", KIND_MESSAGE_ASSISTANT, "Digest logged.", 51.0),
    ]
    # Broad epic mentioned across 6 independent sessions must not mega-chain them.
    for i in range(6):
        events.append(_msg(f"s-epic-{i}", KIND_MESSAGE_USER, f"Work item {i} under reel-c2m.", 100.0 + i))

    groups = session_quest_groups(events)
    for sid in ("s-path-1", "s-path-2", "s-metric-1", "s-metric-2", "s-wrap"):
        assert len(groups[sid]) == (2 if sid == "s-wrap" else 1)
    for i in range(6):
        assert len(groups[f"s-epic-{i}"]) == 1


def test_trace_replay_accepts_split_for_balloons_contiguous_run():
    from canon.episode import pool_digest, support_events

    ev1 = seal(
        build_event(
            source="message",
            kind=KIND_MESSAGE_ASSISTANT,
            ts=10.0,
            profile="default",
            actor="default",
            subject="s-split",
            payload={
                "role": "assistant",
                "text": "The timeout blocked deploy completely.",
                "session_id": "s-split",
            },
            store="main",
            table="messages",
            pk="ev-split-1",
        ),
        {
            "role": "assistant",
            "text": "The timeout blocked deploy completely.",
            "session_id": "s-split",
        },
    )
    ev2 = seal(
        build_event(
            source="message",
            kind=KIND_MESSAGE_ASSISTANT,
            ts=20.0,
            profile="default",
            actor="default",
            subject="s-split",
            payload={
                "role": "assistant",
                "text": "Twelve checks had eight replacements, all approved.",
                "session_id": "s-split",
            },
            store="main",
            table="messages",
            pk="ev-split-2",
        ),
        {
            "role": "assistant",
            "text": "Twelve checks had eight replacements, all approved.",
            "session_id": "s-split",
        },
    )
    pool = {ev1.id: ev1.payload["text"], ev2.id: ev2.payload["text"]}
    order = [ev1.id, ev2.id]
    own = [ev2.id]
    full_text = "Timeout blocked deploy. Twelve checks had eight replacements, all approved."
    cited, _ = support_events(full_text, own, pool, order)
    assert set(cited) == {ev1.id, ev2.id}
    trace = {
        "evidence_pool": {
            "sha256": pool_digest(pool),
            "order": order,
            "events": pool,
            "caption_pool_ids": [ev1.id, ev2.id],
            "fact_source_texts": [],
            "regated_ids": [],
        },
        "facts": [],
        "panels": [
            {
                "id": "p6",
                "own_event_ids": own,
                "caption": "",
                "lines": [
                    {
                        "speaker": "Kensei",
                        "text": "Timeout blocked deploy.",
                        "source_event_ids": list(cited),
                    },
                    {
                        "speaker": "Kensei",
                        "text": "Twelve checks had eight replacements, all approved.",
                        "source_event_ids": list(cited),
                    },
                ],
            }
        ],
    }
    res = replay(trace)
    assert res["ok"] is True
    assert res["matched"] == res["replayed"] == 2
