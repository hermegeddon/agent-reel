"""Threads: one real story, not stitched events (audit M1-F2).

The M1 arc stitched six unrelated events from five agents across six days and called
it a story. A story needs a spine, so events are grouped into threads first:

* **task** - a kanban family: a task and its parent/child links, with the whole
  lifecycle (created, claimed, status changes, runs, comments) of every task in it;
* **session** - a session lineage: a session and its ``parent_session_id`` ancestors
  and descendants, with their messages and tool calls;
* **entity** - a shared subject that is neither: one skill, one cron job.

An arc is then built from the beats of **one** thread. Two events from different
threads can never share an arc, which is what the negative tests assert.

``causal_check`` answers the audit's other point: rising timestamps are not causation,
so an arc only claims causation when every step stays inside the thread *and* moves the
thread's lifecycle forward (kanban) or follows the session lineage.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from canon.beats import Beat
from canon.brief import is_machine_wrapper, is_procedural_rubber_stamp
from canon.events import (
    KIND_CRON_FINISHED,
    KIND_CRON_STARTED,
    KIND_MESSAGE_ASSISTANT,
    KIND_MESSAGE_META,
    KIND_MESSAGE_TOOL_RESULT,
    KIND_MESSAGE_USER,
    KIND_SESSION_STARTED,
    KIND_TASK_CLAIMED,
    KIND_TASK_COMMENT,
    KIND_TASK_CREATED,
    KIND_TASK_FINISHED,
    KIND_TASK_LINK,
    KIND_TASK_STATUS,
    KIND_TOOL_CALL,
    make_event_id,
)
from canon.gate import GatedEvent, require_gated

THREAD_KINDS = ("task", "session", "entity")

MESSAGE_KINDS = frozenset(
    {
        KIND_MESSAGE_USER,
        KIND_MESSAGE_ASSISTANT,
        KIND_MESSAGE_TOOL_RESULT,
        KIND_MESSAGE_META,
        KIND_TOOL_CALL,
    }
)
TASK_KINDS = frozenset(
    {KIND_TASK_CREATED, KIND_TASK_CLAIMED, KIND_TASK_STATUS, KIND_TASK_FINISHED, KIND_TASK_COMMENT}
)

#: Kanban lifecycle order, used by the causation check.
LIFECYCLE_RANK: dict[str, int] = {
    "created": 0,
    "claimed": 1,
    "spawned": 1,
    "specified": 1,
    "decomposed": 1,
    "dependency_wait": 2,
    "blocked": 3,
    "block_loop_detected": 4,
    "gave_up": 5,
    "unblocked": 4,
    "review_requested": 5,
    "completed": 6,
}

IDLE_SPLIT_SECONDS = 6 * 3600.0
MAX_QUEST_SPAN_SECONDS = 14 * 86400.0
MAX_QUEST_SEGMENTS = 4
MAX_QUEST_EVENTS = 260
DEFAULT_GIT_BRANCHES = frozenset(
    {"main", "master", "develop", "dev", "trunk", "head", "production", "staging"}
)
_FILE_EXT_RE = re.compile(
    r"\.(?:py|md|json|ya?ml|toml|txt|xml|html|css|ts|tsx|js|jsx|sh|ps1|cmd|log|db|sql|png|jpg|svg|lock|ini|cfg)$",
    re.IGNORECASE,
)
_BRANCH_TEXT_RE = re.compile(
    r"(?<![./\\~\w\-])(?:feat|feature|fix|bugfix|hotfix)/[a-z0-9._\-]{4,}\b(?!/[a-z0-9._\-])",
    re.IGNORECASE,
)
_KANBAN_ID_RE = re.compile(r"\bt_[0-9a-f]{6,}\b", re.IGNORECASE)
_BEADS_HASH_RE = re.compile(
    r"(?<![./\\~\w\-])([a-z]{2,8}-(?=[a-z0-9]*\d)(?=[a-z0-9]*[a-z])[a-z0-9]{3,4})(?:\.\d+)?(?![/.\-\w])",
    re.IGNORECASE,
)
_BEADS_SUBTASK_RE = re.compile(
    r"(?<![./\\~\w\-])([a-z]{2,8}-[a-z0-9]{3,4})\.\d+(?![/.\-\w])",
    re.IGNORECASE,
)
_BEADS_CMD_RE = re.compile(
    r"(?:\bbd\s+(?:show|update|claim|close|comment|heartbeat|ready)\s+|"
    r"\bbeads\s+(?:epic|issue|task)\s+)`?([a-z]{2,8}-[a-z0-9]{3,4})(?:\.\d+)?`?(?![/\-\w])",
    re.IGNORECASE,
)
_NON_BEADS_SUFFIX_RE = re.compile(
    r"^(?:\d+[kmgtb]|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\d+|"
    r"dev\d*|v\d+[a-z0-9]*|rc\d+|e2e|p\d+|w\d+|x\d+|s\d+)$",
    re.IGNORECASE,
)
_NON_BEADS_PREFIXES = frozenset(
    {
        "gpt", "claude", "gemini", "qwen", "llama", "deepseek", "mistral",
        "utf", "iso", "sha", "md5", "http", "https", "ipv", "arm", "win", "wsl",
        "sahil", "acumatica", "astra", "review", "fake", "local", "test", "node",
        "deleg", "pulse", "hermes", "openai", "google", "codex", "python",
        "phase", "slice", "step", "round", "item", "part", "line", "port",
        "exit", "code", "user", "host", "main", "feat", "task",
    }
)
_SESSION_REF_RE = re.compile(
    r"\b(?:local-[0-9a-f]{8,}|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\b",
    re.IGNORECASE,
)


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, item: str) -> str:
        self.parent.setdefault(item, item)
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[max(left_root, right_root)] = min(left_root, right_root)


@dataclass(frozen=True, slots=True)
class Thread:
    id: str
    kind: str
    key: str
    label: str
    event_ids: tuple[str, ...]
    start: float
    end: float
    has_text: bool = False
    size: int = 0

    def __post_init__(self) -> None:
        if self.kind not in THREAD_KINDS:
            raise ValueError(f"unknown thread kind: {self.kind!r}")

    #: True when the thread reached a completed state (round 3, item 4).
    completed: bool = False

    @property
    def score(self) -> tuple[int, int, float, float]:
        """Prefer threads that finished, then ones with text, then size, then recency."""
        return (1 if self.completed else 0, 1 if self.has_text else 0, self.size, self.end)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "key": self.key,
            "label": self.label,
            "event_ids": list(self.event_ids),
            "start": round(self.start, 6),
            "end": round(self.end, 6),
            "has_text": self.has_text,
            "completed": self.completed,
            "size": self.size,
        }


def _task_key(event: GatedEvent) -> str | None:
    task_id = event.payload.get("task_id") or event.payload.get("parent_id")
    return str(task_id) if task_id else None


def _session_key(event: GatedEvent) -> str | None:
    session_id = event.payload.get("session_id")
    if session_id:
        return str(session_id)
    if event.kind == KIND_SESSION_STARTED:
        return str(event.ref.get("pk") or "")
    return None


def _valid_beads_token(token: str) -> str:
    low = token.strip("`.,;:!?\"'()[]{}").lower()
    prefix, sep, suffix = low.partition("-")
    if not sep or prefix in _NON_BEADS_PREFIXES or _NON_BEADS_SUFFIX_RE.match(suffix):
        return ""
    return low


def _event_quest_tokens(event: GatedEvent) -> tuple[set[str], set[str], set[str]]:
    """Extract (feature_branches, issue_ids, session_refs) from one event."""
    payload = event.payload or {}
    branches: set[str] = set()
    issues: set[str] = set()
    refs: set[str] = set()

    raw_branch = str(payload.get("git_branch") or payload.get("branch") or "").strip().lower()
    if raw_branch and raw_branch not in DEFAULT_GIT_BRANCHES:
        branches.add(raw_branch)

    raw_issue = str(payload.get("issue_id") or payload.get("beads_id") or "").strip().lower()
    if raw_issue:
        issues.add(re.sub(r"\.\d+$", "", raw_issue))

    text = str(payload.get("text") or "")
    if text and not is_machine_wrapper(text):
        p_branches: set[str] = set()
        p_issues: set[str] = set()
        p_refs: set[str] = set()
        for m in _BRANCH_TEXT_RE.finditer(text):
            token = m.group(0).rstrip(".,;:!?)\"'`").lower()
            if token and token not in DEFAULT_GIT_BRANCHES and not _FILE_EXT_RE.search(token):
                p_branches.add(token)
        for m in _KANBAN_ID_RE.finditer(text):
            p_issues.add(m.group(0).lower())
        for m in _BEADS_HASH_RE.finditer(text):
            clean = _valid_beads_token(m.group(1))
            if clean:
                p_issues.add(clean)
        for m in _BEADS_SUBTASK_RE.finditer(text):
            clean = _valid_beads_token(m.group(1))
            if clean:
                p_issues.add(clean)
        for m in _BEADS_CMD_RE.finditer(text):
            clean = _valid_beads_token(m.group(1))
            if clean:
                p_issues.add(clean)
        for m in _SESSION_REF_RE.finditer(text):
            p_refs.add(m.group(0).lower())
        # Digest/status summaries enumerate multiple unrelated sessions or issues; skip prose glue.
        if len(p_refs) < 2 and (len(p_branches) + len(p_issues)) < 3:
            branches.update(p_branches)
            issues.update(p_issues)
            refs.update(p_refs)
    return branches, issues, refs


def _split_idle_directory_session(
    raw_key: str, ordered: Sequence[GatedEvent]
) -> tuple[list[tuple[str, list[GatedEvent]]], bool]:
    """Split directory-grouped logs on a >= 6h post-completion idle gap unless sharing quest tokens."""
    segments: list[list[GatedEvent]] = [[]]
    seg_branches: list[set[str]] = [set()]
    seg_issues: list[set[str]] = [set()]
    prev_msg_ts: float | None = None
    saw_goal = False
    saw_reply = False

    for ev in ordered:
        branches, issues, _refs = _event_quest_tokens(ev)
        if ev.kind == KIND_MESSAGE_USER:
            text = str((ev.payload or {}).get("text") or "")
            if text and not is_machine_wrapper(text):
                if (
                    prev_msg_ts is not None
                    and (ev.ts - prev_msg_ts) >= IDLE_SPLIT_SECONDS
                    and saw_goal
                    and saw_reply
                    and not is_procedural_rubber_stamp(text)
                ):
                    shared = (seg_branches[-1] & branches) or (seg_issues[-1] & issues)
                    if not shared:
                        segments.append([])
                        seg_branches.append(set())
                        seg_issues.append(set())
                        saw_goal = False
                        saw_reply = False
                if not is_procedural_rubber_stamp(text):
                    saw_goal = True
                prev_msg_ts = ev.ts
        elif ev.kind == KIND_MESSAGE_ASSISTANT:
            text = str((ev.payload or {}).get("text") or "")
            if text and not is_machine_wrapper(text):
                if saw_goal:
                    saw_reply = True
                prev_msg_ts = ev.ts

        segments[-1].append(ev)
        seg_branches[-1].update(branches)
        seg_issues[-1].update(issues)

    non_empty = [seg for seg in segments if seg]
    if len(non_empty) <= 1:
        return [(raw_key, list(ordered))], False
    return [(f"{raw_key}#q{i}", seg) for i, seg in enumerate(non_empty, start=1)], True


def session_quest_groups(events: Sequence[GatedEvent]) -> dict[str, list[GatedEvent]]:
    """Group session events into coherent quests: 6h directory splits and <= 14d continuations."""
    raw_buckets: dict[str, list[GatedEvent]] = {}
    for ev in events:
        if ev.kind in MESSAGE_KINDS or ev.kind == KIND_SESSION_STARTED:
            key = _session_key(ev)
            if key:
                raw_buckets.setdefault(key, []).append(ev)
    if not raw_buckets:
        return {}

    seg_events: dict[str, list[GatedEvent]] = {}
    seg_raw_key: dict[str, str] = {}
    raw_to_segs: dict[str, list[str]] = {}
    was_split_raw: set[str] = set()

    for raw_key, group in raw_buckets.items():
        ordered = sorted(group, key=lambda ev: (ev.ts, ev.id))
        dir_grouped = raw_key.startswith(("claude-code:", "jsonl:")) or any(
            str((ev.payload or {}).get("harness") or "") in {"claude-code", "jsonl"}
            for ev in ordered
        )
        if dir_grouped:
            pieces, did_split = _split_idle_directory_session(raw_key, ordered)
        else:
            pieces, did_split = [(raw_key, ordered)], False
        if did_split:
            was_split_raw.add(raw_key)
        for seg_key, rows in pieces:
            seg_events[seg_key] = rows
            seg_raw_key[seg_key] = raw_key
            raw_to_segs.setdefault(raw_key, []).append(seg_key)

    seg_start = {k: min(ev.ts for ev in rows) for k, rows in seg_events.items()}
    seg_end = {k: max(ev.ts for ev in rows) for k, rows in seg_events.items()}
    wrapper_segs: set[str] = set()
    for seg_key, rows in seg_events.items():
        first_user = next(
            (
                str((ev.payload or {}).get("text") or "")
                for ev in rows
                if ev.kind == KIND_MESSAGE_USER and str((ev.payload or {}).get("text") or "").strip()
            ),
            "",
        )
        if first_user and is_machine_wrapper(first_user):
            wrapper_segs.add(seg_key)

    uf = _UnionFind()
    span: dict[str, tuple[float, float]] = {}
    comp_events = {k: len(rows) for k, rows in seg_events.items()}
    comp_segs = {k: 1 for k in seg_events}
    for k in seg_events:
        uf.find(k)
        span[k] = (seg_start[k], seg_end[k])

    def try_union(left: str, right: str) -> None:
        rl, rr = uf.find(left), uf.find(right)
        if rl == rr:
            return
        lo = min(span[rl][0], span[rr][0])
        hi = max(span[rl][1], span[rr][1])
        if (hi - lo) > MAX_QUEST_SPAN_SECONDS:
            return
        total_events = comp_events[rl] + comp_events[rr]
        total_segs = comp_segs[rl] + comp_segs[rr]
        uf.union(rl, rr)
        root = uf.find(rl)
        span[root] = (lo, hi)
        comp_events[root] = total_events
        comp_segs[root] = total_segs

    def try_heuristic_union(left: str, right: str) -> None:
        rl, rr = uf.find(left), uf.find(right)
        if rl == rr:
            return
        if (comp_segs[rl] + comp_segs[rr]) > MAX_QUEST_SEGMENTS:
            return
        if (comp_events[rl] + comp_events[rr]) > MAX_QUEST_EVENTS:
            return
        try_union(rl, rr)

    branch_owners: dict[str, list[str]] = {}
    issue_owners: dict[str, list[str]] = {}
    ref_owners: dict[str, list[str]] = {}
    long_raw_ids = {
        raw for raw in raw_buckets
        if len(raw) >= 12 and not raw.startswith(("claude-code:", "jsonl:"))
    }

    for seg_key, rows in seg_events.items():
        raw_key = seg_raw_key[seg_key]
        is_wrapper = seg_key in wrapper_segs
        for ev in rows:
            parent_session = str((ev.payload or {}).get("parent_session_id") or "")
            if ev.kind == KIND_SESSION_STARTED and parent_session:
                for p_seg in raw_to_segs.get(parent_session, ()):
                    if seg_raw_key[p_seg] != raw_key or raw_key not in was_split_raw:
                        try_union(seg_key, p_seg)
            if is_wrapper:
                continue
            branches, issues, refs = _event_quest_tokens(ev)
            for b in branches:
                branch_owners.setdefault(b, []).append(seg_key)
            for iss in issues:
                issue_owners.setdefault(iss, []).append(seg_key)
            for ref in refs:
                ref_owners.setdefault(ref, []).append(seg_key)
            text = str((ev.payload or {}).get("text") or "")
            if text and not is_machine_wrapper(text):
                low_text = text.lower()
                matched_raws = [
                    cand_raw for cand_raw in long_raw_ids
                    if cand_raw != raw_key and cand_raw.lower() in low_text
                ]
                if len(matched_raws) == 1:
                    for target_seg in raw_to_segs.get(matched_raws[0], ()):
                        if target_seg not in wrapper_segs:
                            try_heuristic_union(seg_key, target_seg)
        if (
            not is_wrapper
            and len(raw_key) >= 12
            and raw_key not in was_split_raw
            and not raw_key.startswith(("claude-code:", "jsonl:"))
        ):
            ref_owners.setdefault(raw_key.lower(), []).append(seg_key)

    for owners_map in (branch_owners, issue_owners, ref_owners):
        for seg_list in owners_map.values():
            uniq = sorted(set(seg_list), key=lambda k: (seg_start[k], k))
            if len(uniq) < 2 or len(uniq) > MAX_QUEST_SEGMENTS:
                continue
            if sum(len(seg_events[k]) for k in uniq) > MAX_QUEST_EVENTS:
                continue
            anchor = uniq[0]
            for other in uniq[1:]:
                try_heuristic_union(anchor, other)

    components: dict[str, list[str]] = {}
    for seg_key in seg_events:
        components.setdefault(uf.find(seg_key), []).append(seg_key)

    grouped: dict[str, list[GatedEvent]] = {}
    for members in components.values():
        canonical = min(members, key=lambda k: (seg_start[k], k))
        merged = [ev for k in members for ev in seg_events[k]]
        merged.sort(key=lambda ev: (ev.ts, ev.id))
        grouped[canonical] = merged
    return grouped


def _label_for(events: Sequence[GatedEvent]) -> str:
    """The best human-meaningful gated text in the thread, if any."""
    for event in events:
        text = event.payload.get("text")
        if isinstance(text, str):
            cleaned = " ".join(text.split())
            if len(cleaned) >= 8:
                return cleaned[:90]
    for event in events:
        if event.subject:
            return event.subject[:90]
    return events[0].kind if events else ""


def build_threads(events: Iterable[GatedEvent]) -> list[Thread]:
    """Group gated events into task families, quest-linked session lineages and shared subjects."""
    gated = require_gated(events, stage="threads")

    tasks = _UnionFind()

    for event in gated:
        if event.kind == KIND_TASK_LINK:
            parent = str(event.payload.get("parent_id") or "")
            child = str(event.payload.get("child_id") or "")
            if parent and child:
                tasks.union(parent, child)
        elif event.kind in TASK_KINDS:
            key = _task_key(event)
            if key:
                tasks.find(key)

    task_groups: dict[str, list[GatedEvent]] = {}
    entity_groups: dict[str, list[GatedEvent]] = {}
    session_groups = session_quest_groups(gated)

    for event in gated:
        if event.kind == KIND_TASK_LINK:
            continue
        if event.kind in TASK_KINDS:
            key = _task_key(event)
            if key:
                task_groups.setdefault(tasks.find(key), []).append(event)
                continue
        if event.kind in MESSAGE_KINDS or event.kind == KIND_SESSION_STARTED:
            continue
        if event.kind in {KIND_CRON_STARTED, KIND_CRON_FINISHED}:
            subject = event.subject or str(event.payload.get("job_id") or "")
            if subject:
                entity_groups.setdefault(f"cron:{subject}", []).append(event)
                continue
        if event.kind.startswith("skill.") and event.subject:
            entity_groups.setdefault(f"skill:{event.subject}", []).append(event)

    threads: list[Thread] = []
    for family, group in task_groups.items():
        threads.append(_thread("task", family, group))
    for lineage, group in session_groups.items():
        threads.append(_thread("session", lineage, group))
    for key, group in entity_groups.items():
        threads.append(_thread("entity", key, group))

    threads = [thread for thread in threads if thread.size >= 3]
    threads.sort(key=lambda thread: (-thread.score[0], -thread.score[1], -thread.score[2], thread.id))
    return threads


def _thread(kind: str, key: str, group: Sequence[GatedEvent]) -> Thread:
    ordered = sorted(group, key=lambda event: (event.ts, event.id))
    label = _label_for(ordered)
    has_text = any(
        isinstance(event.payload.get("text"), str) and len(str(event.payload.get("text"))) >= 8
        for event in ordered
    )
    completed = any(
        (event.kind == KIND_TASK_FINISHED)
        or (event.kind == KIND_TASK_STATUS and str(event.payload.get("kind")) == "completed")
        for event in ordered
    )
    return Thread(
        completed=completed,
        id=make_event_id("thread", kind, ordered[0].ts, {"key": key}),
        kind=kind,
        key=key,
        label=label,
        event_ids=tuple(event.id for event in ordered),
        start=ordered[0].ts,
        end=ordered[-1].ts,
        has_text=has_text,
        size=len(ordered),
    )


def thread_index(threads: Sequence[Thread]) -> dict[str, Thread]:
    """event id -> thread."""
    index: dict[str, Thread] = {}
    for thread in threads:
        for event_id in thread.event_ids:
            index[event_id] = thread
    return index


def beats_by_thread(beats: Sequence[Beat], threads: Sequence[Thread]) -> dict[str, list[Beat]]:
    index = thread_index(threads)
    grouped: dict[str, list[Beat]] = {}
    for beat in beats:
        thread = next((index[event_id] for event_id in beat.event_ids if event_id in index), None)
        if thread is None:
            continue
        grouped.setdefault(thread.id, []).append(beat)
    return grouped


# --------------------------------------------------------------------------- #
# causation
# --------------------------------------------------------------------------- #


def _event_rank(event: GatedEvent) -> int | None:
    if event.kind == KIND_TASK_CREATED:
        return LIFECYCLE_RANK["created"]
    if event.kind == KIND_TASK_CLAIMED:
        return LIFECYCLE_RANK["claimed"]
    if event.kind == KIND_TASK_STATUS:
        return LIFECYCLE_RANK.get(str(event.payload.get("kind") or ""), None)
    if event.kind == KIND_TASK_FINISHED:
        return LIFECYCLE_RANK["completed"]
    return None


def causal_check(
    role_order: Sequence[str],
    roles: Mapping[str, str],
    beats: Sequence[Beat],
    index: Mapping[str, Thread],
    events_by_id: Mapping[str, GatedEvent],
) -> dict[str, Any]:
    """Does each panel follow from the previous one, or is this only a timestamp order?

    A link is verified when both beats belong to the same thread and the later event
    moves that thread forward: for a task, a non-decreasing lifecycle rank; for a
    session, a later timestamp inside the same lineage.
    """
    by_beat = {beat.id: beat for beat in beats}
    links: list[dict[str, Any]] = []
    verified = True
    previous: Beat | None = None
    for role in role_order:
        beat_id = roles.get(role)
        if not beat_id or beat_id not in by_beat:
            continue
        beat = by_beat[beat_id]
        if previous is not None:
            prev_thread = next((index[event_id] for event_id in previous.event_ids if event_id in index), None)
            cur_thread = next((index[event_id] for event_id in beat.event_ids if event_id in index), None)
            same_thread = prev_thread is not None and cur_thread is not None and prev_thread.id == cur_thread.id
            forward = beat.ts >= previous.ts
            detail = "same thread, later in time" if same_thread else "different thread"
            if same_thread and prev_thread is not None and prev_thread.kind == "task":
                prev_ranks = [
                    rank
                    for event_id in previous.event_ids
                    if (event := events_by_id.get(event_id)) is not None
                    if (rank := _event_rank(event)) is not None
                ]
                cur_ranks = [
                    rank
                    for event_id in beat.event_ids
                    if (event := events_by_id.get(event_id)) is not None
                    if (rank := _event_rank(event)) is not None
                ]
                if prev_ranks and cur_ranks and max(cur_ranks) < max(prev_ranks):
                    same_thread = False
                    detail = "lifecycle went backwards"
                elif cur_ranks:
                    detail = "same task thread, lifecycle advanced"
            ok = same_thread and forward
            verified = verified and ok
            links.append(
                {
                    "from": previous.id,
                    "to": beat.id,
                    "verified": ok,
                    "detail": detail,
                }
            )
        previous = beat
    return {"verified": verified and len(links) > 0, "links": links}
