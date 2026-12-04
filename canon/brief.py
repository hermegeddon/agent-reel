"""Thread brief (round 4, R3-F2).

Round 3 wrote panels straight from whatever events the arc happened to select, which is
why a caption had nothing true to say and fell back to provenance. A brief is built
first, from the thread's own gated text:

    goal     what the user asked for (first user message, or the task title/body)
    turns    3-6 key turns (text-bearing events, distinct, spread across the thread)
    outcome  how it ended (completion summary, or the final assistant message)

Every brief line is entailment-checked against the thread's events before it is used, so
the brief cannot introduce a fact the thread does not contain. Captions and dialogue are
then checked against brief *plus* the cited events.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from canon.events import (
    KIND_MESSAGE_ASSISTANT,
    KIND_MESSAGE_TOOL_RESULT,
    KIND_MESSAGE_USER,
    KIND_TASK_COMMENT,
    KIND_TASK_CREATED,
    KIND_TASK_FINISHED,
    KIND_TASK_STATUS,
    KIND_TOOL_CALL,
)
from canon.gate import GatedEvent, require_gated
from canon.series_cast import is_unmapped_label

MIN_GOAL_CHARS = 20
MIN_OUTCOME_CHARS = 20
MIN_TURNS = 3
MAX_TURNS = 6
SHORTLIST_MAX_TURNS = 20

TEXT_KEYS = ("text", "title", "summary", "body", "message")

_MACHINE_WRAPPER_PREFIXES = (
    "[important:",
    "[recent summary",
    "[async delegation",
    "[cron",
    "pulse follow-up ",
    "pulse check ",
    "pulse report ",
    "pulse summary ",
    "<environment_context",
    "<user_instructions",
    "context:",
    "user explicitly authorizes ",
    "system:",
)

#: Every Pulse probe opens "Pulse <kind> p<hex>-<n>." whatever its kind. Matching the
#: probe id keeps a kind this list has never seen ("delivery check", "morning brief",
#: "reminder") from reaching the planner as if the user had typed it.
_PULSE_PROBE_RE = re.compile(r"pulse (?:[a-z-]+ ){1,4}p[0-9a-f]{6,}-\d+\b")

_RUBBER_STAMP_LEAD = (
    r"(?:(?:ok(?:ay)?|alright|cool|nice|great|awesome|sounds good(?: to me)?|"
    r"looks good(?: to me)?|got it|perfect|thanks(?: so much| again)?|thank you(?: so much)?|yes|yeah|yep|sure)"
    r"[\s,!.\u2014-]*)*"
)
_RUBBER_STAMP_CORE = (
    r"(?:please\s+)?(?:"
    r"(?:go\s+ahead(?:\s+and)?\s+)?(?:proceed|continue)|"
    r"go\s+ahead(?:\s+and\s+(?:commit|merge|push|run|do\s+it|proceed|continue)(?:\s*,?\s*(?:commit|merge|push|etc\.?))*)"
    r"(?:\s+before\s+we\s+proceed)?|"
    r"(?:do|ship)\s+it|"
    r"(?:so[,\s]+)?what'?s\s+next\??|"
    r"yes[,\s]+(?:restore\s+them|two\s+commits|do\s+that|go\s+ahead)"
    r")"
)
_RUBBER_STAMP_RE = re.compile(
    rf"^{_RUBBER_STAMP_LEAD}{_RUBBER_STAMP_CORE}(?:\s+before\s+we\s+proceed)?[\s.!?]*$",
    re.IGNORECASE,
)
_RUBBER_STAMP_ONLY_THANKS = re.compile(
    r"^(?:ok(?:ay)?|alright|great|cool|nice|awesome|sounds\s+good|looks\s+good|thanks|thank\s+you)"
    r"(?:[\s,!]+(?:ok(?:ay)?|great|thanks|thank\s+you|so\s+much|to\s+me))*[\s.!]*$",
    re.IGNORECASE,
)
_STEP_NARRATION_RE = re.compile(
    r"^(?:now\s+(?:the|writing|checking|running|building|testing|wiring|moving|switching|updating)\b|"
    r"starting\s+on\s+|next\s*,?\s+(?:i'?ll|let'?s|we)\b|let\s+me\s+(?:check|inspect|look|run)\b)",
    re.IGNORECASE,
)
_SALIENCE_PROBLEM = re.compile(
    r"\b(?:error|fail(?:ed|s|ing|ure)?|broke(?:n)?|bug|stall(?:ed|s)?|slow|blocked|"
    r"mismatch|refused|leak|wrong|missing|why|strange|weird|doesn't|isn't|cannot|can't)\b",
    re.IGNORECASE,
)
_SALIENCE_DISCOVERY = re.compile(
    r"\b(?:turned\s+out|root\s+cause|found|actually|instead|because|wait|hold\s+on|hang\s+on|"
    r"but|yet|however|suspect|replaced|superseded)\b",
    re.IGNORECASE,
)
_SALIENCE_RESULT = re.compile(
    r"\b(?:fixed|passed|passes|green|verified|all\s+\d+|re-ran|shipped|merged|resolved|complete(?:d)?)\b",
    re.IGNORECASE,
)

#: Round 9 / R8-F2: a brief is told from what people said and what the board recorded.
#: A tool call or a tool result is machinery, not story, and putting it in a brief put raw
#: JSON (and a "not_found" receipt) on the page as an aftermath caption.
STORY_KINDS = frozenset(
    {
        KIND_MESSAGE_USER,
        KIND_MESSAGE_ASSISTANT,
        KIND_TASK_CREATED,
        KIND_TASK_COMMENT,
        KIND_TASK_STATUS,
        KIND_TASK_FINISHED,
    }
)
MACHINERY_KINDS = frozenset({KIND_TOOL_CALL, KIND_MESSAGE_TOOL_RESULT})

#: Internal identifiers are not narrative text.
_INTERNAL_ID = re.compile(r"\b(?:local|session|ev|thr|proc)[-_][0-9a-f]{6,}\b")

MAX_NON_FACTUAL_CHARS = 160
MAX_NON_FACTUAL_SENTENCES = 4

_ACK_GREETING = r"(?:(?:hi|hey|hello)(?:[,!.\s]+(?:team|all|folks|there|everyone))?[,!.\s]+)?"
_ACK_PHRASE = (
    r"(?:ack|acknowledged|received|go received|copy(?: that)?|roger(?: that)?|"
    r"understood|noted|got it|makes sense|sounds good|looks good|lgtm|\+1|"
    r"good to know|good to hear|glad to hear(?: (?:it|that))?|great news|awesome news|"
    r"will do|all good|no worries|no problem|np|cheers|"
    r"(?:many )?(?:thanks|thank you|thx|ty)|(?:much )?appreciated|"
    r"(?:i )?appreciate (?:it|that|the update|the note|the heads[- ]up|the info|this)|"
    r"following along|watching this|watching|subscribed)"
)
_ACK_TAIL = (
    r"(?:[,!\s]+(?:again|so much|very much|a lot))?"
    r"(?:[,!\s]+(?:all|team|folks|everyone|here))?"
    r"(?:\s+for (?:"
    r"(?:the )?(?:update|updates|heads[- ]up|follow[- ]?up|note|notes|info|information|"
    r"ping|status|context|summary|sharing|checking|letting me know|looking into (?:it|this))|"
    r"keeping (?:me|us) (?:posted|updated|in the loop)"
    r"))?"
)
_INCIDENTAL_ACK = re.compile(
    rf"^\s*{_ACK_GREETING}{_ACK_PHRASE}{_ACK_TAIL}(?:[,;\s\-\u2014]+{_ACK_PHRASE}{_ACK_TAIL})?[.!\s]*$",
    re.IGNORECASE,
)

#: Whole-text veto for fail-closed post-completion filtering: questions, caveats, blockers,
#: recurrence, negation, and failure/action cues never count as ignorable social chatter.
#: Generic "bug"/"issue"/"problem" stay outside the veto so pure relief ("Glad the bug is
#: behind us") can pass, while any factual claim ("The bug is back.") still fails grammar.
_CAVEAT_OR_CONTRADICTION = re.compile(
    r"\?|\b("
    r"but|however|though|although|except|yet|still|"
    r"(?<!thanks )(?<!thanks, )(?<!thank you )(?<!thank you, )(?<!thx )(?<!ty )again|"
    r"back|returned|reoccur\w*|recur\w*|anymore|instead|unless|until|before|wait|hold|pause|stop|"
    r"reopen\w*|revert\w*|roll\s*back|reject\w*|"
    r"not|never|no\s+longer|doesn't|don't|didn't|isn't|aren't|wasn't|weren't|"
    r"won't|can't|cannot|couldn't|shouldn't|"
    r"frozen|freeze|freezing|hung|hang(?:s|ing)?|stuck|stall(?:ed|s|ing)?|"
    r"deadlock(?:ed)?|wedged|down|offline|outage|crash(?:ed|es|ing)?|"
    r"error(?:s)?|exception|traceback|fail(?:ed|s|ing|ure)?|broke(?:n)?|regression|"
    r"time(?:d)?\s*out|timeout|retry|retries|flaky|mismatch|wrong|missing|denied|refused|"
    r"unresponsive|repro\w*|block(?:ed|ing|er)?|incident|alert|panic|oom|slow|degraded|"
    r"corrupt\w*|leak(?:ed|ing)?|dropped|lost|investigat\w*|verify|verifying|"
    r"needs?\s+to|must|require[sd]?|sign[- ]?off|merge|deploy|release|ship"
    r")\b",
    re.IGNORECASE,
)

_RELIEF_CLOSER = re.compile(
    r"^(?:(?:so|really|very)\s+)?"
    r"(?:glad|happy|relieved|good|great|nice|awesome|wonderful)"
    r"(?:\s+to\s+(?:see|hear))?(?:\s+that)?\s+"
    r"(?:this|that|it|everything|all\s+of\s+(?:this|that)|"
    r"(?:the|this|that)\s+(?:bug|issue|problem|thing|snag|headache|mess|one))"
    r"(?:\s*(?:is|are|'s|'re))?\s+"
    r"(?:(?:finally|all|now)\s+)?"
    r"(?:behind\s+us|over|done|sorted(?:\s+out)?|settled|resolved|fixed|"
    r"cleared(?:\s+up)?|handled|taken\s+care\s+of|wrapped\s+up|all\s+set|"
    r"good\s+to\s+go|put\s+to\s+bed|out\s+of\s+the\s+way|closed|gone)"
    r"(?:[,!\s]+(?:all|team|folks|everyone|guys))?$",
    re.IGNORECASE,
)

_PRAISE_CLOSER = re.compile(
    r"^(?:"
    r"(?:great|good|nice|awesome|fantastic|amazing|solid|stellar|clean|superb|excellent)\s+"
    r"(?:work|job|catch|stuff|effort|save|teamwork)|"
    r"well\s+done|kudos|way\s+to\s+go|nicely\s+done|hats\s+off|bravo|congrats|congratulations"
    r")(?:[,!\s]+(?:all|team|folks|everyone|guys|on\s+(?:this|that)(?:\s+one)?))?$",
    re.IGNORECASE,
)

_FAREWELL_CLOSER = re.compile(
    r"^(?:"
    r"enjoy\s+(?:the\s+rest\s+of\s+)?(?:your|the)\s+(?:day|evening|night|afternoon|morning|weekend)|"
    r"have\s+a\s+(?:great|good|nice|wonderful|restful|lovely)\s+"
    r"(?:day|evening|night|afternoon|morning|weekend|rest\s+of\s+(?:your|the)\s+(?:day|week|weekend))|"
    r"see\s+you\s+(?:all\s+)?(?:tomorrow|monday|next\s+week|later|soon)|"
    r"talk\s+(?:to\s+you\s+)?(?:later|soon|tomorrow)|"
    r"signing\s+off(?:\s+for\s+(?:the\s+day|now|tonight))?|"
    r"good\s*(?:night|evening|weekend)"
    r")(?:[,!\s]+(?:all|team|folks|everyone|guys))?$",
    re.IGNORECASE,
)

_SENTENCE_SPLIT = re.compile(r"[.!?\n;]+")
_CLAUSE_JOINER = re.compile(r"(?:\s+[-\u2014]\s+|\s+and\s+|,\s+)", re.IGNORECASE)


def _strip_decorative_symbols(text: str) -> str:
    return "".join(
        ch for ch in str(text or "") if unicodedata.category(ch) not in {"So", "Sk", "Mn", "Cf"}
    )


def _normalize_comment(text: str) -> str:
    cleaned = _strip_decorative_symbols(text).replace("\u2018", "'").replace("\u2019", "'")
    return " ".join(cleaned.split())


def is_incidental_acknowledgement(text: str) -> bool:
    """True for brief courtesy replies, receipts, or watch-list notes without story substance."""
    clean = _normalize_comment(text)
    if not clean or len(clean) > 100:
        return False
    return bool(_INCIDENTAL_ACK.match(clean))


def _is_non_factual_clause(clause: str) -> bool:
    return bool(
        _INCIDENTAL_ACK.match(clause)
        or _RELIEF_CLOSER.match(clause)
        or _PRAISE_CLOSER.match(clause)
        or _FAREWELL_CLOSER.match(clause)
    )


def _sentence_is_non_factual(sentence: str) -> bool:
    if _is_non_factual_clause(sentence):
        return True
    for match in _CLAUSE_JOINER.finditer(sentence):
        left = sentence[: match.start()].strip(" ,-\u2014")
        right = sentence[match.end() :].strip(" ,-\u2014")
        if left and right and _is_non_factual_clause(left) and _is_non_factual_clause(right):
            return True
    return False


def is_non_factual_chatter(text: str) -> bool:
    """Fail-closed check: True only when ``text`` is purely social closing/courtesy chatter."""
    clean = _normalize_comment(text)
    if not clean:
        return True
    if len(clean) > MAX_NON_FACTUAL_CHARS or _CAVEAT_OR_CONTRADICTION.search(clean):
        return False
    sentences = [part.strip(" ,-\u2014") for part in _SENTENCE_SPLIT.split(clean)]
    sentences = [part for part in sentences if part]
    if not sentences or len(sentences) > MAX_NON_FACTUAL_SENTENCES:
        return False
    return all(_sentence_is_non_factual(sentence) for sentence in sentences)


def _has_contradiction_signal(text: str) -> bool:
    """True when text contains an explicit contradiction, caveat, blocker, or failure cue."""
    clean = _normalize_comment(text)
    return bool(clean and _CAVEAT_OR_CONTRADICTION.search(clean))


_ADMIN_VERB = (
    r"(?:added|logged|noted|recorded|posted|shared|copied|filed|linked|"
    r"updated|archived|put|saved|wrote|captured|summari[sz]ed)"
)
_ADMIN_DOC = (
    r"(?:meeting\s+notes?|stand[- ]?up(?:\s+notes?)?|notes?|changelog|"
    r"release\s+notes?|runbook|wiki|docs?|documentation|retro(?:spective)?|minutes)"
)
_ADMIN_MOD_TOKEN = (
    r"(?!and\b|or\b|because\b|while\b|when\b|where\b|that\b|which\b|who\b|"
    r"after\b|before\b|since\b|so\b|then\b|if\b|as\b)[a-z0-9][a-z0-9'/-]*"
)
_ADMIN_DOC_PHRASE = rf"(?:(?:{_ADMIN_MOD_TOKEN}\s+){{0,3}}{_ADMIN_DOC})"
_ADMIN_PREP_PHRASE = rf"(?:(?:in|into|on|under|for)\s+(?:{_ADMIN_MOD_TOKEN}\s+){{0,4}}{_ADMIN_MOD_TOKEN})"
_ADMIN_SUMMARY_REF = (
    r"(?:"
    r"this|that|it|"
    r"(?:a|the|this|that)\s+"
    rf"(?:{_ADMIN_MOD_TOKEN}\s+){{0,3}}"
    r"(?:summary|recap|update|entry|note|notes|link|bullet|line|resolution|outcome|result)"
    r")"
)
_ADMIN_PASSIVE_VERB = (
    r"(?:updated|synced|refreshed|archived|linked|filed|posted|saved|recorded|logged|shared)"
)
_ADMIN_SENTENCE = re.compile(
    rf"^\s*(?:"
    rf"(?:(?:i|we)\s+)?{_ADMIN_VERB}\s+{_ADMIN_DOC_PHRASE}(?:\s+{_ADMIN_PREP_PHRASE})?"
    rf"|"
    rf"(?:(?:i|we)\s+)?{_ADMIN_VERB}\s+{_ADMIN_SUMMARY_REF}\s+(?:to|in|into|on|under|for)\s+{_ADMIN_DOC_PHRASE}(?:\s+{_ADMIN_PREP_PHRASE})?"
    rf"|"
    rf"{_ADMIN_DOC_PHRASE}\s+(?:(?:were|was|are|is|have\s+been|has\s+been)\s+)?{_ADMIN_PASSIVE_VERB}(?:\s+{_ADMIN_PREP_PHRASE})?"
    rf")\s*$",
    re.IGNORECASE,
)

_ADMIN_DEFECT_GUARD = re.compile(
    r"\b(?:bug|bugs|issue|issues|problem|problems|symptom|symptoms|defect|defects|blank|empty)\b",
    re.IGNORECASE,
)


def _is_admin_sentence(sentence: str) -> bool:
    return bool(
        sentence
        and not _ADMIN_DEFECT_GUARD.search(sentence)
        and _ADMIN_SENTENCE.match(sentence)
    )


def _is_non_material_followup(text: str) -> bool:
    """True only when every sentence in ``text`` is pure social chatter or a plain bookkeeping note."""
    clean = _normalize_comment(text)
    if not clean:
        return True
    if len(clean) > MAX_NON_FACTUAL_CHARS or _has_contradiction_signal(clean):
        return False
    sentences = [part.strip(" ,-\u2014") for part in _SENTENCE_SPLIT.split(clean)]
    sentences = [part for part in sentences if part]
    if not sentences or len(sentences) > MAX_NON_FACTUAL_SENTENCES:
        return False
    return all(_sentence_is_non_factual(sentence) or _is_admin_sentence(sentence) for sentence in sentences)


def materially_changes_outcome(text: str) -> bool:
    """Fail-closed check: True unless every part of a post-completion comment is ignorable
    social chatter or a non-contradictory bookkeeping note (e.g. filing meeting notes)."""
    clean = _normalize_comment(text)
    if not clean:
        return False
    return not _is_non_material_followup(clean)


def looks_like_tool_payload(text: str) -> bool:
    """True when a string is a tool payload rather than prose."""
    clean = (text or "").strip()
    if not clean:
        return False
    if clean[0] in "{[<" or clean.startswith("|"):
        return True
    if clean.count('"') >= 2 and ":" in clean:
        return True
    return False


def is_machine_wrapper(text: str) -> bool:
    """True for synthetic system/cron/pulse/summary prompts injected as user messages."""
    clean = " ".join(str(text or "").split()).lower()
    if not clean:
        return False
    return clean.startswith(_MACHINE_WRAPPER_PREFIXES) or bool(_PULSE_PROBE_RE.match(clean))


def is_procedural_rubber_stamp(text: str) -> bool:
    """True for brief go-ahead or next-step prompts without story substance."""
    clean = _normalize_comment(text)
    if not clean or len(clean) > 140:
        return False
    if _SALIENCE_PROBLEM.search(clean) or _SALIENCE_DISCOVERY.search(clean):
        return False
    return bool(_RUBBER_STAMP_RE.match(clean) or _RUBBER_STAMP_ONLY_THANKS.match(clean))


def is_step_narration(text: str) -> bool:
    """True for short transitional progress breadcrumbs with no concrete result or obstacle."""
    clean = " ".join(str(text or "").split())
    if not clean or len(clean) > 140:
        return False
    if any(ch.isdigit() for ch in clean):
        return False
    if _SALIENCE_PROBLEM.search(clean) or _SALIENCE_RESULT.search(clean):
        return False
    return bool(_STEP_NARRATION_RE.match(clean))


def turn_salience(event: GatedEvent, text: str) -> float:
    """Score how dramatically useful a gated turn is for anchoring a comic panel."""
    clean = " ".join(str(text or "").split())
    if not clean or is_machine_wrapper(clean):
        return -100.0
    score = 0.0
    if _SALIENCE_PROBLEM.search(clean):
        score += 3.0
    if _SALIENCE_DISCOVERY.search(clean):
        score += 2.5
    if _SALIENCE_RESULT.search(clean):
        score += 2.0
    if any(ch.isdigit() for ch in clean):
        score += 1.5
    if "?" in clean or "!" in clean:
        score += 1.0
    if event.kind == KIND_MESSAGE_USER and len(clean) >= 24:
        score += 1.0
    if is_step_narration(clean):
        score -= 4.0
    if is_procedural_rubber_stamp(clean):
        score -= 8.0
    actor = event.actor or event.profile or ""
    if is_unmapped_label(actor):
        score -= 10.0
    return score


def is_story_event(event: GatedEvent) -> bool:
    """May this event's text be used in a brief?"""
    if event.kind in MACHINERY_KINDS or event.kind not in STORY_KINDS:
        return False
    text = event_text(event)
    if is_machine_wrapper(text):
        return False
    if event.kind == KIND_TASK_COMMENT and is_non_factual_chatter(text):
        return False
    return not looks_like_tool_payload(text)


def strip_internal_ids(text: str) -> str:
    """Remove a session/store identifier and leave a readable gap."""
    clean = " ".join(str(text or "").split())
    return " ".join(_INTERNAL_ID.sub("a session", clean).split())


def event_text(event: GatedEvent) -> str:
    """The gated text of an event, if it has any."""
    payload = event.payload or {}
    for key in TEXT_KEYS:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return " ".join(value.split())
    return ""


@dataclass(slots=True)
class BriefTurn:
    event_id: str
    actor: str
    text: str

    def as_dict(self) -> dict[str, str]:
        return {"event_id": self.event_id, "actor": self.actor, "text": self.text}


@dataclass(slots=True)
class ThreadBrief:
    thread_key: str
    kind: str
    goal: str = ""
    turns: tuple[BriefTurn, ...] = ()
    outcome: str = ""
    goal_event_id: str = ""
    outcome_event_id: str = ""
    post_completion_event_ids: tuple[str, ...] = ()
    dropped: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()
    shortlist: tuple[BriefTurn, ...] = ()

    @property
    def ok(self) -> bool:
        return bool(self.goal and self.outcome and len(self.turns) >= MIN_TURNS)

    def fact_lines(self) -> tuple[str, ...]:
        lines = [self.goal] if self.goal else []
        lines.extend(turn.text for turn in self.turns)
        if self.outcome:
            lines.append(self.outcome)
        return tuple(lines)

    def text(self) -> str:
        return "\n".join(self.fact_lines())

    def as_dict(self) -> dict[str, Any]:
        # Round 9 / R8-F4: evidence carries what review needs, not whole paragraphs.
        def short(text: str, limit: int = 160) -> str:
            clean = " ".join(str(text or "").split())
            return clean if len(clean) <= limit else clean[:limit].rstrip() + "\u2026"

        return {
            "thread_key": short(self.thread_key, 80),
            "kind": self.kind,
            "goal": short(self.goal),
            "turns": [
                {"event_id": turn.event_id, "actor": turn.actor, "text": short(turn.text)}
                for turn in self.turns
            ],
            "outcome": short(self.outcome),
            "dropped": list(self.dropped),
            "reasons": list(self.reasons),
            "ok": self.ok,
        }


def _thread_evidence(events: Sequence[GatedEvent]) -> str:
    return "\n".join(
        text for event in events if is_story_event(event) for text in (event_text(event),) if text
    )


_OUTCOME_WORDS = (
    "complete", "completed", "done", "shipped", "fixed", "passed", "green", "result",
    "scored", "against", "shipped", "merged", "delivered", "finished", "verified",
)


def _outcome_score(event: GatedEvent) -> float:
    """How much a message reads like a result (R4-F2)."""
    text = event_text(event).lower()
    words = len(text.split())
    digits = sum(1 for word in text.split() if any(ch.isdigit() for ch in word))
    hits = sum(1 for word in _OUTCOME_WORDS if word in text)
    return digits * 3 + hits * 2 + min(words, 60) / 60.0 + event.ts / 1e12


#: V4 (25/10/26): a chapter tells 16-24 panels, so its brief keeps more turns.
CHAPTER_MAX_TURNS = 14


def _spread(candidates: list[tuple[GatedEvent, str]], limit: int) -> list[tuple[GatedEvent, str]]:
    """Distinct texts sampled evenly from start to end (first and last kept)."""
    if limit <= 0:
        return []
    distinct: list[tuple[GatedEvent, str]] = []
    seen: set[str] = set()
    for event, text in candidates:
        if text.lower() not in seen:
            seen.add(text.lower())
            distinct.append((event, text))
    if len(distinct) <= limit:
        return distinct
    if limit == 1:
        return [distinct[0]]
    step = (len(distinct) - 1) / (limit - 1)
    picked = sorted({round(i * step) for i in range(limit)})
    return [distinct[i] for i in picked]


def _pick_salient_buckets(
    pool: Sequence[tuple[GatedEvent, str]],
    limit: int,
    *,
    seen_text: set[str],
    seen_actor: set[str],
) -> list[tuple[GatedEvent, str]]:
    """Sample highest-salience turns evenly across chronological buckets."""
    if limit <= 0 or not pool:
        return []
    available = [pair for pair in pool if pair[1].lower() not in seen_text]
    if not available:
        return []
    if len(available) <= limit:
        return available

    picked: list[tuple[GatedEvent, str]] = []
    local_seen = set(seen_text)
    local_actors = set(seen_actor)
    n = len(available)
    for bucket_idx in range(limit):
        start = (bucket_idx * n) // limit
        end = max(start + 1, ((bucket_idx + 1) * n) // limit)
        window = [pair for pair in available[start:end] if pair[1].lower() not in local_seen]
        if not window:
            window = [pair for pair in available if pair[1].lower() not in local_seen]
        if not window:
            break

        def rank_key(pair: tuple[GatedEvent, str]) -> tuple[float, int, float]:
            ev, txt = pair
            actor = ev.actor or ev.profile or ""
            new_actor_bonus = 1 if (actor and not is_unmapped_label(actor) and actor not in local_actors) else 0
            return (turn_salience(ev, txt) + 0.5 * new_actor_bonus, new_actor_bonus, -ev.ts)

        best = max(window, key=rank_key)
        picked.append(best)
        local_seen.add(best[1].lower())
        actor = best[0].actor or best[0].profile or ""
        if actor and not is_unmapped_label(actor):
            local_actors.add(actor)
    return picked


def _key_turns(
    events: Sequence[GatedEvent],
    *,
    limit: int = MAX_TURNS,
    required_ids: Iterable[str] = (),
    goal_event_id: str = "",
    outcome_event_id: str = "",
) -> tuple[BriefTurn, ...]:
    """Text-bearing events, distinct, salience-curated across the full thread."""
    candidates = [
        (event, text)
        for event in events
        if is_story_event(event)
        for text in (event_text(event),)
        if len(text) >= 12 and not is_non_factual_chatter(text)
    ]
    if not candidates:
        return ()

    ordered = sorted(candidates, key=lambda pair: (pair[0].ts, pair[0].id))
    by_id = {event.id: (event, text) for event, text in ordered}
    required = {eid for eid in required_ids if eid}

    chosen: list[tuple[GatedEvent, str]] = []
    seen_text: set[str] = set()
    seen_actor: set[str] = set()

    def add_pair(pair: tuple[GatedEvent, str]) -> bool:
        ev, txt = pair
        key = txt.lower()
        if key in seen_text:
            return False
        chosen.append(pair)
        seen_text.add(key)
        actor = ev.actor or ev.profile or ""
        if actor and not is_unmapped_label(actor):
            seen_actor.add(actor)
        return True

    # 1. Keep post-completion material reports visible so later comments cannot crowd them out.
    if required:
        req_pairs: list[tuple[GatedEvent, str]] = []
        req_seen: set[str] = set()
        for event, text in ordered:
            if event.id in required and text.lower() not in req_seen:
                req_seen.add(text.lower())
                req_pairs.append((event, text))
        for pair in req_pairs[-limit:]:
            add_pair(pair)

    # 2. Pin goal and outcome bookends so short strips span the full story.
    for anchor_id in (goal_event_id, outcome_event_id):
        if len(chosen) >= limit:
            break
        if anchor_id and anchor_id in by_id:
            add_pair(by_id[anchor_id])

    # 3. Fill remaining slots from substantive mapped-actor turns across chronological buckets.
    if len(chosen) < limit:
        mapped_substantive = [
            (ev, txt)
            for ev, txt in ordered
            if not is_unmapped_label(ev.actor or ev.profile or "")
            and not is_procedural_rubber_stamp(txt)
        ]
        for pair in _pick_salient_buckets(
            mapped_substantive,
            limit - len(chosen),
            seen_text=seen_text,
            seen_actor=seen_actor,
        ):
            add_pair(pair)

    # 4. Fallback: unmapped substantive turns, then procedural rubber-stamps if a tiny thread needs them.
    if len(chosen) < limit:
        other_substantive = [
            (ev, txt) for ev, txt in ordered if not is_procedural_rubber_stamp(txt)
        ]
        for pair in _pick_salient_buckets(
            other_substantive,
            limit - len(chosen),
            seen_text=seen_text,
            seen_actor=seen_actor,
        ):
            add_pair(pair)

    if len(chosen) < limit:
        for ev, txt in ordered:
            if len(chosen) >= limit:
                break
            add_pair((ev, txt))

    chosen.sort(key=lambda pair: (pair[0].ts, pair[0].id))
    return tuple(
        BriefTurn(event_id=event.id, actor=event.actor or event.profile or "", text=text)
        for event, text in chosen
    )


def entail_brief(
    brief: ThreadBrief,
    events: Iterable[GatedEvent],
    gate: Any,
) -> ThreadBrief:
    """Entailment-check every line of ``brief`` against ``events``, clearing unsupported fields."""
    if gate is None:
        return brief
    rows = require_gated(list(events), stage="brief")
    rows.sort(key=lambda event: event.ts)
    evidence = _thread_evidence(rows)
    haystack = " ".join(evidence.lower().split())

    dropped: list[str] = list(brief.dropped)
    reasons: list[str] = list(brief.reasons)

    def check(line: str, label: str) -> bool:
        if not line:
            return False
        # A brief line is picked verbatim from the thread's gated text, so it is grounded
        # by construction; the model is only asked about a paraphrase. This is what the
        # audit means by "entailment-check every brief fact against the events" - a quote
        # cannot fail that check, and asking the model anyway refused whole briefs.
        if " ".join(line.lower().split()) in haystack:
            return True
        verdict = gate.check(line, evidence, layer="caption")
        if verdict.supported:
            return True
        dropped.append(line)
        reasons.append(f"{label}: {verdict.reason}")
        return False

    if brief.goal and not check(brief.goal, "goal"):
        brief.goal = ""
        brief.goal_event_id = ""
    if brief.outcome and not check(brief.outcome, "outcome"):
        brief.outcome = ""
        brief.outcome_event_id = ""
    brief.turns = tuple(turn for turn in brief.turns if check(turn.text, f"turn {turn.event_id}"))
    brief.shortlist = tuple(turn for turn in brief.shortlist if check(turn.text, f"shortlist {turn.event_id}"))
    brief.dropped = tuple(dropped)
    brief.reasons = tuple(reasons)
    return brief


def build_brief(
    thread_key: str,
    kind: str,
    events: Iterable[GatedEvent],
    *,
    gate: Any | None = None,
    max_turns: int = MAX_TURNS,
) -> ThreadBrief:
    """Build a gated brief, dropping any line the events do not support."""
    rows = require_gated(list(events), stage="brief")
    rows.sort(key=lambda event: event.ts)

    goal = ""
    goal_event_id = ""
    outcome = ""
    outcome_event_id = ""
    post_completion_event_ids: tuple[str, ...] = ()
    turn_rows: Sequence[GatedEvent] = rows
    if kind == "session":
        user_candidates = [
            row
            for row in rows
            if row.kind == KIND_MESSAGE_USER
            and is_story_event(row)
            and len(event_text(row)) >= MIN_GOAL_CHARS
            and not event_text(row).startswith("/")
        ]
        user_row = next(
            (row for row in user_candidates if not is_procedural_rubber_stamp(event_text(row))),
            user_candidates[0] if user_candidates else None,
        )
        if user_row is not None:
            goal = event_text(user_row)
            goal_event_id = user_row.id
        # R4-F2: the outcome is the message that actually says what happened - a result,
        # a number, a completion - not necessarily the last thing said ("Go received").
        candidates = [
            row
            for row in rows
            if row.kind == KIND_MESSAGE_ASSISTANT
            and is_story_event(row)
            and len(event_text(row)) >= MIN_OUTCOME_CHARS
        ]
        outcome_row = max(candidates, key=_outcome_score, default=None)
        if outcome_row is not None:
            outcome = event_text(outcome_row)
            outcome_event_id = outcome_row.id
    else:
        created = next(
            (row for row in rows if row.kind == KIND_TASK_CREATED and is_story_event(row)), None
        )
        goal_row = created
        if goal_row is None or not event_text(goal_row):
            fallback_row = next((row for row in rows if is_story_event(row)), None)
            if fallback_row is not None:
                goal_row = fallback_row
        if goal_row is not None:
            goal = event_text(goal_row)
            goal_event_id = goal_row.id
        recorded_finish = next(
            (
                row
                for row in reversed(rows)
                if (
                    (is_story_event(row) and row.kind == KIND_TASK_FINISHED)
                    or (row.kind == KIND_TASK_STATUS and str((row.payload or {}).get("kind")) == "completed")
                )
                and event_text(row)
            ),
            None,
        )
        if recorded_finish is not None:
            material_later_rows = [
                row
                for row in rows
                if row.ts >= recorded_finish.ts
                and row.id != recorded_finish.id
                and row.kind == KIND_TASK_COMMENT
                and is_story_event(row)
                and materially_changes_outcome(event_text(row))
            ]
            post_completion_event_ids = tuple(row.id for row in material_later_rows)
            contradictions = [
                row for row in material_later_rows if _has_contradiction_signal(event_text(row))
            ]
            if contradictions:
                finished_row = contradictions[-1]
            elif material_later_rows:
                finished_row = material_later_rows[-1]
            else:
                finished_row = recorded_finish
            # Ignore non-material post-completion chatter when picking brief turns too.
            turn_rows = [
                row
                for row in rows
                if not (
                    row.kind == KIND_TASK_COMMENT
                    and row.ts >= recorded_finish.ts
                    and not materially_changes_outcome(event_text(row))
                )
            ]
        else:
            finished_row = next(
                (
                    row
                    for row in reversed(rows)
                    if (is_story_event(row) and row.kind == KIND_TASK_FINISHED)
                    or (row.kind == KIND_TASK_STATUS and str((row.payload or {}).get("kind")) == "completed")
                    or (row.kind == KIND_TASK_COMMENT and is_story_event(row) and event_text(row))
                ),
                None,
            )
        if finished_row is not None:
            outcome = event_text(finished_row)
            outcome_event_id = finished_row.id

    turns = _key_turns(
        turn_rows,
        limit=max_turns,
        required_ids=post_completion_event_ids,
        goal_event_id=goal_event_id,
        outcome_event_id=outcome_event_id,
    )
    shortlist = _key_turns(
        turn_rows,
        limit=max(max_turns, SHORTLIST_MAX_TURNS),
        required_ids=post_completion_event_ids,
        goal_event_id=goal_event_id,
        outcome_event_id=outcome_event_id,
    )

    brief = ThreadBrief(
        thread_key=thread_key,
        kind=kind,
        goal=strip_internal_ids(goal),
        turns=turns,
        outcome=strip_internal_ids(outcome),
        goal_event_id=goal_event_id,
        outcome_event_id=outcome_event_id,
        post_completion_event_ids=post_completion_event_ids,
        shortlist=shortlist,
    )
    if gate is None:
        return brief
    return entail_brief(brief, rows, gate)
