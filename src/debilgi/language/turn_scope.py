"""A physical preceding span, not a second message or new proof.

The existing statement and question readers operate on their own spans.  An
in-message statement is still an observation of the very same Event, speaker,
time and root.  Only this exact preceding span may pass the current-event
exclusion; a question cannot thereby prove itself.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256

from debilgi.language.entities import render_message_content


@dataclass(frozen=True, slots=True)
class PrecedingSpan:
    source_event_id: str
    source_digest: str
    end: int
    question_start: int
    prefix: str
    question: str

    @property
    def receipt(self) -> str:
        return f"turn-prefix:{self.source_digest}:0:{self.end}:{self.question_start}"

    def text_view(self, event, *, question=False):
        # A local reading view only; the Event journal retains the original
        # payload and there is never another timestamp or observation root.
        return replace(event, payload={**event.payload, "content": (
            self.question if question else self.prefix)})


def preceding_span(event, *, rejected=None) -> PrecedingSpan | None:
    from debilgi.config import thought_turn_scope_enabled
    from debilgi.language import reading_budget
    from debilgi.language.generative_planner import proposition_sentences
    from debilgi.language.structured_utterance import _QUOTE_TOKENS, analyze_structured_utterance

    if not thought_turn_scope_enabled() or event.payload.get("author_is_bot"):
        return None
    raw = event.payload.get("content")
    if not isinstance(raw, str):
        return None
    parts = proposition_sentences(raw)
    if len(parts) < 2 or not parts[-1].endswith("?"):
        return None

    def refuse(reason):
        if rejected is not None:
            rejected.append(reason)
        return None

    if event.payload.get("unread_fragments") or not reading_budget.readable(event.payload):
        return refuse("source_unread_or_admission_rejected")
    # The last sentence must occur literally at the source's end.
    question = parts[-1]
    start = len(raw.rstrip()) - len(question)
    if raw[start:start+len(question)] != question:
        return refuse("not_exact_question_span")
    end = len(raw[:start].rstrip())
    prefix = raw[:end]
    if not prefix or "?" in prefix or not prefix.endswith((".", "!", "…")):
        return refuse("preceding_question_or_uncertain_boundary")
    # Native sentence readers can discard delimiters on isolation, making
    # quoted/nested content appear as a standalone assertion. Until their
    # per-clause scope has a certificate, do not open the current-event
    # cutoff on any such source. The original whole input remains native.
    if any(ch in _QUOTE_TOKENS or ch in "()[]{}`" for ch in raw):
        return refuse("unproved_quoted_or_group_scope")
    if not reading_budget.readable({**event.payload, "content": prefix}):
        return refuse("prefix_admission_rejected")
    rendered = render_message_content(question, event.payload).strip()
    structure = analyze_structured_utterance(rendered)
    if (not structure.clauses
            or not all(c.clause_kind == "question" for c in structure.clauses)):
        return refuse("question_span_not_read_as_question")
    return PrecedingSpan(event.event_id, sha256(raw.encode()).hexdigest(),
                         end, start, prefix, question)
