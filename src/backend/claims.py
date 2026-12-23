"""Checks every claim in an answer against the passages it used.

After the answer is written (and its scripture references checked, see
citations.py), one call to a small model looks at each sentence of the
answer next to the passages the answer drew on, and labels it:

    S  supported: everything it states is in the passages
    N  no claim: a greeting, transition, invitation to pray, the reminder
       that this isn't an official Church resource, a suggested question
    U  unsupported: something in it isn't in the passages; the model gives
       the sentence rewritten to say only what the passages support, or ""
       when nothing in it is

A sentence that links two distinct things ("the stones were the Urim and
Thummim") is supported only if one passage makes that link; stitched
together from two passages, it's U and the link is dropped.

Unsupported sentences are replaced or removed (each change logged). When
more than half the claims had to be removed outright (nothing in them is
supported), or no claim was supported as written, the whole answer is
replaced by the "couldn't find this" reply. A sentence narrowed to what the
passages say doesn't count against the answer: the passages do answer it. An answer whose claims all passed is marked
verified, which the UI shows as "Verified against sources".

The check never blocks an answer: if the call fails or times out it's tried
once more, and if that fails too the answer is returned as written, marked
as not fully verified (the UI asks the reader to check the sources).
"""

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from src.backend.answer_tidy import drop_connector, fit_rewrite

logger = logging.getLogger(__name__)

NOT_FOUND = "I couldn't find this in the sources I have."
CHECK_TIMEOUT_SECONDS = 8.0
# A check that fails or times out is tried once more before giving up.
CHECK_ATTEMPTS = 2

CHECK_PROMPT = """You check an answer about Latter-day Saint teachings against the reference passages it was based on.

For each numbered sentence of the answer, decide:
S - supported: every fact in it (names, dates, numbers, places, events, quotations, scripture
    references, teachings) is stated in the passages or follows directly from them.
N - no factual claim: a greeting, thanks, transition, encouragement, an invitation to pray or
    ponder, a reminder that personal prayer and the Holy Spirit witness truth, a note that this
    is not an official Church resource, a suggested question, or a statement that the sources
    don't cover something.
U - unsupported: anything in it is not in the passages, or goes beyond or contradicts them.

Links between things: when a sentence says two distinct things are the same, or connects them
("the stones were the Urim and Thummim", "the seer stone was used to translate the plates", "X
was given as Y"), that link must be stated in ONE passage. If one passage mentions the first thing
and another the second, and none connects them, the sentence is U even if each part is supported:
fix it by dropping the link and keeping what a single passage says about each. The same goes for
a sentence that, read with the sentences before it, presents a different thing as part of what
the answer is about (in an answer about the 16 stones, "Additionally, these two stones will be
given unto thee" when no passage says those two are among the 16): U, fix "".

These are U too, even when the rest of the sentence is supported:
- Added interpretation or purpose: "...(Ether 3:24), indicating their divine purpose in revealing
  truth" when the passage only quotes the verse. Fix: drop the added part.
- Extra details: "...interactions with the Lord and the preparation of the Jaredite people" when
  no passage mentions the preparation. Fix: drop the extra detail.
- Two distinct things linked when no ONE passage links them: "the Urim and Thummim, which
  included interpreters", "the seer stone was the Urim and Thummim". Fix: what one passage says.
- A scripture reference attached to an idea its passage doesn't pair it with: "the desire to
  believe lets the word take root (Alma 32:21)" when the passage gives Alma 32:21 for something
  else. Fix: drop the reference.
- A step past the passage: "pray to know the truth of the Book of Mormon" when the passage says
  "ask God ... if these things are not true". Fix: the passage's own wording.
- A summing-up conclusion no passage draws ("In summary, faith is an active principle that...").

For each U sentence, give "fix": the sentence rewritten to state only what the passages support,
keeping its wording and tone as far as possible, or "" if nothing in it is supported.
Each passage starts with its source's name. Naming a listed source ("Gospel Topics explains",
"(Institute Manual: 1 Nephi 4:10)") is fine and never makes a sentence U; keep such names in fixes.
Judge only against the passages, never against your own knowledge."""


# Added for an answer that mentions both sides of an easily confused pair
# (data/confusable_pairs.yaml), which the small model otherwise lets through.
WATCH_NOTE = """

This answer mentions both sides of things often confused: {pairs}. Any sentence that connects or
equates the two sides, or presents one as part of the other, is U unless ONE passage makes that
exact link."""


class SentenceVerdict(BaseModel):
    n: int = Field(description="the sentence number")
    v: Literal["S", "N", "U"]
    fix: str = Field(default="", description='for U only: the supported rewrite, or ""')


class Verdicts(BaseModel):
    sentences: list[SentenceVerdict]


@dataclass
class ClaimChange:
    sentence: str
    replacement: str  # "" when removed


@dataclass
class ClaimCheck:
    answer: str
    supported: int = 0
    unsupported: int = 0
    changes: list[ClaimChange] = field(default_factory=list)
    declined: bool = False  # replaced by the "couldn't find this" reply
    checked: bool = False  # False when the check couldn't run
    failed: bool = False  # the check was tried and failed every time: shown as not fully verified
    seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def verified(self) -> bool:
        """Every claim was supported as written (and there was at least one)."""
        return self.checked and not self.declined and self.supported > 0 and self.unsupported == 0


# A sentence ends at . ! or ? (and any closing quote or bracket), then a space
# and a capital letter or an opening quote/bracket, so "1 Ne. 5:13" and
# "600 B.C. in" aren't cut, nor is a name at an initial ("Jeffrey R. Holland").
_SENTENCE_END = re.compile(r"(?:(?<!\b[A-Z])\.|[!?])[”\"')]*(\s+)(?=[“\"(A-Z])")


def split_sentences(answer: str) -> list[tuple[int, int]]:
    """(start, end) of each sentence; a line (e.g. a list item) is never joined to the next."""
    spans = []
    for line in re.finditer(r"[^\n]+", answer):
        start = line.start()
        for end_match in _SENTENCE_END.finditer(line.group()):
            end = line.start() + end_match.start(1)
            if answer[start:end].strip():
                spans.append((start, end))
            start = line.start() + end_match.end(1)
        if answer[start: line.end()].strip():
            spans.append((start, line.end()))
    return spans


def declined(answer: str) -> bool:
    return NOT_FOUND.lower().rstrip(".") in answer.lower()


async def check_claims(answer: str, passages: list[str], model, suggestion: str | None = None,
                       prompt: str = CHECK_PROMPT, timeout: float | None = None,
                       watch: list[str] | None = None) -> ClaimCheck:
    """Check the answer's sentences against the passages (see the module docstring).

    model: a chat model (temperature 0). suggestion: a related question for
    the "couldn't find this" reply if the answer has to be replaced. prompt
    and timeout (seconds a try may take; CHECK_TIMEOUT_SECONDS by default)
    are for the larger model and the eval's judge. watch: names of easily
    confused pairs the answer mentions ("the seer stone / the Urim and
    Thummim"): the check is told to look hard at links between them.
    """
    result = ClaimCheck(answer=answer)
    spans = split_sentences(answer)
    if not spans or not passages or declined(answer):
        return result
    numbered_passages = "\n\n".join(f"[P{i}]\n{text}" for i, text in enumerate(passages, start=1))
    numbered_sentences = "\n".join(f"{n}. {answer[s:e].strip()}" for n, (s, e) in enumerate(spans, start=1))
    messages = [
        ("system", prompt),
        ("human", f"Passages:\n{numbered_passages}\n\nAnswer sentences:\n{numbered_sentences}"
                  + (WATCH_NOTE.format(pairs="; ".join(watch)) if watch else "")),
    ]
    started = time.perf_counter()
    checker = model.with_structured_output(Verdicts, include_raw=True)
    for attempt in range(1, CHECK_ATTEMPTS + 1):
        try:
            response = await asyncio.wait_for(checker.ainvoke(messages), timeout=timeout or CHECK_TIMEOUT_SECONDS)
            verdicts: Verdicts | None = response["parsed"]
            if verdicts is None:
                raise ValueError(f"unparseable claim check: {response.get('parsing_error')}")
            break
        except Exception:
            if attempt < CHECK_ATTEMPTS:
                logger.info("Claim check attempt %d failed; trying again.", attempt, exc_info=True)
                continue
            result.seconds = time.perf_counter() - started
            result.failed = True
            logger.warning("Claim check failed %d times (%.1fs); answer shown as not fully verified.",
                           CHECK_ATTEMPTS, result.seconds, exc_info=True)
            return result
    result.seconds = time.perf_counter() - started
    usage = getattr(response["raw"], "usage_metadata", None) or {}
    result.input_tokens, result.output_tokens = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
    result.checked = True

    by_number = {v.n: v for v in verdicts.sentences}
    edits = []
    for n, (start, end) in enumerate(spans, start=1):
        verdict = by_number.get(n)
        if verdict is None or verdict.v == "N":
            continue
        if verdict.v == "S":
            result.supported += 1
            continue
        result.unsupported += 1
        sentence = answer[start:end].strip()
        # Capitalised, with its full stop and its source's name (answer_tidy.fit_rewrite):
        # "...(Gospel Topics). the Word of Wisdom encourages..." can't happen.
        replacement = fit_rewrite(sentence, verdict.fix)
        edits.append((start, end, replacement))
        result.changes.append(ClaimChange(sentence, replacement))
        logger.info("Unsupported claim %s: %r -> %r", "rewritten" if replacement else "removed", sentence, replacement)

    removed = sum(1 for change in result.changes if not change.replacement)
    claims = result.supported + result.unsupported
    if removed > claims / 2 or (claims and not result.supported):
        result.declined = True
        result.answer = not_found_reply(suggestion)
        logger.info("Answer replaced by the not-found reply: %d of %d claims removed, %d supported as written.",
                    removed, claims, result.supported)
        return result
    edits = _drop_dangling_connectors(answer, spans, edits)
    text = answer
    for start, end, replacement in sorted(edits, reverse=True):
        text = text[:start] + replacement + text[end:]
    # Tidy what removals leave behind: doubled spaces, empty lines, a space before punctuation.
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"(?m)^[ \t]+(?=\S)", lambda m: m.group() if text[m.end()] in "-*0123456789" else "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    result.answer = text.strip()
    return result


def _drop_dangling_connectors(answer: str, spans: list[tuple[int, int]],
                              edits: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """The edits, plus one per sentence left opening with "Additionally," (or
    the like) after the sentence before it on its line was removed: that
    opener now points at nothing (answer_tidy.drop_connector)."""
    by_start = {start: replacement for start, _, replacement in edits}
    extra = []
    line_start, removed_before, kept_before = -1, False, False
    for start, end in spans:
        this_line = answer.rfind("\n", 0, start)
        if this_line != line_start:
            line_start, removed_before, kept_before = this_line, False, False
        text = by_start.get(start, answer[start:end])
        if not text:
            removed_before = True
            continue
        if removed_before and not kept_before and (dropped := drop_connector(text)) != text:
            if start in by_start:
                by_start[start] = dropped
            else:
                extra.append((start, end, dropped))
        kept_before = True
    return [(start, end, by_start[start]) for start, end, _ in edits] + extra


def not_found_reply(suggestion: str | None = None) -> str:
    if suggestion:
        return f"{NOT_FOUND} You could try asking about {suggestion} instead."
    return NOT_FOUND
