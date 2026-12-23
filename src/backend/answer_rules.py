"""Free checks on an answer's wording, before its claims are checked.

- remove_interpretation(): summing-up and interpretive sentences ("In
  summary, ...", "This suggests ...", "... serves as a powerful example")
  are taken out, and interpretive tails ("..., indicating their divine
  purpose") cut off. The phrases are in data/answer_filler.yaml. The passages
  rarely state these, and the model adds them anyway. A sentence that
  carries a citation is never removed, only flagged; what's left is tidied
  (answer_tidy.py) so no "Additionally," dangles.
- confusable_pairs_in(): which pairs of easily confused things in
  data/confusable_pairs.yaml the answer mentions both sides of, e.g. the
  seer stone and the Urim and Thummim. Their claim check is told to watch
  the links between the two (main.finalize_answer).
"""

import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from src.backend.answer_tidy import (
    capitalise,
    drop_connector,
    filler_config,
    find_references,
    is_cited,
    phrase_pattern,
    source_citations,
)

logger = logging.getLogger(__name__)

PAIRS_FILE = Path(__file__).resolve().parents[2] / "data" / "confusable_pairs.yaml"

_SENTENCE = re.compile(r"[^.!?\n]+(?:[.!?]+[”\"')]*|$)")


@lru_cache(maxsize=1)
def _patterns() -> tuple[re.Pattern | None, re.Pattern | None, re.Pattern | None]:
    """(starts, contains, tails) from data/answer_filler.yaml."""
    config = filler_config()

    def start(phrase: str) -> str:
        # "this suggests" also matches "This promise suggests".
        words = phrase.split(" ", 1)
        if words[0] == "this" and len(words) == 2:
            return r"this\s+(?:[\w’']+\s+)?" + phrase_pattern(words[1])
        return phrase_pattern(phrase)

    def alternation(phrases, form=phrase_pattern) -> str:
        return "|".join(form(p) for p in sorted(phrases, key=len, reverse=True))

    starts = (re.compile(r"^\W*(?:" + alternation(config["starts"], start) + r")\b", re.IGNORECASE)
              if config["starts"] else None)
    contains = (re.compile(r"(?<!\w)(?:" + alternation(config["contains"]) + r")(?!\w)", re.IGNORECASE)
                if config["contains"] else None)
    tails = (re.compile(r",(?P<quote>[”\"’']?)\s*(?:" + alternation(config["tails"]) + r")\b", re.IGNORECASE)
             if config["tails"] else None)
    return starts, contains, tails


@lru_cache(maxsize=1)
def _openers() -> re.Pattern | None:
    """The "openers" of data/answer_filler.yaml: wording at a sentence's start
    that is dropped whether or not the sentence is cited."""
    phrases = sorted(filler_config()["openers"], key=len, reverse=True)
    if not phrases:
        return None
    return re.compile(r"^(?P<lead>\s*[“\"'(]*)(?:" + "|".join(phrase_pattern(p) for p in phrases) + r")\b\s*,?\s*",
                      re.IGNORECASE)


def _drop_opener(sentence: str) -> str:
    """ "It's important to remember that the Lord's servants have taught ..." ->
    "The Lord's servants have taught ...": the rest of the sentence, and its
    citation, stay."""
    openers = _openers()
    match = openers.match(sentence) if openers else None
    if not match or not sentence[match.end():].strip():
        return sentence
    return match["lead"] + capitalise(sentence[match.end():])


@dataclass
class Removal:
    original: str
    replacement: str  # "" when the sentence was removed; == original when only flagged
    flagged: bool = False  # interpretive, but kept: it carries a citation


def _cut_tail(sentence: str, tails: re.Pattern | None) -> tuple[str, bool]:
    """(the sentence without its interpretive tail, whether a tail was left in
    because cutting it would lose a scripture reference)."""
    match = tails.search(sentence) if tails else None
    if not match:
        return sentence, False
    tail = sentence[match.start():]
    citations = source_citations(tail)
    uncited = tail
    for citation in citations:
        uncited = uncited.replace(citation, " ")
    if find_references(uncited):
        return sentence, True
    end = re.search(r"[.!?]+[”\"')]*\s*$", tail)
    kept = sentence[: match.start()].rstrip() + match["quote"]  # 'lady,” highlighting' keeps its ”
    if citations:
        kept += " " + " ".join(citations)
    return kept + (end.group().rstrip() if end else ""), False


def remove_interpretation(answer: str) -> tuple[str, list[Removal]]:
    """The answer without summing-up sentences and interpretive tails, and what was taken out.

    A sentence with a citation is kept (and listed as flagged). Left as it was
    when removing would leave nothing.
    """
    starts, contains, tails = _patterns()
    removals: list[Removal] = []
    lines = []
    first_sentence_of_answer = True
    for line in answer.split("\n"):
        kept: list[str] = []
        changed = False
        removed_before = False
        for match in _SENTENCE.finditer(line):
            sentence = match.group()
            if not sentence.strip():
                kept.append(sentence)
                continue
            trimmed, tail_left = _cut_tail(sentence, tails)
            trimmed = _drop_opener(trimmed)
            interpretive = bool((starts and starts.search(trimmed)) or (contains and contains.search(trimmed)))
            if interpretive and not is_cited(trimmed):
                removals.append(Removal(sentence.strip(), ""))
                changed = removed_before = True
                continue
            opener = starts.search(trimmed) if interpretive and starts else None
            if opener and trimmed[opener.end():].lstrip().startswith(","):
                # "In summary, Alma 32 teaches ...": the citation stays, the opener goes.
                lead = trimmed[: len(trimmed) - len(trimmed.lstrip())]
                trimmed = lead + capitalise(trimmed[opener.end():].lstrip()[1:].lstrip())
                interpretive = False
            if interpretive or tail_left:
                removals.append(Removal(sentence.strip(), sentence.strip(), flagged=True))
            elif trimmed != sentence:
                removals.append(Removal(sentence.strip(), trimmed.strip()))
                changed = True
            if (removed_before or first_sentence_of_answer) and not kept:
                lead = len(trimmed) - len(trimmed.lstrip())
                dropped = drop_connector(trimmed.lstrip())
                if dropped != trimmed.lstrip():
                    trimmed, changed = trimmed[:lead] + dropped, True
            kept.append(trimmed)
            first_sentence_of_answer = False
        lines.append(" ".join(part.strip() for part in kept if part.strip()) if changed else line)
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    if not text:
        return answer, []
    for removal in removals:
        action = "flagged (kept: cited)" if removal.flagged else "cut" if removal.replacement else "removed"
        logger.info("Interpretive wording %s: %r -> %r", action, removal.original, removal.replacement)
    return (text if text != answer.strip() or any(not r.flagged for r in removals) else answer), removals


@dataclass(frozen=True)
class ConfusablePair:
    name: str
    a: tuple[re.Pattern, ...]
    b: tuple[re.Pattern, ...]

    def mentioned_in(self, text: str) -> bool:
        return any(p.search(text) for p in self.a) and any(p.search(text) for p in self.b)


def _phrase(text: str) -> re.Pattern:
    return re.compile(r"(?<!\w)" + re.escape(text).replace(r"\ ", r"\s+") + r"(?!\w)", re.IGNORECASE)


@lru_cache(maxsize=1)
def confusable_pairs(path: Path = PAIRS_FILE) -> tuple[ConfusablePair, ...]:
    try:
        entries = yaml.safe_load(path.read_text(encoding="utf-8"))["pairs"]
    except Exception:
        logger.warning("Couldn't read %s; no answers get the larger claim check.", path, exc_info=True)
        return ()
    return tuple(ConfusablePair(e["name"], tuple(map(_phrase, e["a"])), tuple(map(_phrase, e["b"])))
                 for e in entries)


def confusable_pairs_in(answer: str) -> list[str]:
    """Names of the pairs the answer mentions both sides of."""
    return [pair.name for pair in confusable_pairs() if pair.mentioned_in(answer)]
