"""Free checks on an answer's wording, before its claims are checked.

- remove_interpretation(): summing-up and interpretive sentences ("In
  summary, ...", "This shows that ...") are taken out, and interpretive
  tails ("..., indicating their divine purpose") cut off. The passages
  rarely state these, and the model adds them anyway.
- confusable_pairs_in(): which pairs of easily confused things in
  data/confusable_pairs.yaml the answer mentions both sides of, e.g. the
  seer stone and the Urim and Thummim. Those answers get the larger
  claim-check model (main.finalize_answer).
"""

import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

PAIRS_FILE = Path(__file__).resolve().parents[2] / "data" / "confusable_pairs.yaml"

# A sentence that only sums up or interprets: dropped whole.
_SUMMING_UP = re.compile(
    r"^\W*(?:in summary|in conclusion|to summarize|overall|"
    r"this (?:\w+ )?(?:shows|emphasizes|emphasises|highlights|demonstrates|illustrates|underscores|"
    r"reminds us|teaches us|means that))\b",
    re.IGNORECASE,
)
# An interpretive tail on a sentence: cut from the comma to the sentence's end.
_TAIL = re.compile(
    r",\s*(?:indicating|highlighting the importance of|showing that|emphasizing|emphasising|"
    r"underscoring|demonstrating)\b[^.!?]*",
    re.IGNORECASE,
)
_SENTENCE = re.compile(r"[^.!?\n]+(?:[.!?]+[”\"')]*|$)")


@dataclass
class Removal:
    original: str
    replacement: str  # "" when the sentence was removed


def remove_interpretation(answer: str) -> tuple[str, list[Removal]]:
    """The answer without summing-up sentences and interpretive tails, and what was taken out.

    Left as it was when that would leave nothing."""
    removals: list[Removal] = []
    lines = []
    for line in answer.split("\n"):
        kept, before = [], len(removals)
        for match in _SENTENCE.finditer(line):
            sentence = match.group()
            if _SUMMING_UP.search(sentence):
                removals.append(Removal(sentence.strip(), ""))
                continue
            trimmed = _TAIL.sub("", sentence)
            if trimmed != sentence:
                removals.append(Removal(sentence.strip(), trimmed.strip()))
            kept.append(trimmed)
        lines.append("".join(kept).strip() if len(removals) > before else line)
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    if not removals or not text:
        return answer, []
    for removal in removals:
        logger.info("Interpretive wording %s: %r -> %r", "cut" if removal.replacement else "removed",
                    removal.original, removal.replacement)
    return text, removals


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
    except Exception:  # noqa: BLE001 - without the list, nothing is escalated
        logger.warning("Couldn't read %s; no answers get the larger claim check.", path, exc_info=True)
        return ()
    return tuple(ConfusablePair(e["name"], tuple(map(_phrase, e["a"])), tuple(map(_phrase, e["b"])))
                 for e in entries)


def confusable_pairs_in(answer: str) -> list[str]:
    """Names of the pairs the answer mentions both sides of."""
    return [pair.name for pair in confusable_pairs() if pair.mentioned_in(answer)]
