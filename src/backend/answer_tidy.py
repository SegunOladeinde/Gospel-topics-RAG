"""Keeping an answer readable after sentences are removed or rewritten.

Both answer_rules.remove_interpretation() and claims.check_claims() take
sentences out or replace them with a narrower version. Without care that
leaves "...(Gospel Topics: Word of Wisdom). the Word of Wisdom encourages..."
(a rewrite that starts in lowercase), a rewrite with no full stop running into
the next sentence, a paragraph that now opens with "Additionally,", or a
rewrite that lost its source's name, and with it its footnote.

- fit_rewrite(original, rewrite): a rewrite made to read as a sentence of its
  own, with the source citation the original ended with.
- drop_connector(sentence): without a leading "Additionally," / "Also," ...
  (data/answer_filler.yaml), capitalised.
- is_cited(sentence): whether it carries a citation (a source's name in
  brackets, or a scripture reference), which removal must never lose.
"""

import logging
import re
from functools import lru_cache
from pathlib import Path

import yaml

from src.backend.citations import find_references
from src.backend.source_links import COLLECTIONS

logger = logging.getLogger(__name__)

FILLER_FILE = Path(__file__).resolve().parents[2] / "data" / "answer_filler.yaml"

# Collection names as answers cite them: "(Gospel Topics: Word of Wisdom)",
# "(Institute Manual (Book of Mormon): Ether 3:6)", "(Institute Manual, Alma 32:21)".
_SOURCE_NAMES = tuple(sorted({name.split(" (")[0] for name, _ in COLLECTIONS.values()}, key=len, reverse=True))
_SOURCE_START = re.compile(r"^\s*(?:" + "|".join(re.escape(n) for n in _SOURCE_NAMES) + r")\b", re.IGNORECASE)
# A bracketed aside, allowing one level of nested brackets: "(Gospel Topics: Word of Wisdom (Study Guide))".
_PARENTHETICAL = re.compile(r"\((?:[^()]|\([^()]*\))*\)")
# Where a sentence's words end: before closing punctuation, quotes and brackets.
_END = re.compile(r"[.!?…]+[”\"’')\]]*\s*$")


@lru_cache(maxsize=1)
def filler_config(path: Path = FILLER_FILE) -> dict[str, tuple[str, ...]]:
    """The phrase lists of data/answer_filler.yaml (empty lists if it can't be read)."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        logger.warning("Couldn't read %s; no interpretive wording is removed.", path, exc_info=True)
        raw = {}
    return {key: tuple(" ".join(str(p).lower().split()) for p in raw.get(key) or ())
            for key in ("starts", "contains", "tails", "connectors", "openers")}


def phrase_pattern(phrase: str) -> str:
    # Any run of spaces; a straight or curly apostrophe ("it's", "it’s").
    return re.sub(r"['’]", "['’]", re.escape(phrase).replace(r"\ ", r"\s+"))


@lru_cache(maxsize=1)
def _connector() -> re.Pattern | None:
    connectors = sorted(filler_config()["connectors"], key=len, reverse=True)
    if not connectors:
        return None
    return re.compile(r"^(\s*[“\"'(]*)(?:" + "|".join(phrase_pattern(c) for c in connectors) + r")\s*,\s*",
                      re.IGNORECASE)


def source_citations(sentence: str) -> list[str]:
    """The bracketed source names in a sentence, e.g. "(Gospel Topics: Word of Wisdom)"."""
    return [m.group() for m in _PARENTHETICAL.finditer(sentence) if _SOURCE_START.match(m.group()[1:])]


def is_cited(sentence: str) -> bool:
    """A source named in brackets, or a scripture reference anywhere in it."""
    return bool(source_citations(sentence) or find_references(sentence))


def capitalise(sentence: str) -> str:
    """The first letter in upper case (after any opening quote or bracket)."""
    match = re.search(r"[A-Za-z]", sentence)
    if not match or sentence[: match.start()].strip(" \t“\"'(") != "":
        return sentence
    return sentence[: match.start()] + sentence[match.start()].upper() + sentence[match.start() + 1:]


def end_sentence(sentence: str) -> str:
    """With a full stop if it has no closing punctuation."""
    stripped = sentence.rstrip()
    if not stripped or _END.search(stripped) or stripped.endswith(":"):
        return stripped
    return stripped + "."


def drop_connector(sentence: str) -> str:
    """Without a leading "Additionally," and the like, capitalised. Unchanged if there's none."""
    pattern = _connector()
    if pattern is None:
        return sentence
    dropped = pattern.sub(lambda m: m.group(1), sentence, count=1)
    return capitalise(dropped) if dropped != sentence else sentence


def _before_end(sentence: str) -> tuple[str, str]:
    """(words, closing punctuation): "a (b)." -> ("a (b)", ".")."""
    match = re.search(r"[.!?…]+[”\"’']*\s*$", sentence)
    return (sentence[: match.start()], sentence[match.start():]) if match else (sentence, "")


def fit_rewrite(original: str, rewrite: str) -> str:
    """A rewritten sentence made to stand on its own where the original was.

    Capitalised, ended with a full stop if it has none, and given back the
    source citations the original had and the rewrite dropped (the claim
    check is asked to keep source names; it doesn't always), so the footnote
    stays. Scripture references aren't put back: dropping one can be the fix.
    """
    rewrite = rewrite.strip()
    if not rewrite:
        return ""
    missing = [c for c in source_citations(original) if c not in rewrite]
    if missing:
        words, end = _before_end(rewrite)
        rewrite = f"{words.rstrip()} {' '.join(missing)}{end}"
    return end_sentence(capitalise(rewrite))
