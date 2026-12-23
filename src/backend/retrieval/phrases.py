"""Name and phrase boost: passages about the whole name a question uses come first.

"Who was the brother of Jared?" showed the Topical Guide's "Brother" first:
its title matches one common word of the name, and short Topical Guide
entries score well on both semantic and keyword search. When a question uses
a multi-word name or phrase ("brother of Jared", "Liberty Jail", "Word of
Wisdom", "Urim and Thummim"), passages whose title (or header line) has the
WHOLE phrase come first, and passages whose title is only some of its words
("Brother", "Word", "Jail") go after the rest. No model call.

Phrases are read from the question:
- runs of capitalised words, joined by "of", "and" or "the": "Liberty Jail",
  "Word of Wisdom", "Urim and Thummim", "Zion's Camp";
- a word followed by "of" and a capitalised run: "brother of Jared",
  "sons of Mosiah", "law of Moses";
- "x of y" in lower case, as people type: "word of wisdom", "brother of jared".
Not the first word of the question ("Who", "Does"), and not phrases so common
they say nothing about the topic ("Book of Mormon", "Jesus Christ"):
data/query_phrases.yaml lists those, and names that stand for a scripture
passage ("Moroni's promise" -> Moroni 10:3–5, used by references.py).

A title matches when the phrase's words appear in it in order, with at most
one other word between them ("Emma Hale Smith" for "Emma Smith"), ignoring
case and "'s" ("The Brother of Jared’s Name").
"""

import re
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

import yaml
from langchain_core.documents import Document

PHRASES_FILE = Path(__file__).resolve().parents[3] / "data" / "query_phrases.yaml"

_TOKEN = re.compile(r"[A-Za-z][A-Za-z’'-]*|[0-9]+|[^\sA-Za-z0-9]")
_JOINERS = {"of", "and", "the"}
# Words that never start or end a phrase, and never count as a phrase's content.
_SMALL = {"of", "and", "the", "a", "an", "in", "on", "at", "to", "for", "by", "with", "from", "or"}
# Capitalised but not names: "His Spirit", "I", "Thy will".
_PRONOUNS = {"i", "he", "him", "his", "she", "her", "hers", "they", "them", "their", "thy", "thee", "thou", "thine",
             "we", "our", "us", "you", "your", "my", "me", "it", "its"}
# Besides the phrase: question words and verbs that don't change the topic.
_NOT_TOPIC = {"happened", "happen", "happens", "like", "mean", "means", "meant", "known", "called", "who", "whom",
              "important", "story", "role", "life", "about", "really"}
# Lower-case words that can't be the "x" of "x of Y": question and function words.
_NOT_A_HEAD = {
    "what", "who", "whom", "which", "when", "where", "why", "how", "is", "are", "was", "were", "be", "been",
    "do", "does", "did", "can", "could", "should", "would", "will", "shall", "may", "might", "must", "tell",
    "me", "us", "some", "any", "all", "each", "most", "more", "many", "much", "none", "one", "part", "kind",
    "type", "sort", "meaning", "significance", "importance", "purpose", "story", "role", "use", "history",
    "example", "examples", "end", "beginning", "time", "times", "because", "out", "instead", "think", "made",
    "full", "top", "front", "back", "rest", "lot", "lots", "number", "teachings", "teaching",
} | _SMALL


@lru_cache(maxsize=1)
def phrase_config(path: Path = PHRASES_FILE) -> dict:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        raw = {}
    return {"ignore": frozenset(normalise(p) for p in raw.get("ignore") or ()),
            "references": {normalise(k): str(v) for k, v in (raw.get("references") or {}).items()}}


def normalise(text: str) -> str:
    """Lower case, "'s" dropped, anything but letters and digits a single space."""
    text = text.lower().replace("’", "'")
    text = re.sub(r"'s\b", "", text)
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def _capitalised(word: str) -> bool:
    return word[:1].isupper()


def query_phrases(question: str) -> list[str]:
    """The multi-word names and phrases in the question, normalised, longest first."""
    tokens = _TOKEN.findall(question or "")
    found: dict[str, None] = {}

    ignore = phrase_config()["ignore"]

    def add(words: list[str]) -> None:
        while words and words[-1].lower() in _SMALL:
            words = words[:-1]
        while words and (words[0].lower() in _SMALL or words[0].lower() in _PRONOUNS):
            words = words[1:]
        content = [w for w in words if w.lower() not in _SMALL]
        phrase = normalise(" ".join(words))
        if len(content) >= 2 and phrase not in ignore:
            found.setdefault(phrase, None)

    i = 0
    while i < len(tokens):
        # A capitalised run, not starting the question ("Who", "Does").
        if _capitalised(tokens[i]) and tokens[i][0].isalpha() and (i > 0 and tokens[i - 1] not in ".?!"):
            j = i + 1
            while j < len(tokens) and (_capitalised(tokens[j]) and tokens[j][0].isalpha() or (
                    tokens[j].lower() in _JOINERS and j + 1 < len(tokens) and _capitalised(tokens[j + 1]))):
                j += 1
            run = tokens[i:j]
            add(run)
            # "brother of Jared": the word before "of" + the run.
            # Not "name of Jesus Christ": the run is too common to make a phrase.
            if i >= 2 and tokens[i - 1].lower() == "of" and tokens[i - 2].isalpha() \
                    and tokens[i - 2].lower() not in _NOT_A_HEAD and not _capitalised(tokens[i - 2]) \
                    and normalise(" ".join(run)) not in ignore:
                add([tokens[i - 2], "of", *run])
            i = j
            continue
        # "word of wisdom", typed in lower case.
        if (i + 2 < len(tokens) and tokens[i + 1].lower() == "of" and tokens[i].isalpha() and tokens[i + 2].isalpha()
                and tokens[i].lower() not in _NOT_A_HEAD and tokens[i + 2].lower() not in _NOT_A_HEAD
                and not _capitalised(tokens[i + 2])):
            add(tokens[i: i + 3])
        i += 1
    return sorted(found, key=lambda p: (-len(p.split()), p))


def _stem(word: str) -> str:
    """"sons" -> "son", so "Son" is part of "sons of Mosiah"; "Moses" stays "Moses"."""
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is", "es")) else word


def topic_phrases(question: str) -> list[str]:
    """The phrases that are the whole topic of the question: nothing else in it
    but question words ("Who was the brother of Jared?", "What happened at
    Liberty Jail?"). Only these may add a passage retrieval didn't rank in;
    "What did King Benjamin teach about service?" is about service."""
    from src.backend.retrieval.keyword import GENERIC_VERBS, content_words

    phrases = query_phrases(question)
    if not phrases:
        return []
    covered = {_stem(w) for p in phrases for w in p.split()}
    rest = [w for w in content_words(normalise(question), spell=False)
            if _stem(w) not in covered and w not in GENERIC_VERBS and w not in _NOT_TOPIC]
    return phrases if not rest else []


def _contains(text: str, phrase: str) -> bool:
    """The phrase's words in order in the text, at most one other word between each."""
    words, wanted = [_stem(w) for w in text.split()], [_stem(w) for w in phrase.split()]
    for start, word in enumerate(words):
        if word != wanted[0]:
            continue
        at, ok = start, True
        for next_word in wanted[1:]:
            window = words[at + 1: at + 3]
            if next_word not in window:
                ok = False
                break
            at = at + 1 + window.index(next_word)
        if ok:
            return True
    return False


def _header(document: Document) -> str:
    first = document.page_content.lstrip().split("\n", 1)[0].strip()
    return first if len(first) <= 160 and not re.search(r"[.?!…:;][\"'”’)\]]*$", first) else ""


def phrase_score(document: Document, phrases: Iterable[str]) -> int:
    """2 if the passage's title has a whole phrase, 1 its header line, -1 if its
    title is only part of a phrase ("Brother" for "brother of Jared"), else 0."""
    phrases = list(phrases)
    if not phrases:
        return 0
    title = normalise(document.metadata.get("title") or "")
    if any(_contains(title, p) for p in phrases):
        return 2
    if any(_contains(normalise(_header(document)), p) for p in phrases):
        return 1
    title_words = {_stem(w) for w in title.split() if w not in _SMALL}
    if title_words and any(title_words < {_stem(w) for w in p.split() if w not in _SMALL} for p in phrases):
        return -1
    return 0
