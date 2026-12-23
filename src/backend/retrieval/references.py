"""Scripture-reference boost: passages about the reference a question names come first.

"What does Alma 32 teach about faith?" names Alma 32, and the Institute
manual's "Alma 32:21. Faith and Hope" section is about exactly that, but
semantic and keyword search rank it below general pages on faith. When a
question names a reference, passages whose own reference matches it are
moved to the front; the rest keep their order. No model call: the
references are read from the question and from each passage's title and
header lines.

A passage's reference counts only where it says what the passage is about:
- its title ("Alma 32:21. Faith and Hope"), strongest
- its "Scriptures:" line (the references the section discusses)
- its first line when that's a header ("Collection, Chapter: Alma 32–35 —
  Section"), not a sentence
Not its body: a Topical Guide page lists hundreds of verses it isn't about.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass

from langchain_core.documents import Document

from src.backend.retrieval.phrases import (
    normalise,
    phrase_config,
    phrase_score,
    query_phrases,
)

_BIBLE = (
    "Genesis", "Exodus", "Leviticus", "Numbers", "Deuteronomy", "Joshua", "Judges", "Ruth",
    "1 Samuel", "2 Samuel", "1 Kings", "2 Kings", "1 Chronicles", "2 Chronicles", "Ezra",
    "Nehemiah", "Esther", "Job", "Psalms", "Proverbs", "Ecclesiastes", "Song of Solomon",
    "Isaiah", "Jeremiah", "Lamentations", "Ezekiel", "Daniel", "Hosea", "Joel", "Amos",
    "Obadiah", "Jonah", "Micah", "Nahum", "Habakkuk", "Zephaniah", "Haggai", "Zechariah",
    "Malachi", "Matthew", "Mark", "Luke", "John", "Acts", "Romans", "1 Corinthians",
    "2 Corinthians", "Galatians", "Ephesians", "Philippians", "Colossians", "1 Thessalonians",
    "2 Thessalonians", "1 Timothy", "2 Timothy", "Titus", "Philemon", "Hebrews", "James",
    "1 Peter", "2 Peter", "1 John", "2 John", "3 John", "Jude", "Revelation",
)
_BOOK_OF_MORMON = (
    "1 Nephi", "2 Nephi", "Jacob", "Enos", "Jarom", "Omni", "Words of Mormon", "Mosiah",
    "Alma", "Helaman", "3 Nephi", "4 Nephi", "Mormon", "Ether", "Moroni",
)
_PEARL = ("Moses", "Abraham", "Joseph Smith—Matthew", "Joseph Smith—History", "Articles of Faith")

# Other ways of writing a book name, as people type them.
_ALIASES = {
    "Doctrine and Covenants": ("D&C", "D & C", "D and C", "Doctrine & Covenants"),
    "Psalms": ("Psalm",),
    "Joseph Smith—History": ("JS—H", "JS-H", "JSH"),
    "Joseph Smith—Matthew": ("JS—M", "JS-M"),
    "Song of Solomon": ("Song of Songs",),
}
# Book names that are also everyday words: matched only when capitalized,
# so "my job 3 years ago" or "acts 2 and 3 of the play" aren't references.
_EVERYDAY_WORDS = {"Job", "Acts", "Numbers", "Mark", "Judges", "Revelation", "Ruth", "Jude", "Titus", "James", "John", "Joel"}

_BOOKS: dict[str, str] = {}
for _name in (*_BIBLE, *_BOOK_OF_MORMON, *_PEARL, "Doctrine and Covenants"):
    for _form in (_name, *_ALIASES.get(_name, ())):
        _BOOKS[_form.lower()] = _name
        if "—" in _form:
            _BOOKS[_form.replace("—", "-").lower()] = _name
            _BOOKS[_form.replace("—", " - ").lower()] = _name


def _book_pattern(form: str) -> str:
    escaped = re.escape(form).replace(r"\ ", r"\s+")
    if form.title() in _EVERYDAY_WORDS or form in _EVERYDAY_WORDS:
        return f"(?-i:{escaped})"
    return escaped


_DASH = r"\s*[-–—]\s*"
_REFERENCE = re.compile(
    r"(?<![\w&])(?P<book>" + "|".join(_book_pattern(f) for f in sorted(
        {*(n for n in (*_BIBLE, *_BOOK_OF_MORMON, *_PEARL, "Doctrine and Covenants")),
         *(a for aliases in _ALIASES.values() for a in aliases),
         *(f.replace("—", "-") for f in _PEARL if "—" in f)}, key=len, reverse=True))
    + r")\.?\s+(?P<chapter>\d{1,3})"
    r"(?:\s*:\s*(?P<verse>\d{1,3})(?:" + _DASH + r"(?:(?P<to_chapter>\d{1,3})\s*:\s*\d{1,3}|(?P<verse_end>\d{1,3})(?!\s*:)))?"
    r"|" + _DASH + r"(?P<chapter_end>\d{1,3})(?!\s*:))?"
    r"(?![\d:])",
    re.IGNORECASE,
)

REFERENCE = _REFERENCE  # for keyword.spell_counts

_ENDS_LIKE_A_SENTENCE = re.compile(r"[.?!…:;][\"'”’)\]]*$")


@dataclass(frozen=True)
class Reference:
    book: str
    chapters: tuple[int, int]
    verses: tuple[int, int] | None = None  # None: the whole chapter(s)

    def overlaps(self, other: "Reference") -> bool:
        """Same book, overlapping chapters, and overlapping verses when both name verses."""
        if self.book != other.book:
            return False
        if self.chapters[1] < other.chapters[0] or other.chapters[1] < self.chapters[0]:
            return False
        if self.verses is None or other.verses is None:
            return True
        return not (self.verses[1] < other.verses[0] or other.verses[1] < self.verses[0])


def find_references(text: str) -> list[Reference]:
    """The scripture references written in the text ("Alma 32", "D&C 121:7–8", "Alma 32–35")."""
    found = []
    for match in _REFERENCE.finditer(text or ""):
        book = _BOOKS.get(re.sub(r"\s+", " ", match["book"]).lower())
        if book is None:
            continue
        chapter = int(match["chapter"])
        if match["to_chapter"] and int(match["to_chapter"]) > chapter:
            # "Ether 2:19–3:6": across chapters, counted as the chapters.
            found.append(Reference(book, (chapter, int(match["to_chapter"]))))
        elif match["verse"]:
            verse = int(match["verse"])
            verses = (verse, max(verse, int(match["verse_end"] or verse)))
            found.append(Reference(book, (chapter, chapter), verses))
        else:
            found.append(Reference(book, (chapter, max(chapter, int(match["chapter_end"] or chapter)))))
    return found


def _about(document: Document) -> tuple[list[Reference], list[Reference], list[Reference]]:
    """(title, Scriptures line, header line) references of a passage."""
    lines = document.page_content.splitlines()
    head = lines[:6]
    scriptures = " ".join(line for line in head if line.startswith("Scriptures:"))
    first = lines[0].strip() if lines else ""
    # A header, not the first line of a passage that starts mid-page
    # ("ye have only exercised your faith to plant the seed, Alma 32:36 .").
    header = first if len(first) <= 160 and not _ENDS_LIKE_A_SENTENCE.search(first) else ""
    return (find_references(document.metadata.get("title") or ""),
            find_references(scriptures), find_references(header))


def _span(reference: Reference) -> int:
    chapters = reference.chapters[1] - reference.chapters[0]
    verses = reference.verses[1] - reference.verses[0] if reference.verses else 199
    return chapters * 200 + verses


def reference_fit(document: Document, wanted: Iterable[Reference]) -> int:
    """How far the passage's closest matching reference is in size from the one
    asked about (0 is the same size). For Ether 3:1–6, "Ether 3:1–5. Behold..."
    fits better than "Chapter 50: Ether 1–5 — Suggested Assignments"; for
    Alma 32, "Alma 32. Having Faith in the Word of God" better than "Alma 32:21"."""
    wanted = list(wanted)
    for refs in _about(document):  # the line that gave reference_score: title, Scriptures line, header
        fits = [abs(_span(ref) - _span(w)) for ref in refs for w in wanted if ref.overlaps(w)]
        if fits:
            return min(fits)
    return 10**6


def reference_score(document: Document, wanted: Iterable[Reference]) -> int:
    """3 if the passage's title names a wanted reference, 2 its Scriptures line, 1 its header, else 0."""
    wanted = list(wanted)
    if not wanted:
        return 0
    for score, refs in zip((3, 2, 1), _about(document), strict=True):
        if any(ref.overlaps(w) for ref in refs for w in wanted):
            return score
    return 0


def named_references(query: str) -> list[str]:
    """The references, as written in data/query_phrases.yaml, of the names
    there the query uses: "What is Moroni's promise?" -> ["Moroni 10:3–5"]."""
    text = f" {normalise(query)} "
    return [reference for name, reference in phrase_config()["references"].items() if f" {name} " in text]


def query_references(query: str) -> list[Reference]:
    """The references the query names, and those of the names in
    data/query_phrases.yaml it uses ("Moroni's promise" -> Moroni 10:3–5)."""
    wanted = find_references(query)
    for reference in named_references(query):
        wanted += [r for r in find_references(reference) if r not in wanted]
    return wanted


def rank_by_reference(query: str, documents: list[Document]) -> list[Document]:
    """The documents, those about a reference the query names first, then those
    whose title has a name or phrase it uses (phrases.py); stable otherwise."""
    wanted = query_references(query)
    phrases = query_phrases(query)
    if not wanted and not phrases:
        return documents
    keys = [(reference_score(doc, wanted), phrase_score(doc, phrases)) for doc in documents]
    if not any(r or p for r, p in keys):
        return documents
    order = sorted(range(len(documents)), key=lambda i: (-keys[i][0], -keys[i][1]))
    return [documents[i] for i in order]
