"""The scripture-reference boost (retrieval/references.py) and passage-search
excerpts without their headings (main.excerpt)."""

from langchain_core.documents import Document

from src.backend.main import excerpt
from src.backend.retrieval.references import (
    Reference,
    find_references,
    rank_by_reference,
    reference_score,
)


def doc(content, title=""):
    return Document(page_content=content, metadata={"title": title})


def test_finds_references_as_people_write_them():
    assert find_references("What does Alma 32 teach about faith?") == [Reference("Alma", (32, 32))]
    assert find_references("Ether 3:6") == [Reference("Ether", (3, 3), (6, 6))]
    assert find_references("d&c 121:7-8") == [Reference("Doctrine and Covenants", (121, 121), (7, 8))]
    assert find_references("D&C 121") == [Reference("Doctrine and Covenants", (121, 121))]
    assert find_references("JS-H 1:15–17") == [Reference("Joseph Smith—History", (1, 1), (15, 17))]
    assert find_references("Words of Mormon 1:7") == [Reference("Words of Mormon", (1, 1), (7, 7))]
    assert find_references("1 Nephi 3:7") == [Reference("1 Nephi", (3, 3), (7, 7))]
    assert find_references("Psalm 23") == [Reference("Psalms", (23, 23))]
    assert find_references("Chapter 30: Alma 32–35") == [Reference("Alma", (32, 35))]


def test_everyday_words_are_references_only_when_capitalized():
    assert find_references("I lost my job 3 years ago") == []
    assert find_references("Job 19:25") == [Reference("Job", (19, 19), (25, 25))]
    assert find_references("What happened in 1838?") == []


def test_references_overlap_by_chapter_then_verse():
    alma_32 = Reference("Alma", (32, 32))
    assert alma_32.overlaps(Reference("Alma", (32, 32), (21, 21)))
    assert alma_32.overlaps(Reference("Alma", (32, 35)))
    assert not alma_32.overlaps(Reference("Alma", (33, 35)))
    assert not alma_32.overlaps(Reference("Ether", (32, 32)))
    ether_3_6 = Reference("Ether", (3, 3), (6, 6))
    assert ether_3_6.overlaps(Reference("Ether", (3, 3), (1, 6)))
    assert not ether_3_6.overlaps(Reference("Ether", (3, 3), (9, 13)))


SECTION = doc("Institute Manual (Book of Mormon), Chapter 30: Alma 32–35 — Alma 32:21. Faith and Hope\n\n"
              "Scriptures: Alma 32:21; Ether 12:4\n\nPresident Boyd K. Packer taught…",
              title="Alma 32:21. Faith and Hope")
TOPIC = doc("Faith\nSource: https://example.org\n\nFaith is to hope for things which are not seen (Alma 32:21).",
            title="Faith")


def test_a_passage_counts_its_title_scriptures_line_and_header_but_not_its_body():
    assert reference_score(SECTION, find_references("Alma 32")) == 3
    assert reference_score(SECTION, find_references("Ether 12:4")) == 2
    assert reference_score(SECTION, find_references("Alma 34")) == 1  # the chapter header's range only
    assert reference_score(TOPIC, find_references("Alma 32:21")) == 0  # named in the body only
    mid_page = doc("ye have only exercised your faith to plant the seed, Alma 32:36 .", title="Plant")
    assert reference_score(mid_page, find_references("Alma 32")) == 0  # a first line that's an entry, not a header


def test_ranking_moves_matches_first_and_keeps_the_rest_in_order():
    other = doc("Hope\n\nHope is…", title="Hope")
    assert rank_by_reference("What does Alma 32 teach about faith?", [TOPIC, other, SECTION]) == [SECTION, TOPIC, other]
    assert rank_by_reference("What is faith?", [TOPIC, other, SECTION]) == [TOPIC, other, SECTION]
    assert rank_by_reference("Moroni 10:4", [TOPIC, other]) == [TOPIC, other]


def test_excerpts_leave_out_headings():
    passage = ("Faith in Jesus Christ\nSource: https://example.org\n\n“Faith in Jesus Christ,” Topics and Questions (2023)"
               "\n\nOverview\n\nLiving by Faith\n\nFaith is much more than passive belief.\n\nWe express our faith.")
    assert excerpt(passage) == "Faith is much more than passive belief. We express our faith."
    assert excerpt(SECTION.page_content) == "President Boyd K. Packer taught…"
    assert excerpt("Church History Topics, Emma Hale Smith\n\nEmma was 21 years old when she met Joseph.") == (
        "Emma was 21 years old when she met Joseph.")


def test_excerpts_keep_list_entries_and_heading_only_passages():
    guide = "Abode\nSource: https://example.org\n\nAbode\n\nSee also Abide ; Dwell\n\nI know thy abode , 2 Kgs. 19:27 ."
    assert excerpt(guide) == "I know thy abode , 2 Kgs. 19:27 ."
    assert excerpt("Daily service\nSource: https://example.org\n\nDaily service") == "Daily service Daily service"
    assert excerpt("Said he, “Come and see.”\n\nShort line") == "Said he, “Come and see.”"


def test_excerpts_drop_footnote_numbers_but_keep_numbered_books():
    # Live passage (Church History Topics, "Faith in Jesus Christ"): the 1 and 2 are footnote markers.
    live = ("Faith\n\nPaul wrote that “faith is the substance [assurance] of things hoped for, the evidence of things"
            " not seen.” 1 Alma made a similar statement: “If ye have faith ye hope for things which are not seen,"
            " which are true.” 2 ")
    assert excerpt(live) == (
        "Paul wrote that “faith is the substance [assurance] of things hoped for, the evidence of things not seen.”"
        " Alma made a similar statement: “If ye have faith ye hope for things which are not seen, which are true.”")
    assert excerpt("Charity suffereth long, and is kind; it beareth all things, endureth all things.” 3") == (
        "Charity suffereth long, and is kind; it beareth all things, endureth all things.”")
    assert excerpt("He was called a prophet.” 3 John the Baptist was foreordained.") == (
        "He was called a prophet.” John the Baptist was foreordained.")
    assert excerpt("God is love. 1 John 4:8 teaches it.") == "God is love. 1 John 4:8 teaches it."
    assert excerpt("Men are that they might have joy. 2 Ne. 2:25 says so.") == (
        "Men are that they might have joy. 2 Ne. 2:25 says so.")
    assert excerpt("Holy ground, Ex. 3:5 . 1 Kgs. 8:10 .") == "Holy ground, Ex. 3:5 . 1 Kgs. 8:10 ."
    assert excerpt("Emma was 21 years old. In 1842 she led the Relief Society.") == (
        "Emma was 21 years old. In 1842 she led the Relief Society.")


def test_a_range_across_chapters_counts_as_those_chapters():
    from src.backend.retrieval.references import reference_fit
    assert find_references("Ether 2:19–3:6. Obtaining Light") == [Reference("Ether", (2, 3))]
    wanted = [Reference("Ether", (3, 3), (1, 6))]
    close, chapters = doc("", "Ether 3:1–5. “Behold, O Lord, Thou Canst Do This”"), doc("", "Chapter 50: Ether 1–5 — Suggested Assignments")
    assert reference_fit(close, wanted) < reference_fit(chapters, wanted)
    # For a whole chapter, the chapter's own section fits better than one verse.
    alma = [Reference("Alma", (32, 32))]
    assert reference_fit(doc("", "Alma 32. Having Faith in the Word of God"), alma) < reference_fit(
        doc("", "Alma 32:21. Faith and Hope"), alma)
