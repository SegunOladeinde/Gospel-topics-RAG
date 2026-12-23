"""The name and phrase boost (retrieval/phrases.py, references.rank_by_reference),
names that stand for a passage (data/query_phrases.yaml), and counts spelled
out for keyword search (keyword.spell_counts)."""

from langchain_core.documents import Document

from src.backend.retrieval.keyword import full_text_query, query_tokens, spell_counts
from src.backend.retrieval.phrases import phrase_score, query_phrases
from src.backend.retrieval.references import (
    Reference,
    query_references,
    rank_by_reference,
)


def doc(title, content="Some passage text."):
    return Document(page_content=content, metadata={"title": title})


def test_multi_word_names_and_phrases_are_found():
    assert query_phrases("Who was the brother of Jared?") == ["brother of jared"]
    assert query_phrases("What happened at Liberty Jail?") == ["liberty jail"]
    assert query_phrases("Does the Word of Wisdom forbid coffee and tea?") == ["word of wisdom"]
    assert query_phrases("What is the significance of the Urim and Thummim?") == ["urim and thummim"]
    assert query_phrases("what does the word of wisdom say about tea") == ["word of wisdom"]
    assert query_phrases("Who were the sons of Mosiah?") == ["sons of mosiah"]
    assert query_phrases("Who was Emma Smith?") == ["emma smith"]


def test_single_words_question_words_and_common_names_are_not_phrases():
    assert query_phrases("What is faith?") == []
    assert query_phrases("Who was Moroni?") == []
    assert query_phrases("What does Alma 32 teach about faith?") == []
    # Too common to say what the question is about (data/query_phrases.yaml).
    assert query_phrases("What is Moroni's promise at the end of the Book of Mormon?") == []
    assert query_phrases("How do I pray to Heavenly Father?") == []
    assert query_phrases("What is the purpose of life?") == []


def test_whole_phrase_titles_score_highest_and_part_of_a_phrase_lowest():
    phrases = ["brother of jared"]
    assert phrase_score(doc("Ether 1:34–35. The Brother of Jared’s Name"), phrases) == 2
    assert phrase_score(doc("Ether 2:19–3:6. Obtaining Light",
                            "Book of Mormon Student Manual, Chapter 50: The brother of Jared\nThe Lord..."), phrases) == 1
    assert phrase_score(doc("Brother"), phrases) == -1
    assert phrase_score(doc("Stone"), phrases) == 0
    # One other word between the phrase's words: a middle name.
    assert phrase_score(doc("Emma Hale Smith"), ["emma smith"]) == 2
    assert phrase_score(doc("Smith"), ["emma smith"]) == -1
    assert phrase_score(doc("Smith, Joseph"), ["emma smith"]) == 0
    # Singular and plural: the Topical Guide's "Son" is part of "sons of Mosiah".
    assert phrase_score(doc("Son"), ["sons of mosiah"]) == -1
    assert phrase_score(doc("Mosiah 27:8–37. The Conversion of Alma and the Sons of Mosiah"), ["sons of mosiah"]) == 2


def test_brother_of_jared_sections_come_before_the_topical_guide_brother():
    docs = [doc("Brother"), doc("Stone"), doc("Ether 1:34–35. The Brother of Jared’s Name"), doc("Jared")]
    ranked = [d.metadata["title"] for d in rank_by_reference("Who was the brother of Jared?", docs)]
    assert ranked == ["Ether 1:34–35. The Brother of Jared’s Name", "Stone", "Brother", "Jared"]


def test_without_a_phrase_or_reference_the_order_is_unchanged():
    docs = [doc("Brother"), doc("Faith")]
    assert rank_by_reference("What is faith?", docs) == docs


def test_a_reference_still_outranks_a_phrase():
    docs = [doc("Word of Wisdom"), doc("D&C 89:1–3. A Word of Wisdom"), doc("Wisdom")]
    ranked = [d.metadata["title"] for d in rank_by_reference("What does D&C 89 say about the Word of Wisdom?", docs)]
    assert ranked == ["D&C 89:1–3. A Word of Wisdom", "Word of Wisdom", "Wisdom"]


def test_moronis_promise_stands_for_moroni_10_3_to_5():
    assert query_references("What is Moroni's promise at the end of the Book of Mormon?") == [
        Reference("Moroni", (10, 10), (3, 5))]
    assert query_references("What did Moroni see?") == []
    docs = [doc("Promise"), doc("Moroni 10:4–5. Receiving a Testimony of the Book of Mormon")]
    assert rank_by_reference("What is Moroni’s promise?", docs)[0] is docs[1]


def test_counts_are_also_searched_as_words():
    assert spell_counts("What were the 16 stones?") == "What were the 16 sixteen stones?"
    assert "sixteen" in query_tokens("What were the 16 stones?")
    assert full_text_query("What were the 16 stones?") == "16 | sixteen | stones"
    assert full_text_query("Why 12 apostles?") == "12 | twelve | apostles"
    # Chapters, verses, books and years aren't counts.
    for question in ("What does Alma 32 teach?", "Explain D&C 89 to me", "1 Nephi 3 and 4", "Moroni 10:4 says",
                     "In 1838 the Saints"):
        assert spell_counts(question) == question


def test_the_16_stones_stand_for_ether_3():
    assert query_references("What were the 16 stones?") == [Reference("Ether", (3, 3), (1, 6))]
    assert query_references("Tell me about the sixteen stones") == [Reference("Ether", (3, 3), (1, 6))]


def test_what_the_brother_of_jared_saw_stands_for_ether_3_6_to_16():
    seen = [Reference("Ether", (3, 3), (6, 16))]
    assert query_references("What did the brother of Jared see when the Lord touched the stones?") == seen
    assert query_references("What did the brother of Jared see?") == seen
    assert query_references("Who was the brother of Jared?") == []
