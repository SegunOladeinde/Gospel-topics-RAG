"""Tests for src/backend/answer_rules.py: interpretive wording and confusable pairs."""

from src.backend.answer_rules import (
    confusable_pairs,
    confusable_pairs_in,
    remove_interpretation,
)


def test_summing_up_sentences_are_removed_and_interpretive_tails_cut():
    answer = ('The stones would "magnify to the eyes of men" (Ether 3:24), indicating their divine purpose. '
              "Moroni invites us to pray. This promise emphasizes the importance of personal revelation.\n\n"
              "Overall, faith grows. Alma compares the word to a seed.\n\n"
              "In summary, Alma 32 teaches that faith requires action.")
    text, removals = remove_interpretation(answer)
    # The last sentence names Alma 32, a citation: only its opener goes.
    assert text == ('The stones would "magnify to the eyes of men" (Ether 3:24). Moroni invites us to pray.\n\n'
                    "Alma compares the word to a seed.\n\n"
                    "Alma 32 teaches that faith requires action.")
    assert [r.replacement for r in removals] == [
        'The stones would "magnify to the eyes of men" (Ether 3:24).', "", "",
        "Alma 32 teaches that faith requires action."]


def test_plain_answers_and_factual_ultimately_sentences_are_left_alone():
    answer = "Ultimately, the Saints left Nauvoo in 1846.\n\n- Faith is a principle of action (Alma 32:21)."
    assert remove_interpretation(answer) == (answer, [])
    # Nothing left would be worse than the wording: kept.
    assert remove_interpretation("In summary, faith grows.") == ("In summary, faith grows.", [])


def test_confusable_pairs_need_both_sides():
    assert {p.name for p in confusable_pairs()} >= {
        "the 16 stones / the interpreters", "the seer stone / the Urim and Thummim", "the Father / the Son",
        "Nephi son of Lehi / later Nephis", "Moroni the prophet and angel / Captain Moroni"}
    assert confusable_pairs_in("Joseph used a seer stone and the Urim and Thummim.") == [
        "the seer stone / the Urim and Thummim"]
    assert confusable_pairs_in("Joseph used a seer stone.") == []
    assert confusable_pairs_in("The Lord touched the stones (Ether 3:6); they would magnify to the eyes of men.") == [
        "the 16 stones / the interpreters"]
    assert confusable_pairs_in("Captain Moroni raised the title of liberty.") == []
    assert confusable_pairs_in("The angel Moroni visited Joseph; Captain Moroni led the Nephites.") == [
        "Moroni the prophet and angel / Captain Moroni"]


def test_the_last_evals_filler_phrases_are_removed():
    answer = ("Faith is a principle of action. This suggests that faith grows over time. "
              "This aligns with the teachings of the prophets. This teaching reflects God's love. "
              "Nephi's courage serves as a powerful example for us. Faith is not just about belief. "
              "Building a testimony, it takes effort. Prayer brings peace, highlighting the importance of prayer.\n\n"
              "Overall, the Saints were blessed.")
    text, removals = remove_interpretation(answer)
    assert text == "Faith is a principle of action. Prayer brings peace."
    assert len(removals) == 8


def test_a_sentence_with_a_citation_is_flagged_not_removed():
    answer = ("Faith is a principle of action (Gospel Topics: Faith in Jesus Christ). "
              "Faith is not just about belief; it is expressed through action (Gospel Topics: Faith in Jesus Christ). "
              "This reflects Alma 32:21.")
    text, removals = remove_interpretation(answer)
    assert text == answer
    assert [r.flagged for r in removals] == [True, True]


def test_a_cut_tail_keeps_the_source_citation_at_its_end():
    # cht-emma-smith in eval/branch_final.json: the tail is interpretation, the footnote isn't.
    answer = ("In a revelation, the Lord referred to Emma as “an elect lady,” highlighting her responsibilities "
              "and counsel, which also apply to all women (Institute Manual (Restoration): Lesson 18, Section 1).")
    text, removals = remove_interpretation(answer)
    assert text == ("In a revelation, the Lord referred to Emma as “an elect lady” "
                    "(Institute Manual (Restoration): Lesson 18, Section 1).")
    assert removals[0].replacement == text


def test_a_tail_that_names_a_verse_is_kept_and_flagged():
    answer = "The Lord touched the stones, showing that He would light them (Ether 3:6)."
    text, removals = remove_interpretation(answer)
    assert text == answer and removals[0].flagged


def test_no_additionally_dangles_after_a_removed_sentence():
    answer = ("In summary, the Word of Wisdom is about health. Additionally, it promises blessings "
              "(Gospel Topics: Word of Wisdom).\n\nNephi built a ship. Also, he crossed the sea.")
    text, _ = remove_interpretation(answer)
    assert text == ("It promises blessings (Gospel Topics: Word of Wisdom).\n\n"
                    "Nephi built a ship. Also, he crossed the sea.")


# The live answer to "Does the Word of Wisdom forbid coffee and tea?" (2026-12-23), last paragraph.
WOW_REMEMBER = ("It's important to remember that the Lord's servants have taught that obeying the Word of Wisdom "
                "is essential for receiving the full blessings of the restored gospel, including participation in "
                "baptism, missionary service, and temple ordinances (Gospel Topics: Word of Wisdom (Study Guide)).")


def test_an_important_to_remember_opener_goes_and_the_cited_sentence_stays():
    text, removals = remove_interpretation("The Lord prohibits tea and coffee (Gospel Topics: Word of Wisdom).\n\n"
                                           + WOW_REMEMBER)
    assert text.endswith("\n\nThe Lord's servants have taught that obeying the Word of Wisdom is essential for "
                         "receiving the full blessings of the restored gospel, including participation in baptism, "
                         "missionary service, and temple ordinances (Gospel Topics: Word of Wisdom (Study Guide)).")
    assert [r.flagged for r in removals] == [False]


def test_close_variants_of_the_opener_go_too():
    for opener in ("It is important to remember that", "It’s important to note that", "It is worth noting that,",
                   "Remember that"):
        text, _ = remove_interpretation(f"{opener} baptism is by immersion (Topical Guide: Baptism).")
        assert text == "Baptism is by immersion (Topical Guide: Baptism).", opener
