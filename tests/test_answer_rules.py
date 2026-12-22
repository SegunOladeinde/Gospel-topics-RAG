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
    assert text == ('The stones would "magnify to the eyes of men" (Ether 3:24). Moroni invites us to pray.\n\n'
                    "Alma compares the word to a seed.")
    assert [r.replacement for r in removals] == [
        'The stones would "magnify to the eyes of men" (Ether 3:24).', "", "", ""]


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
