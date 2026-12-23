# Known issues

## "What did the brother of Jared see?" misses what he saw (Ether 3:6, 3:13–16)

- **What happens:** the answer says what the stones did (gave light) but not
  what the brother of Jared saw: the Lord's finger (Ether 3:6), then the Lord
  himself (Ether 3:13–16). It can also cite a verse for a claim the verse
  doesn't make, and place the interpreters' verse (Ether 3:24) next to the
  16 stones, which invites mixing the two up.
- **Why:** the scripture text itself isn't ingested yet. The data has the
  Institute Manual's commentary ("Ether 3:15. Never Have I Showed Myself unto
  Man", "Ether 2:19–3:6. Obtaining Light") and Topical Guide one-line entries,
  but not the verses. Retrieval already puts the Ether 3:15 section first
  (`data/query_phrases.yaml` points these questions to Ether 3:6–16); the model
  still answers from the shorter passages that mention the stones.
- **Eval:** `bom-brother-of-jared` in `scripts/eval_collections.py`
  (HARD_QUESTIONS); fails in `eval/quality_v3.json`.
- **Planned fix:** a scripture text collection (the Book of Mormon chapters,
  one passage per verse range), searched with the study group, so the verse a
  question is about can be quoted and cited directly.

## A verse can be re-pointed to a neighbouring verse with similar wording

- **What happens:** when an answer cites a verse no passage gives, and another
  verse of the same chapter has 3 or more of the claim's words nearby, the
  citation is changed to that verse (`citations.check_references`, "the same
  wording"). Near-matching words don't make it the right verse: with only the
  "Obtaining Light" section, "(Ether 3:4)" on a sentence about the stones
  giving light becomes "(Ether 3:1)".
- **Planned fix:** narrow to the chapter instead unless the passage quotes the
  claim, after checking the change on the eval questions.
