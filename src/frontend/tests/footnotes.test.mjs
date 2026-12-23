// Tests for src/lib/footnotes.ts. Run with `npm test`.
import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { annotate, letterFor, splitLabel } from "../src/lib/footnotes.ts";

// The live answer to "Who was the brother of Jared?" (2026-12-22).
const JARED = [
  { id: "institute_bom/ether-1--34", label: "Institute Manual (Book of Mormon): Ether 1:34–35. The Brother of Jared’s Name", url: "https://www.churchofjesuschrist.org/study/manual/book-of-mormon-student-manual-2018/ether-1?lang=eng" },
  { id: "institute_bom/ether-1--33", label: "Institute Manual (Book of Mormon): Ether 1:33–38. The Language of Jared and His Brother", url: "https://www.churchofjesuschrist.org/study/manual/book-of-mormon-student-manual-2018/ether-1?lang=eng" },
  { id: "topical_guide/finger", label: "Topical Guide: Finger", url: "https://www.churchofjesuschrist.org/study/scriptures/tg/finger?lang=eng" },
];

describe("letterFor", () => {
  it("counts a, b, … z, then aa, ab", () => {
    assert.deepEqual([0, 1, 25, 26, 27].map(letterFor), ["a", "b", "z", "aa", "ab"]);
  });
});

describe("splitLabel", () => {
  it("splits the collection from the title at the first colon", () => {
    assert.deepEqual(splitLabel("Institute Manual (Book of Mormon): Ether 1:34–35. Name"), {
      collection: "Institute Manual (Book of Mormon)",
      title: "Ether 1:34–35. Name",
    });
  });
  it("keeps a bare id as the title", () => {
    assert.deepEqual(splitLabel("topical_guide/faith"), { collection: "", title: "topical_guide/faith" });
  });
});

describe("annotate", () => {
  it("turns each inline citation into a footnote letter, in reading order", () => {
    const text =
      "He is Mahonri Moriancumer (Institute Manual, Ether 1:34–35). They kept the Adamic language (Institute Manual, Ether 1:33–38).\n\n" +
      "He saw the finger of the Lord (Topical Guide, Finger, Ether 3:6).";
    const { markdown, footnotes } = annotate(text, JARED);
    assert.equal(
      markdown,
      "He is Mahonri Moriancumer[a](#fn-a). They kept the Adamic language[b](#fn-b).\n\nHe saw the finger of the Lord[c](#fn-c).",
    );
    assert.deepEqual(footnotes.map((f) => [f.letter, f.title, f.collection]), [
      ["a", "Ether 1:34–35. The Brother of Jared’s Name", "Institute Manual (Book of Mormon)"],
      ["b", "Ether 1:33–38. The Language of Jared and His Brother", "Institute Manual (Book of Mormon)"],
      ["c", "Finger", "Topical Guide"],
    ]);
    assert.equal(footnotes[2].url, JARED[2].url);
  });

  it("letters sources in the order they're first cited", () => {
    const { markdown, footnotes } = annotate("One (Topical Guide, Finger). Two (Institute Manual, Ether 1:34–35).", JARED);
    assert.equal(markdown, "One[a](#fn-a). Two[b](#fn-b).");
    // The source no sentence cites (Ether 1:33–38) isn't listed.
    assert.deepEqual(footnotes.map((f) => f.id), ["topical_guide/finger", "institute_bom/ether-1--34"]);
  });

  it("lists every source when no citation names one", () => {
    const { footnotes } = annotate("An answer with no source names in it.", JARED);
    assert.deepEqual(footnotes.map((f) => f.letter), ["a", "b", "c"]);
  });

  it("lists only the cited sources of the live coffee and tea answer", () => {
    // The admin answer to "Does the Word of Wisdom forbid coffee and tea?"
    // (2026-12-23): two Church History Topics sources came back that no
    // sentence cites, and were listed as footnotes c and d.
    const sources = [
      { id: "topics_and_questions/word-of-wisdom", label: "Gospel Topics: Word of Wisdom", url: null },
      { id: "topics_and_questions/word-of-wisdom-study-guide", label: "Gospel Topics: Word of Wisdom (Study Guide)", url: null },
      { id: "church_history_topics/word-of-wisdom-dc-89--context-for-the-revelation", label: "Church History Topics: Word of Wisdom (D&C 89) — Context for the Revelation", url: null },
      { id: "church_history_topics/word-of-wisdom-dc-89--word-of-wisdom-observance", label: "Church History Topics: Word of Wisdom (D&C 89) — Word of Wisdom Observance", url: null },
    ];
    const answer =
      "The Word of Wisdom teaches that coffee and tea are harmful substances to be avoided. This is part of the revelation given to the Prophet Joseph Smith, which is now recorded in Doctrine and Covenants 89. The Lord specifically prohibits alcoholic drinks, tobacco, tea, and coffee as part of this health law (Gospel Topics: Word of Wisdom).\n\n" +
      "Additionally, the Word of Wisdom encourages the consumption of wholesome foods such as grains, fruits, and herbs, while advising that the flesh of animals should be used sparingly (Gospel Topics: Word of Wisdom).\n\n" +
      "It's important to remember that the Lord's servants have taught that obeying the Word of Wisdom is essential for receiving the full blessings of the restored gospel, including participation in baptism, missionary service, and temple ordinances (Gospel Topics: Word of Wisdom (Study Guide)).";
    const { markdown, footnotes } = annotate(answer, sources);
    assert.deepEqual(footnotes.map((f) => [f.letter, f.title]), [["a", "Word of Wisdom"], ["b", "Word of Wisdom (Study Guide)"]]);
    assert.equal((markdown.match(/\[a\]\(#fn-a\)/g) || []).length, 2);
    assert.match(markdown, /temple ordinances\[b\]\(#fn-b\)\.$/);
  });

  it("reuses a letter when a source is cited again", () => {
    const { markdown } = annotate("One (Topical Guide, Finger). Again (Topical Guide: Finger).", JARED);
    assert.equal(markdown, "One[a](#fn-a). Again[a](#fn-a).");
  });

  it("matches a citation that repeats the full label", () => {
    const { markdown } = annotate("A (Institute Manual (Book of Mormon): Ether 1:33–38. The Language of Jared and His Brother).", JARED);
    assert.equal(markdown, "A[a](#fn-a).");
  });

  it("prefers the exact title over one that only contains it", () => {
    const sources = [
      { id: "bible_dictionary/faith", label: "Bible Dictionary: Faith", url: null },
      { id: "topics_and_questions/faith-in-jesus-christ", label: "Gospel Topics: Faith in Jesus Christ", url: null },
    ];
    const { markdown, footnotes } = annotate("Act in faith (Gospel Topics, Faith in Jesus Christ).", sources);
    assert.equal(markdown, "Act in faith[a](#fn-a).");
    assert.equal(footnotes[0].id, "topics_and_questions/faith-in-jesus-christ");
  });

  it("matches a collection-only citation when that collection has one source", () => {
    const { markdown } = annotate("He saw the finger (Topical Guide).", JARED);
    assert.equal(markdown, "He saw the finger[a](#fn-a).");
  });

  it("leaves a collection-only citation alone when it could be either source", () => {
    const text = "The name (Institute Manual).";
    assert.equal(annotate(text, JARED).markdown, text);
  });

  it("leaves parentheses that aren't citations alone", () => {
    const text = "Faith is hope for things not seen (Heb. 11:1), and more (see below).";
    assert.equal(annotate(text, JARED).markdown, text);
  });

  it("keeps the scripture part of a mixed citation", () => {
    const { markdown } = annotate("He saw the finger (Topical Guide, Finger; Ether 3:6).", JARED);
    assert.equal(markdown, "He saw the finger (Ether 3:6)[a](#fn-a).");
  });

  it("splits a citation of two sources into two letters", () => {
    const { markdown } = annotate("Both (Institute Manual, Ether 1:34–35; Topical Guide, Finger).", JARED);
    assert.equal(markdown, "Both[a](#fn-a)[b](#fn-b).");
  });

  it("waits for a citation to close while the answer streams in", () => {
    const text = "He is Mahonri Moriancumer (Institute Manual, Ether 1:3";
    assert.equal(annotate(text, JARED).markdown, text);
  });

  it("lists every source, cited or not", () => {
    const { markdown, footnotes } = annotate("No citations here.", JARED);
    assert.equal(markdown, "No citations here.");
    assert.equal(footnotes.length, 3);
    assert.deepEqual(footnotes.map((f) => f.letter), ["a", "b", "c"]);
  });

  it("works with no sources", () => {
    assert.deepEqual(annotate("Text (Topical Guide, Finger).", []), { markdown: "Text (Topical Guide, Finger).", footnotes: [] });
  });
});
