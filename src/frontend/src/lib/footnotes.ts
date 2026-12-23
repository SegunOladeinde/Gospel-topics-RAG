// Footnotes for an answer: each inline citation the model wrote, like
// "(Institute Manual, Ether 1:34–35)", becomes a footnote letter that points
// at one of the answer's sources. Pure (no React), so
// tests/footnotes.test.mjs can run it with plain `node --test`.
//
// Only citations that clearly name one of the answer's sources are replaced;
// anything else in parentheses (a verse reference, an aside) is left as written.

export interface FootnoteSource {
  id: string;
  label: string; // "Collection: Title", from src/backend/source_links.py
  url: string | null;
}

export interface Footnote {
  id: string;
  letter: string;
  collection: string;
  title: string;
  url: string | null;
}

export interface Annotated {
  // The answer with each matched citation replaced by a link to "#fn-<letter>".
  markdown: string;
  // The sources the answer cites, lettered in the order it first cites them.
  // Sources no sentence cites aren't listed; when it cites none of them (no
  // citation matched), all are, so an answer is never left without sources.
  footnotes: Footnote[];
}

const LETTERS = "abcdefghijklmnopqrstuvwxyz";

export function letterFor(index: number): string {
  return index < LETTERS.length
    ? LETTERS[index]
    : LETTERS[Math.floor(index / LETTERS.length) - 1] + LETTERS[index % LETTERS.length];
}

export function splitLabel(label: string): { collection: string; title: string } {
  const at = label.indexOf(": ");
  return at === -1 ? { collection: "", title: label } : { collection: label.slice(0, at), title: label.slice(at + 2) };
}

function normalise(text: string): string {
  return text
    .toLowerCase()
    .replace(/[‘’]/g, "'")
    .replace(/[–—]/g, "-")
    .replace(/[^a-z0-9:'\- ]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

interface Candidate {
  collection: string;
  title: string;
}

// How well one citation (e.g. "Topical Guide, Finger") names a source: 0 for
// not at all; higher for an exact title, then a title it contains.
function score(parts: string[], source: Candidate): number {
  let total = 0;
  let namesTitle = false;
  for (const part of parts) {
    if (part.length < 3) continue;
    if (source.title && part === source.title) {
      total += 4;
      namesTitle = true;
    } else if (source.title && (source.title.includes(part) || (source.title.length >= 4 && part.includes(source.title)))) {
      total += 2;
      namesTitle = true;
    } else if (collectionMatches(part, source.collection)) {
      total += 1;
    }
  }
  return namesTitle ? total : 0;
}

function collectionMatches(part: string, collection: string): boolean {
  return Boolean(collection) && (part === collection || collection.startsWith(`${part} `) || part.startsWith(collection));
}

// The source one citation names, or -1.
function match(citation: string, candidates: Candidate[]): number {
  const parts = citation
    .split(/,\s|:\s/)
    .map(normalise)
    .filter(Boolean);
  let best = -1;
  let bestScore = 0;
  candidates.forEach((candidate, index) => {
    const s = score(parts, candidate);
    if (s > bestScore) {
      best = index;
      bestScore = s;
    }
  });
  if (best !== -1) return best;
  // "(Topical Guide)" alone: fine when only one source is from that collection.
  const byCollection = candidates
    .map((candidate, index) => (parts.some((part) => collectionMatches(part, candidate.collection)) ? index : -1))
    .filter((index) => index !== -1);
  return parts.length === 1 && byCollection.length === 1 ? byCollection[0] : -1;
}

// A parenthesis, allowing one level inside: "(Institute Manual (Book of Mormon): …)".
const PARENTHETICAL = /\s*\(((?:[^()]|\([^()]*\))*)\)/g;

export function annotate(text: string, sources: FootnoteSource[]): Annotated {
  const candidates = sources.map((source) => {
    const { collection, title } = splitLabel(source.label);
    return { collection: normalise(collection), title: normalise(title) };
  });
  const order: number[] = []; // source indexes, in the order first cited
  const letter = (index: number) => {
    if (!order.includes(index)) order.push(index);
    return letterFor(order.indexOf(index));
  };

  const markdown = sources.length
    ? text.replace(PARENTHETICAL, (whole, inner: string) => {
        const groups = inner.split(/;\s*/);
        const matched = groups.map((group) => match(group, candidates));
        if (matched.every((index) => index === -1)) return whole;
        const kept = groups.filter((_, i) => matched[i] === -1);
        const refs = [...new Set(matched.filter((index) => index !== -1))].map((index) => {
          const l = letter(index);
          return `[${l}](#fn-${l})`;
        });
        return (kept.length ? ` (${kept.join("; ")})` : "") + refs.join("");
      })
    : text;

  if (!order.length) sources.forEach((_, index) => order.push(index));
  const footnotes = order.map((index, position) => {
    const { collection, title } = splitLabel(sources[index].label);
    return { id: sources[index].id, letter: letterFor(position), collection, title, url: sources[index].url };
  });
  return { markdown, footnotes };
}
