# Gospel Study Companion

Ask a gospel question and get a short answer drawn only from Church study sources, with a footnote on every statement pointing to the passage it came from.

**Live:** [gospel-topics-rag.vercel.app](https://gospel-topics-rag.vercel.app)

<table>
  <tr>
    <td width="56%"><img src="docs/screenshots/answer-desktop.jpg" alt="An answer on desktop, with footnotes a, b and c linking to Institute Manual and Topical Guide sections"></td>
    <td width="22%"><img src="docs/screenshots/answer-phone.jpg" alt="The same answer on a phone"></td>
    <td width="22%"><img src="docs/screenshots/passage-search-phone.jpg" alt="Passage search on a phone: the matching Institute Manual section with a link to Gospel Library"></td>
  </tr>
  <tr>
    <td align="center"><sub>Answer with footnotes (desktop)</sub></td>
    <td align="center"><sub>Answer (phone)</sub></td>
    <td align="center"><sub>Free passage search</sub></td>
  </tr>
</table>

## The problem

General AI chatbots answer religious questions fluently and often wrongly: they blend sources, invent quotations and cite verses that don't say what they claim. For someone studying the gospel, a confident wrong answer is worse than none.

This app answers only from Church study sources: the Topical Guide, Bible Dictionary, Gospel Topics, two Institute manuals and Church History Topics (15,131 passages). Every statement carries a footnote that opens the source in Gospel Library. Each answer is checked against its passages before it is shown. When the sources don't cover a question, the app says so instead of guessing.

## Key results

From the latest end-to-end evaluation (`eval/quality_v3.json`, 53 questions, real retrieval and models):

| Measure | Result |
|---|---|
| Faithfulness: answer claims supported by the shown passages (gpt-4o-mini judge) | **95.2%** (258 of 271) |
| Scripture references verified against the passages | **100%** (46 of 46) |
| Off-topic questions declined (e.g. "What is the population of Lagos?") | **5 of 5**, with 0 answerable questions declined |
| Hardest questions judged fully faithful (gpt-4o judge) | 8 of 10 |
| Cost per answer, including the claim check | **about $0.0015** |
| Hard spending cap | **$3 a month** and $0.10 a day, evals included |
| When the cap or a user's limit is reached | free passage search, with no AI cost |
| Server memory | **about 165 MB** (512 MB instance) |

## How it works

```mermaid
flowchart LR
    U[Browser] -->|question| V["Next.js on Vercel<br/>chat UI, API proxy"]
    U <-->|Google sign-in| A[Supabase Auth]
    V -->|"API key, user role"| R["FastAPI on Render<br/>router, retrieval, checks"]
    R -->|"semantic search, passages"| P[("Supabase Postgres<br/>pgvector + passages")]
    R -->|"keyword search"| B["BM25 index<br/>in memory"]
    R -->|"answer, claim check"| O[OpenAI]
    R -->|"spend, limits, chats"| P
```

The browser only talks to Vercel. The Next.js API routes forward each question to Render server-side, add the shared API key and the signed-in user's role, and stream the answer back. The key never reaches the browser.

**1. Retrieval.** A small router first decides whether the message is small talk, a follow-up or a new topic, and rewrites follow-ups ("What did he see?") into full questions. Then two searches run together:
- semantic search with pgvector over passage embeddings (`text-embedding-3-small`);
- keyword search with BM25.

The main reference collections and the study manuals are searched separately, so the manuals can't crowd out the older sources. A study section is added when it is close to the question. A question that names a verse ("Alma 32"), or a name that stands for one ("Moroni's promise"), puts sections about that passage first. Passages titled with the question's whole name ("Liberty Jail") rank above titles that only share one word of it ("Liberty").

**2. Grounded answer.** `gpt-4o-mini` writes a short answer from the retrieved passages only, citing a source after each statement, and declines when they don't cover the question. Summing-up and interpretive filler ("This suggests…", "In summary…") is removed by rules kept in a config file. A sentence with a citation is never deleted, only trimmed or flagged.

**3. Claim check.** A second call reads each sentence against the passages: supported, not needed, or unsupported. Unsupported sentences are rewritten to what the passages say, or removed. Answers that mention both of two things people often confuse (the brother of Jared's 16 stones and the interpreters; the seer stone and the Urim and Thummim) are checked by `gpt-4o` instead, about 1 answer in 9.

**4. Verse check.** Every scripture reference is checked in code, without AI. The verse must be named in a shown passage next to words from the sentence it supports. Otherwise it is corrected to the verse the passage gives, narrowed to the chapter, or removed. A range such as "Ether 2:19–3:6" in a section title confirms the chapter, never a single verse.

**5. Budget guard.** Every OpenAI call is priced and logged. Before a question is answered, the day's and month's spend are checked against their caps. Guests get 1 AI answer and signed-in users 7 a day. Past any limit, the question gets a passage search instead: the matching passages, with links, at no AI cost.

## Engineering decisions and trade-offs

- **pgvector instead of FAISS, for memory.** The FAISS and BM25 files held everything in RAM, about 290–375 MB on a 512 MB instance. Vectors now live in Supabase (`halfvec`, which halves storage with identical neighbours on the eval). The in-memory BM25 keeps only word ids and chunk ids in flat arrays (about 6 MB), and text comes back with the database query. Startup memory fell to about 160 MB, and new collections are searchable without a redeploy.
- **gpt-4o only where it pays.** The larger model catches false links between confusable topics that gpt-4o-mini misses. Using it for every check would multiply the cost, so it runs only for answers that name both sides of a known pair. It's switched with `CLAIM_ESCALATION_ENABLED`, and its cost counts in the same budget.
- **A hard budget, with a free fallback.** The app has a fixed monthly cap instead of open-ended spend. When it's reached, users still get useful results from passage search, not an error page.
- **Separate searches for old and new collections.** One shared search let the 4,971 manual passages displace better sources on 16 of 27 existing questions. Searching the groups separately and adding at most 2 study sections fixed that.
- **Rules in code where code is reliable.** Verse checking, filler removal and sentence tidying are deterministic and unit-tested. AI is used for what code can't judge: whether a sentence is supported.
- **Evals before every merge.** Retrieval changes run a free retrieval eval (no question may get worse). Answer changes run a paid end-to-end eval capped per run; the cap is checked before every call. A change that makes any question worse is fixed or explained before it ships.
- **Known limits written down.** Where the data falls short, the issue is recorded rather than hidden (see [KNOWN_ISSUES.md](KNOWN_ISSUES.md)).

## Quality and testing

- **CI on every pull request** (GitHub Actions): ruff, and about 490 backend tests (pytest, 70% coverage gate, currently about 93%). On the frontend: ESLint, 88 tests and a production build.
- **Evals:**
  - `scripts/eval_collections.py` runs the 53 questions in `tests/eval/questions.json`. It checks retrieval relevance, faithfulness, verified references, declines and cost, and compares the result with the main branch.
  - `scripts/eval_phrases.py` shows passage search before and after a ranking change.
  - Results are committed under `eval/`.
- **Known issues:** [KNOWN_ISSUES.md](KNOWN_ISSUES.md). For example, "What did the brother of Jared see?" misses Ether 3:6, because the scripture text itself isn't ingested yet.

## Tech stack

- **Frontend:** Next.js 16, React, TypeScript, Tailwind CSS, on Vercel
- **Backend:** Python 3.12, FastAPI, LangChain, `uv`, on Render
- **Data and auth:** Supabase (Postgres, pgvector, Auth with Google sign-in)
- **Search:** pgvector semantic search plus an in-memory BM25 index
- **Models:** OpenAI `gpt-4o-mini` (answers, claim check), `gpt-4o` (confusable topics only), `text-embedding-3-small`

## Content and disclaimer

This is not an official product of The Church of Jesus Christ of Latter-day Saints. All content comes from Church study materials published at [churchofjesuschrist.org](https://www.churchofjesuschrist.org), and every footnote links to the source page in Gospel Library. Answers are study aids, not Church statements of doctrine.

## How it was built

Built by Segun Oladeinde, using AI-assisted development (Claude Code) for implementation. I directed the plan, reviewed every change, tested it and made the trade-off decisions.

## Local setup

```bash
# Backend (from the repository root)
uv sync
uv run uvicorn src.backend.main:app --reload --port 8000   # http://localhost:8000/docs

# Frontend
cd src/frontend
npm ci
npm run dev                                                # http://localhost:3000

# Checks
uv run ruff check . && uv run pytest
cd src/frontend && npm run lint && npm test
```

Create a `.env` in the repository root (never commit it). The environment variables for the backend and the frontend are listed in [docs/OPERATIONS.md](docs/OPERATIONS.md#backend-on-render), with database setup, ingestion and deployment.
