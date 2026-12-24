# Project: Gospel Study Companion (LDS Doctrinal RAG System)

Answers gospel questions only from Church study sources, with a footnote on every statement.
See README.md for the overview and docs/OPERATIONS.md for setup, data, deployment and env vars.

## Architecture
* **Frontend:** Next.js 16 (TypeScript/React/Tailwind) in `src/frontend/`, on Vercel. Its API routes
  proxy to the backend server-side with the shared API key; the browser never sees it.
* **Backend:** FastAPI (Python) in `src/backend/`, on Render.
* **Passage store:** Supabase Postgres. `rag_documents` / `rag_chunks` hold the passages and their
  `halfvec(1536)` embeddings (pgvector, HNSW). Filled by `scripts/ingest.py` from `data/raw/`,
  configured by `data/collections.yaml`.
* **Retrieval (`RETRIEVER_BACKEND=pgvector_bm25`, the default):** semantic search in pgvector plus BM25
  keyword search held in memory (`retrieval/sparse_bm25.py`, chunk ids only), fused by reciprocal rank.
  Core and study collections are searched separately (`GroupedRetriever`). The BM25 index is rebuilt
  when the store changes (`retrieval/refresh.py`, `POST /admin/reindex`).
* **Answers:** `gpt-4o-mini` writes from the retrieved passages only; then the claim check
  (`claims.py`, `gpt-4o` only for confusable topics in `data/confusable_pairs.yaml`), the verse check
  (`citations.py`, no AI) and the filler rules (`answer_rules.py`, `data/answer_filler.yaml`).
* **Auth:** Supabase Auth, Google sign-in (email link behind `NEXT_PUBLIC_EMAIL_SIGNIN_ENABLED`).
* **Budget guard:** every OpenAI call is priced and logged (`costs.py`, `budget.py`): $3/month and
  $0.10/day caps by default; guests get 1 AI answer, signed-in users 7 a day, admins unlimited. Past a
  limit, questions get a free passage search instead.
* **Mirror:** a Cloudflare Pages proxy (`infra/cloudflare-pages/`) serves the site at
  gospel-study-companion.pages.dev for networks that can't reach vercel.app. It passes the visitor's IP
  as `X-Mirror-Client-IP` with `X-Mirror-Secret`; the frontend trusts it only when the secret matches
  `MIRROR_SHARED_SECRET`.
* **Models:** OpenAI `gpt-4o-mini`, `gpt-4o` (claim-check escalation only) and `text-embedding-3-small`.

## Tooling & Execution Rules
1. **Python Management:** Use `uv` and `pyproject.toml` exclusively. NEVER use `pip` or `requirements.txt`. Add packages via `uv add <package>`. Run scripts via `uv run <script>`.
2. **Next.js Management:** Use `npm`. The frontend lives entirely in `src/frontend/`.
3. **Backend Performance:** The retriever (pgvector client and the in-memory BM25 index) MUST be set up once at startup using FastAPI's `@asynccontextmanager` lifespan. Never build indexes or load the store during a `/query` request.
4. **CORS:** FastAPI must use `CORSMiddleware` to allow requests from `http://localhost:3000`.
5. **Frontend State:** Next.js must manage chat history strictly using React `useState` and avoid full page reloads.
6. **Data Grounding:** All AI responses must cite the scraped LDS datasets. Do not allow hallucinated doctrines.
7. **Checks before merging:** `uv run ruff check .` and `uv run pytest`; in `src/frontend/`, `npm run lint` and `npm test`. Retrieval or answer changes need an eval (`scripts/eval_collections.py`, budget-capped); see README "Quality and testing" and KNOWN_ISSUES.md.
