-- 006: the AI budget log, the answer cache, and passage-search chat entries.
--
-- ai_cost_logs: the estimated cost of every OpenAI call (answers, claim
-- checks, routing, embeddings, evals, ingestion), summed by the budget guard
-- (src/backend/budget.py) against MONTHLY_AI_BUDGET_USD / DAILY_AI_BUDGET_USD.
-- answer_cache: verified answers to first questions, reused for 7 days.
-- chat_messages.kind: "answer", or "search" for passage-search results.
--
-- init_db() (src/backend/database.py) creates these at startup too; run this
-- in the Supabase SQL editor if you'd rather do it yourself. Safe to re-run.

CREATE TABLE IF NOT EXISTS public.ai_cost_logs (
    id              VARCHAR PRIMARY KEY,
    created_at      TIMESTAMPTZ DEFAULT now(),
    purpose         VARCHAR NOT NULL,
    kind            VARCHAR NOT NULL,
    model           VARCHAR NOT NULL,
    input_tokens    INTEGER NOT NULL DEFAULT 0,
    output_tokens   INTEGER NOT NULL DEFAULT 0,
    usd             DOUBLE PRECISION NOT NULL DEFAULT 0,
    user_identifier VARCHAR,
    is_admin        BOOLEAN NOT NULL DEFAULT false
);
CREATE INDEX IF NOT EXISTS ix_ai_cost_logs_created ON public.ai_cost_logs (created_at);

CREATE TABLE IF NOT EXISTS public.answer_cache (
    key          VARCHAR PRIMARY KEY,
    question     TEXT NOT NULL,
    answer       TEXT NOT NULL,
    sources      JSON NOT NULL,
    source_links JSON NOT NULL,
    created_at   TIMESTAMPTZ DEFAULT now()
);

ALTER TABLE public.chat_messages
    ADD COLUMN IF NOT EXISTS kind VARCHAR NOT NULL DEFAULT 'answer';

ALTER TABLE public.ai_cost_logs ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.answer_cache ENABLE ROW LEVEL SECURITY;
