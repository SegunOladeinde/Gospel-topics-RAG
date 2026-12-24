"""Passage retrieval for the answer pipeline.

main.py only depends on the Retriever interface (base.py). pgvector.py
implements it: semantic search in Supabase Postgres (pgvector), with keyword
search either as BM25 in memory over the stored passages
(RETRIEVER_BACKEND=pgvector_bm25, the default; sparse_bm25.py) or in Postgres
(RETRIEVER_BACKEND=pgvector), fused by reciprocal rank (hybrid.py).
"""

from src.backend.retrieval.base import Retriever
from src.backend.retrieval.pgvector import (
    GroupedRetriever,
    PgvectorBm25Retriever,
    PgvectorRetriever,
    RestTransport,
    SqlTransport,
)

__all__ = [
    "GroupedRetriever",
    "PgvectorBm25Retriever",
    "PgvectorRetriever",
    "RestTransport",
    "Retriever",
    "SqlTransport",
]
