"""Tests for src/backend/retrieval/hybrid.py: reciprocal rank fusion."""

from langchain_core.documents import Document

from src.backend.retrieval.hybrid import reciprocal_rank_fusion


def doc(text, topic=None):
    return Document(page_content=text, metadata={"source": "topical_guide", "topic": topic or text})


# Must match LangChain's EnsembleRetriever.

def test_fusion_rewards_passages_found_by_both():
    a, b, c = doc("a"), doc("b"), doc("c")
    fused = reciprocal_rank_fusion([[a, b], [b, c]], [0.5, 0.5])
    assert [d.page_content for d in fused] == ["b", "a", "c"]


def test_fusion_dedupes_by_text_and_keeps_first_copy():
    first, duplicate = doc("same", "first"), doc("same", "second")
    fused = reciprocal_rank_fusion([[first], [duplicate]], [0.5, 0.5])
    assert len(fused) == 1 and fused[0].metadata["topic"] == "first"


def test_fusion_ties_keep_first_seen_order():
    a, b = doc("a"), doc("b")
    assert [d.page_content for d in reciprocal_rank_fusion([[a], [b]], [0.5, 0.5])] == ["a", "b"]


def test_fusion_handles_an_empty_list():
    a = doc("a")
    assert reciprocal_rank_fusion([[a], []], [0.5, 0.5]) == [a]
