"""Retrieval and RAG evaluation metrics."""

from __future__ import annotations

import math
import re


def precision_at_k(relevant_ids: set[str], retrieved_ids: list[str], k: int) -> float:
    """Precision@K: fraction of top-k results that are relevant."""
    if k <= 0:
        return 0.0
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0
    relevant_in_k = sum(1 for rid in top_k if rid in relevant_ids)
    return relevant_in_k / len(top_k)


def recall_at_k(relevant_ids: set[str], retrieved_ids: list[str], k: int) -> float:
    """Recall@K: fraction of relevant items found in top-k."""
    if not relevant_ids or k <= 0:
        return 0.0
    top_k = retrieved_ids[:k]
    found = sum(1 for rid in top_k if rid in relevant_ids)
    return found / len(relevant_ids)


def mean_reciprocal_rank(relevant_ids: set[str], retrieved_ids: list[str]) -> float:
    """MRR: reciprocal of the rank of the first relevant result."""
    for i, rid in enumerate(retrieved_ids, 1):
        if rid in relevant_ids:
            return 1.0 / i
    return 0.0


def ndcg_at_k(relevance_scores: list[float], k: int) -> float:
    """Normalized Discounted Cumulative Gain at K."""
    if k <= 0 or not relevance_scores:
        return 0.0

    # DCG
    dcg = 0.0
    for i, score in enumerate(relevance_scores[:k]):
        dcg += score / math.log2(i + 2)  # i+2 because log2(1)=0

    # Ideal DCG
    ideal = sorted(relevance_scores, reverse=True)[:k]
    idcg = 0.0
    for i, score in enumerate(ideal):
        idcg += score / math.log2(i + 2)

    if idcg == 0:
        return 0.0
    return dcg / idcg


def context_relevance_score(query: str, context_text: str) -> float:
    """Heuristic context relevance: keyword overlap between query and context."""
    query_words = set(re.findall(r'\w+', query.lower()))
    context_words = set(re.findall(r'\w+', context_text.lower()))
    if not query_words:
        return 0.0
    overlap = query_words & context_words
    return len(overlap) / len(query_words)


def answer_faithfulness_score(answer: str, context_text: str) -> float:
    """Heuristic: how much of the answer is grounded in context."""
    answer_words = set(re.findall(r'\w+', answer.lower()))
    context_words = set(re.findall(r'\w+', context_text.lower()))
    # Remove common stopwords
    stopwords = {"the", "a", "an", "is", "are", "was", "were", "be", "been",
                 "being", "have", "has", "had", "do", "does", "did", "will",
                 "would", "could", "should", "may", "might", "can", "shall",
                 "of", "in", "to", "for", "with", "on", "at", "from", "by",
                 "and", "or", "but", "not", "no", "it", "this", "that"}
    answer_words -= stopwords
    context_words -= stopwords
    if not answer_words:
        return 0.0
    grounded = answer_words & context_words
    return len(grounded) / len(answer_words)


def image_coverage_score(query: str, image_descriptions: list[str]) -> float:
    """How well do retrieved images cover the query."""
    if not image_descriptions:
        return 0.0
    query_words = set(re.findall(r'\w+', query.lower()))
    if not query_words:
        return 0.0
    all_desc_words: set[str] = set()
    for desc in image_descriptions:
        all_desc_words.update(re.findall(r'\w+', desc.lower()))
    overlap = query_words & all_desc_words
    return len(overlap) / len(query_words)
