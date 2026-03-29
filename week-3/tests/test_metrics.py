"""Tests for evaluation metrics."""

import pytest
from src.evaluation.metrics import (
    precision_at_k, recall_at_k, mean_reciprocal_rank,
    ndcg_at_k, context_relevance_score, answer_faithfulness_score,
    image_coverage_score,
)


class TestPrecisionAtK:
    def test_all_relevant(self):
        assert precision_at_k({"a", "b", "c"}, ["a", "b", "c"], 3) == 1.0

    def test_none_relevant(self):
        assert precision_at_k({"x"}, ["a", "b", "c"], 3) == 0.0

    def test_partial(self):
        assert precision_at_k({"a", "b"}, ["a", "c", "b", "d"], 4) == 0.5

    def test_k_larger_than_list(self):
        assert precision_at_k({"a"}, ["a"], 5) == 1.0

    def test_k_zero(self):
        assert precision_at_k({"a"}, ["a"], 0) == 0.0

    def test_empty_retrieved(self):
        assert precision_at_k({"a"}, [], 3) == 0.0

    def test_k_one(self):
        assert precision_at_k({"a"}, ["a", "b"], 1) == 1.0
        assert precision_at_k({"a"}, ["b", "a"], 1) == 0.0


class TestRecallAtK:
    def test_all_found(self):
        assert recall_at_k({"a", "b"}, ["a", "b", "c"], 3) == 1.0

    def test_none_found(self):
        assert recall_at_k({"x", "y"}, ["a", "b", "c"], 3) == 0.0

    def test_partial(self):
        assert recall_at_k({"a", "b", "c"}, ["a", "d", "e"], 3) == pytest.approx(1 / 3)

    def test_empty_relevant(self):
        assert recall_at_k(set(), ["a", "b"], 3) == 0.0

    def test_k_zero(self):
        assert recall_at_k({"a"}, ["a"], 0) == 0.0

    def test_k_limits_search(self):
        assert recall_at_k({"c"}, ["a", "b", "c"], 2) == 0.0
        assert recall_at_k({"c"}, ["a", "b", "c"], 3) == 1.0


class TestMRR:
    def test_first_position(self):
        assert mean_reciprocal_rank({"a"}, ["a", "b", "c"]) == 1.0

    def test_second_position(self):
        assert mean_reciprocal_rank({"b"}, ["a", "b", "c"]) == 0.5

    def test_third_position(self):
        assert mean_reciprocal_rank({"c"}, ["a", "b", "c"]) == pytest.approx(1 / 3)

    def test_not_found(self):
        assert mean_reciprocal_rank({"x"}, ["a", "b", "c"]) == 0.0

    def test_empty(self):
        assert mean_reciprocal_rank({"a"}, []) == 0.0

    def test_multiple_relevant(self):
        # Returns reciprocal of FIRST relevant
        assert mean_reciprocal_rank({"b", "c"}, ["a", "b", "c"]) == 0.5


class TestNDCG:
    def test_perfect_ranking(self):
        assert ndcg_at_k([3.0, 2.0, 1.0], 3) == 1.0

    def test_reversed_ranking(self):
        score = ndcg_at_k([1.0, 2.0, 3.0], 3)
        assert 0.0 < score < 1.0

    def test_all_zeros(self):
        assert ndcg_at_k([0.0, 0.0, 0.0], 3) == 0.0

    def test_empty(self):
        assert ndcg_at_k([], 3) == 0.0

    def test_k_zero(self):
        assert ndcg_at_k([1.0, 2.0], 0) == 0.0

    def test_single_item(self):
        assert ndcg_at_k([5.0], 1) == 1.0

    def test_k_limits(self):
        full = ndcg_at_k([3.0, 2.0, 1.0, 0.0], 4)
        partial = ndcg_at_k([3.0, 2.0, 1.0, 0.0], 2)
        assert full == 1.0  # already sorted
        assert partial == 1.0  # top-2 still sorted


class TestContextRelevance:
    def test_full_overlap(self):
        score = context_relevance_score("machine learning", "machine learning is great")
        assert score == 1.0

    def test_no_overlap(self):
        score = context_relevance_score("quantum physics", "cooking recipes and baking")
        assert score == 0.0

    def test_partial_overlap(self):
        score = context_relevance_score("machine learning algorithms",
                                         "machine vision and deep learning")
        assert 0.0 < score < 1.0

    def test_empty_query(self):
        assert context_relevance_score("", "some context") == 0.0

    def test_case_insensitive(self):
        s1 = context_relevance_score("Python", "python programming")
        s2 = context_relevance_score("python", "Python Programming")
        assert s1 == s2


class TestAnswerFaithfulness:
    def test_fully_grounded(self):
        answer = "Python is a programming language created by Guido"
        context = "Python is a programming language created by Guido van Rossum"
        score = answer_faithfulness_score(answer, context)
        assert score > 0.5

    def test_ungrounded(self):
        answer = "Jupiter orbits Saturn every millennium"
        context = "Python is a programming language"
        score = answer_faithfulness_score(answer, context)
        assert score < 0.3

    def test_empty_answer(self):
        assert answer_faithfulness_score("", "context") == 0.0

    def test_stopwords_excluded(self):
        # "the is a" are all stopwords — effectively empty
        assert answer_faithfulness_score("the is a", "the is a") == 0.0

    def test_partial_grounding(self):
        answer = "Python helps with data science and quantum computing"
        context = "Python is great for data science projects"
        score = answer_faithfulness_score(answer, context)
        assert 0.0 < score < 1.0


class TestImageCoverage:
    def test_good_coverage(self):
        query = "neural network architecture"
        descs = ["Diagram showing neural network layers and architecture"]
        score = image_coverage_score(query, descs)
        assert score > 0.5

    def test_no_images(self):
        assert image_coverage_score("query", []) == 0.0

    def test_empty_query(self):
        assert image_coverage_score("", ["some description"]) == 0.0

    def test_no_overlap(self):
        score = image_coverage_score("quantum physics", ["recipe for chocolate cake"])
        assert score == 0.0

    def test_multiple_descriptions(self):
        query = "data visualization charts"
        descs = ["A bar chart", "A visualization of data trends"]
        score = image_coverage_score(query, descs)
        assert score > 0.0
