import math

import pytest

from coursesearch.metrics import dcg, mrr_at_k, ndcg_at_k, recall_at_k

LABELS = {"a": 3, "b": 2, "c": 0, "d": 1}


def test_dcg_by_hand():
    assert dcg([3, 2], 10) == pytest.approx(7 / 1 + 3 / math.log2(3))


def test_ndcg_by_hand():
    got = ndcg_at_k(["c", "a", "b"], LABELS)
    dcg_ = 0 + 7 / math.log2(3) + 3 / math.log2(4)
    idcg = 7 + 3 / math.log2(3) + 1 / math.log2(4)
    assert got == pytest.approx(dcg_ / idcg)
    assert got == pytest.approx(0.6299, abs=1e-4)


def test_ndcg_perfect_and_empty():
    assert ndcg_at_k(["a", "b", "d", "c"], LABELS) == pytest.approx(1.0)
    assert ndcg_at_k([], LABELS) == 0.0
    assert ndcg_at_k(["c"], {"c": 0}) == 0.0


def test_ndcg_ideal_uses_all_labels_not_only_retrieved():
    # returning only the grade 1 course is not a perfect ranking
    assert ndcg_at_k(["d"], LABELS) < 0.2


def test_ndcg_cutoff():
    assert ndcg_at_k(["c", "a"], LABELS, k=1) == 0.0


def test_mrr():
    assert mrr_at_k(["c", "d", "a"], LABELS) == pytest.approx(1 / 3)
    assert mrr_at_k(["b"], LABELS) == 1.0
    assert mrr_at_k(["c", "d"], LABELS) == 0.0  # grade 1 is not relevant
    assert mrr_at_k(["c", "a"], LABELS, k=1) == 0.0


def test_recall():
    assert recall_at_k(["a", "c"], LABELS) == 0.5
    assert recall_at_k(["b", "a"], LABELS) == 1.0
    assert recall_at_k(["c", "b", "a"], LABELS, k=2) == 0.5
    assert recall_at_k(["a"], {"x": 1}) == 0.0
