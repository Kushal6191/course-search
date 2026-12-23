import numpy as np
import pytest

from coursesearch.retrievers import rank, rrf


def test_rrf_by_hand():
    fused = rrf([["a", "b", "c"], ["b", "c", "d"]], k=60)
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 63 + 1 / 62)
    assert fused["d"] == pytest.approx(1 / 63)


def test_rrf_rewards_agreement_over_one_top_spot():
    fused = rrf([["x", "both"], ["y", "both"]])
    assert fused["both"] > fused["x"] == fused["y"]


def test_rrf_depth_cuts_long_lists():
    fused = rrf([["a", "b", "c"]], depth=2)
    assert "c" not in fused


def test_rank_drops_zero_scores_and_breaks_ties_by_catalog_order():
    ids = ["C1", "C2", "C3", "C4"]
    assert rank(np.array([0.5, 0.0, 0.5, 0.9]), ids) == ["C4", "C1", "C3"]
    assert rank(np.array([0.5, 0.0, 0.5, 0.9]), ids, k=2) == ["C4", "C1"]
    # differences below 1e-9 count as ties, so rankings do not depend on float noise
    assert rank(np.array([0.3, 0.3 + 1e-12]), ["C1", "C2"]) == ["C1", "C2"]
