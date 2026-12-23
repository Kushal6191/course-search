import math

import numpy as np
import pytest

from coursesearch.retrievers import BM25

DOCS = [["apple", "banana"], ["apple", "apple", "cherry"], ["cherry"]]


def test_bm25_matches_hand_computation():
    bm = BM25(k1=1.2, b=0.75).fit(DOCS)
    s = bm.scores(["apple"])
    idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))  # apple is in 2 of 3 docs
    # avgdl = 2; doc 0 has length 2, doc 1 has length 3
    assert s[0] == pytest.approx(1 * 2.2 / (1 + 1.2) * idf)
    assert s[1] == pytest.approx(2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 1.5)) * idf)
    assert s[2] == 0


def test_unknown_terms_score_zero():
    bm = BM25().fit(DOCS)
    assert not np.any(bm.scores(["durian"]))


def test_rarer_term_gets_higher_idf():
    bm = BM25().fit(DOCS)
    assert bm.idf[bm.vocab["banana"]] > bm.idf[bm.vocab["apple"]]


def test_length_normalisation_favours_shorter_document():
    bm = BM25(b=0.75).fit([["sql"], ["sql", "joins", "views", "indexes"]])
    s = bm.scores(["sql"])
    assert s[0] > s[1]
    flat = BM25(b=0.0).fit([["sql"], ["sql", "joins", "views", "indexes"]]).scores(["sql"])
    assert flat[0] == pytest.approx(flat[1])


def test_term_frequency_saturates():
    bm = BM25().fit([["sql"] * 1 + ["x"] * 9, ["sql"] * 2 + ["x"] * 8, ["sql"] * 8 + ["x"] * 2, ["y"] * 10])
    s = bm.scores(["sql"])
    assert s[0] < s[1] < s[2]
    assert (s[2] - s[1]) / 6 < (s[1] - s[0])  # each extra occurrence adds less
    assert s[2] < (1.2 + 1) * bm.idf[bm.vocab["sql"]]  # bounded by (k1 + 1) * idf
