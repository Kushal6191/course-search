import pandas as pd
import pytest

from coursesearch.catalog import build_catalog
from coursesearch.evaluate import paired, summarize
from coursesearch.retrievers import SearchEngine


@pytest.fixture(scope="module")
def engine():
    return SearchEngine(build_catalog())


def fake_per_query(base, new):
    rows = []
    for i, (b, n) in enumerate(zip(base, new)):
        rows.append({"query_id": f"Q{i}", "segment": "student", "rare": i == 0, "retriever": "bm25", "ndcg@10": b, "mrr@10": b, "recall@10": b})
        rows.append({"query_id": f"Q{i}", "segment": "student", "rare": i == 0, "retriever": "lsa", "ndcg@10": n, "mrr@10": n, "recall@10": n})
        rows.append({"query_id": f"Q{i}", "segment": "student", "rare": i == 0, "retriever": "hybrid", "ndcg@10": n, "mrr@10": n, "recall@10": n})
    return pd.DataFrame(rows)


def test_paired_comparison_of_identical_systems():
    pq = fake_per_query([0.5, 0.6, 0.7, 0.8], [0.5, 0.6, 0.7, 0.8])
    r = paired(pq, "lsa")
    assert r["lift"] == 0 and r["ties"] == 4 and r["p_value"] == 1.0
    assert r["share_at_target"] == 0


def test_paired_comparison_of_a_clear_gain():
    base = [0.5] * 12
    pq = fake_per_query(base, [0.6] * 12)
    r = paired(pq, "lsa")
    assert r["lift"] == pytest.approx(0.2)
    assert r["wins"] == 12 and r["share_at_target"] == 1.0
    assert r["ci_low"] == pytest.approx(0.2) and r["p_value"] < 0.01


def test_summary_groups():
    pq = fake_per_query([0.5, 0.7], [0.6, 0.8])
    s = summarize(pq).set_index(["group", "retriever"])
    assert s.loc[("All queries", "lsa"), "ndcg@10"] == pytest.approx(0.7)
    assert s.loc[("Rare queries", "bm25"), "queries"] == 1


def test_engine_finds_the_obvious_course(engine):
    for r in SearchEngine.RETRIEVERS:
        top = engine.search("kubernetes docker containers", r, 5)
        subtopics = engine.catalog.set_index("course_id").loc[top, "subtopic"]
        assert (subtopics == "cloud.kubernetes").all(), r


def test_engine_is_deterministic(engine):
    again = SearchEngine(build_catalog())
    for r in SearchEngine.RETRIEVERS:
        assert engine.search("budget variance", r) == again.search("budget variance", r)


def test_query_with_no_known_words_returns_nothing(engine):
    assert engine.search_all("zzqx wubble") == {"bm25": [], "lsa": [], "hybrid": []}
