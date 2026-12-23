import pandas as pd
import pytest

from coursesearch.catalog import build_catalog
from coursesearch.qrels import build_qrels, grade, rarity
from coursesearch.queries import SEGMENTS, load_queries


@pytest.fixture(scope="module")
def catalog():
    return build_catalog()


@pytest.fixture(scope="module")
def queries():
    return load_queries()


@pytest.fixture(scope="module")
def qrels(catalog, queries):
    return build_qrels(catalog, queries)


def test_thirty_queries_ten_per_segment(queries):
    assert len(queries) == 30 and queries["query_id"].is_unique
    assert queries["segment"].value_counts().to_dict() == {s: 10 for s in SEGMENTS}


def test_intents_point_at_real_catalog_values(catalog, queries):
    subtopics, topics = set(catalog["subtopic"]), set(catalog["topic"])
    for _, q in queries.iterrows():
        assert all(t in subtopics for t in q["targets"].split(";"))
        assert all(r in subtopics or r in topics for r in q["related"].split(";") if r)
        assert q["level"] in ("", "beginner", "intermediate", "advanced")


def test_every_pair_is_labelled_with_a_valid_grade(catalog, queries, qrels):
    assert len(qrels) == len(catalog) * len(queries)
    assert set(qrels["grade"]) <= {0, 1, 2, 3}
    assert not qrels.duplicated(["query_id", "course_id"]).any()


def test_every_query_has_relevant_and_best_fit_courses(qrels):
    per_query = qrels.groupby("query_id")["grade"]
    assert (per_query.apply(lambda g: (g >= 2).sum()) >= 2).all()
    # a few queries have no grade 3 course: no course in the subtopic is aimed at that segment
    assert (per_query.max() == 3).sum() >= 25


def test_labels_are_reproducible(catalog, queries, qrels):
    pd.testing.assert_frame_equal(build_qrels(catalog, queries), qrels)


def course(subtopic, level="beginner", audience="student"):
    return {"subtopic": subtopic, "topic": subtopic.split(".")[0], "level": level, "audience": audience}


def query(targets, level="", segment="student", related=""):
    return {"targets": targets, "level": level, "segment": segment, "related": related}


def test_grade_rules_with_level():
    q = query("cloud.aws", level="beginner")
    assert grade(course("cloud.aws", "beginner"), q) == 3
    assert grade(course("cloud.aws", "intermediate"), q) == 2
    assert grade(course("cloud.aws", "advanced"), q) == 1
    assert grade(course("cloud.azure"), q) == 1  # same topic
    assert grade(course("finance.fpa"), q) == 0


def test_grade_rules_without_level_use_the_segment():
    q = query("finance.investing", segment="student", related="data_analysis.statistics")
    assert grade(course("finance.investing", "advanced", "student"), q) == 3
    assert grade(course("finance.investing", "advanced", "upskiller"), q) == 2
    assert grade(course("data_analysis.statistics"), q) == 1  # listed as related
    assert grade(course("data_analysis.sql"), q) == 0


def test_rarity_rule(catalog):
    qs = pd.DataFrame(
        [
            {"query_id": "A", "text": "sql joins"},  # catalog words
            {"query_id": "B", "text": "quantum origami sql"},  # two of three terms unseen
        ]
    )
    r = rarity(catalog, qs).set_index("query_id")
    assert not r.loc["A", "rare"]
    assert r.loc["B", "rare"] and r.loc["B", "unseen_terms"] == "quantum origami"


def test_benchmark_has_both_rare_and_common_queries(catalog, queries):
    n_rare = int(rarity(catalog, queries)["rare"].sum())
    assert 5 <= n_rare <= 15
