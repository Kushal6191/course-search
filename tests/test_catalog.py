import pandas as pd

from coursesearch.catalog import AUDIENCES, LEVELS, TOPICS, build_catalog


def test_catalog_is_deterministic():
    pd.testing.assert_frame_equal(build_catalog(), build_catalog())


def test_other_seed_gives_other_catalog():
    assert not build_catalog(1).equals(build_catalog())


def test_shape_and_ids():
    c = build_catalog()
    assert len(c) == 200
    assert c["course_id"].is_unique and c["title"].is_unique
    assert c["course_id"].iloc[0] == "C001" and c["course_id"].iloc[-1] == "C200"


def test_five_courses_per_subtopic_and_every_level_present():
    c = build_catalog()
    assert c["subtopic"].nunique() == 40
    assert (c.groupby("subtopic").size() == 5).all()
    for _, g in c.groupby("subtopic"):
        assert set(g["level"]) == set(LEVELS)
    assert set(c["audience"]) == set(AUDIENCES)


def test_description_uses_three_skills_of_its_subtopic():
    c = build_catalog()
    for _, row in c.iterrows():
        topic, sub = row["subtopic"].split(".")
        skills = TOPICS[topic]["subtopics"][sub][1]
        assert sum(s in row["description"] for s in skills) >= 3
