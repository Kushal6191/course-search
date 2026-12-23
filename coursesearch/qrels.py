"""Graded relevance labels (qrels) and the rare-query rule.

Every course gets a grade for every query, computed only from structured
fields (subtopic, topic, level, audience), never from the words a retriever
matches. That makes the labels reproducible and keeps them independent of
the systems being compared.

Grades:
    3  teaches a target subtopic at the level asked for; if no level was
       asked for, it also names the query's learner segment as its audience
    2  teaches a target subtopic one level away, or (no level asked) for
       another audience
    1  teaches a target subtopic two levels away, or sits in a related topic
    0  anything else

A course counts as relevant for MRR and recall when its grade is 2 or 3.
"""

from collections import Counter

import pandas as pd

from coursesearch.text import course_text, tokenize

LEVEL_RANK = {"beginner": 0, "intermediate": 1, "advanced": 2}
RELEVANT_GRADE = 2
RARE_DF = 2  # a term in at most 2 of 200 courses counts as rare (see rarity)


def _split(field: str) -> list[str]:
    return [x for x in field.split(";") if x]


def grade(course, query) -> int:
    targets = _split(query["targets"])
    if course["subtopic"] in targets:
        if query["level"]:
            gap = abs(LEVEL_RANK[course["level"]] - LEVEL_RANK[query["level"]])
            return 3 - gap
        return 3 if course["audience"] == query["segment"] else 2
    related = set(_split(query["related"])) | {t.split(".")[0] for t in targets}
    if course["topic"] in related or course["subtopic"] in related:
        return 1
    return 0


def build_qrels(catalog: pd.DataFrame, queries: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, q in queries.iterrows():
        for _, c in catalog.iterrows():
            rows.append({"query_id": q["query_id"], "course_id": c["course_id"], "grade": grade(c, q)})
    return pd.DataFrame(rows)


def document_frequency(catalog: pd.DataFrame) -> Counter:
    df = Counter()
    for _, row in catalog.iterrows():
        df.update(set(tokenize(course_text(row))))
    return df


def rarity(catalog: pd.DataFrame, queries: pd.DataFrame, threshold: int = RARE_DF) -> pd.DataFrame:
    """Flag long-tail queries from the catalog's vocabulary.

    There is no query log, so "rare" is defined by vocabulary: a query is rare
    when at least half of its terms appear in ``threshold`` or fewer courses
    (terms that appear nowhere count as rare). Each subtopic has five courses,
    so a term found in two or fewer cannot describe even a majority of one
    subtopic. A cut-off of five would flag ordinary tool names such as "excel"
    (four courses) as rare.
    """
    df = document_frequency(catalog)
    out = []
    for _, q in queries.iterrows():
        terms = tokenize(q["text"])
        n_rare = sum(df[t] <= threshold for t in terms)
        out.append(
            {
                "query_id": q["query_id"],
                "terms": " ".join(terms),
                "rare_terms": " ".join(t for t in terms if df[t] <= threshold),
                "unseen_terms": " ".join(t for t in terms if df[t] == 0),
                "rare": n_rare * 2 >= len(terms),
            }
        )
    return pd.DataFrame(out)
