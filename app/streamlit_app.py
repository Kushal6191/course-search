"""Search the synthetic catalog with all three retrievers side by side.

Run from the repository root:

    pip install -r requirements-app.txt -c constraints.txt
    streamlit run app/streamlit_app.py

Pick one of the 30 benchmark queries to see each result's relevance grade,
or type your own query.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from coursesearch.catalog import build_catalog  # noqa: E402
from coursesearch.metrics import ndcg_at_k  # noqa: E402
from coursesearch.qrels import build_qrels  # noqa: E402
from coursesearch.queries import SEGMENTS, load_queries  # noqa: E402
from coursesearch.retrievers import SearchEngine  # noqa: E402

try:
    import streamlit as st
except ImportError:  # the tests and run.py do not need Streamlit
    st = None


def results_table(engine: SearchEngine, query: str, retriever: str, labels: dict | None = None, k: int = 10) -> pd.DataFrame:
    """One retriever's top k for a query, with the course fields a learner would scan."""
    cat = engine.catalog.set_index("course_id")
    rows = []
    for i, cid in enumerate(engine.search(query, retriever, k), start=1):
        c = cat.loc[cid]
        row = {"rank": i, "course": c["title"], "level": c["level"], "audience": c["audience"], "hours": int(c["hours"])}
        if labels is not None:
            row["grade"] = labels.get(cid, 0)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    st.set_page_config(page_title="Course search", layout="wide")
    st.title("Course search: keyword vs semantic vs hybrid")
    st.caption("All 200 courses and 30 benchmark queries are synthetic.")

    @st.cache_resource
    def setup():
        catalog = build_catalog()
        queries = load_queries()
        return SearchEngine(catalog), queries, build_qrels(catalog, queries)

    engine, queries, qrels = setup()
    options = ["(type my own)"] + [f"{q.query_id} [{SEGMENTS[q.segment]}] {q.text}" for q in queries.itertuples()]
    pick = st.selectbox("Benchmark query", options)
    labels = None
    if pick == options[0]:
        query = st.text_input("Search", "learn sql for a data analyst job")
    else:
        qid = pick.split()[0]
        query = queries.set_index("query_id").loc[qid, "text"]
        g = qrels[qrels["query_id"] == qid]
        labels = dict(zip(g["course_id"], g["grade"]))
        st.write(f"Query: **{query}**. Grade 3 = best fit, 0 = not relevant.")

    cols = st.columns(3)
    for col, r in zip(cols, SearchEngine.RETRIEVERS):
        with col:
            st.subheader(SearchEngine.LABELS[r])
            table = results_table(engine, query, r, labels)
            if labels is not None:
                st.metric("NDCG@10", f"{ndcg_at_k(engine.search(query, r, 10), labels):.3f}")
            if table.empty:
                st.write("No course matches this query.")
            else:
                st.dataframe(table, hide_index=True)


if __name__ == "__main__" and st is not None:
    main()
