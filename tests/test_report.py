import re
import sys
from pathlib import Path

from coursesearch.catalog import build_catalog
from coursesearch.report import build
from coursesearch.retrievers import SearchEngine

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = {
    "evaluation": ("report.md", "per_query.csv", "summary.csv", "comparisons.csv", "sensitivity.csv", "ndcg.svg"),
    "data": ("catalog.csv", "queries.csv", "qrels.csv"),
}


def test_outputs_match_committed(tmp_path):
    build(tmp_path)
    for folder, names in OUTPUTS.items():
        for name in names:
            assert (tmp_path / folder / name).read_text() == (ROOT / folder / name).read_text(), name


def test_report_states_data_is_synthetic():
    assert "synthetic" in (ROOT / "evaluation" / "report.md").read_text()
    assert "synthetic" in (ROOT / "README.md").read_text().lower()


def test_readme_headline_numbers_come_from_the_report():
    readme = (ROOT / "README.md").read_text()
    section = readme.split("## Headline results")[1].split("\n## ")[0]
    report = (ROOT / "evaluation" / "report.md").read_text()
    numbers = re.findall(r"[+-]?\d+\.\d+%?", section)
    assert len(numbers) >= 10
    for n in numbers:
        assert n in report, n


def test_app_helper_runs_without_streamlit():
    sys.path.insert(0, str(ROOT / "app"))
    import streamlit_app

    table = streamlit_app.results_table(SearchEngine(build_catalog()), "sql joins", "hybrid", labels={})
    assert len(table) == 10 and list(table["rank"]) == list(range(1, 11))
    assert set(table["grade"]) == {0}
