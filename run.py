"""Regenerate data/ and every output in evaluation/ from the code."""

from pathlib import Path

from coursesearch.report import build

if __name__ == "__main__":
    r = build(Path(__file__).resolve().parent)
    s = r["summary"].set_index(["group", "retriever"])["ndcg@10"]
    for g in ("All queries", "Rare queries"):
        print(f"{g}: NDCG@10 BM25 {s[(g, 'bm25')]:.3f}, LSA {s[(g, 'lsa')]:.3f}, hybrid {s[(g, 'hybrid')]:.3f}")
    c = r["comparisons"].set_index(["group", "challenger"])
    print(f"Hybrid lift over BM25 (all queries): {c.loc[('All queries', 'hybrid'), 'lift']:+.1%} (target +10%)")
