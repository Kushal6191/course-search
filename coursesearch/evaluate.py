"""Score every retriever on every query and compare them against BM25."""

import numpy as np
import pandas as pd

from coursesearch.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from coursesearch.retrievers import SearchEngine

K = 10
TARGET_LIFT = 0.10  # 10% relative improvement in mean NDCG@10 over BM25
BOOTSTRAP_SAMPLES = 10_000
PERMUTATIONS = 10_000
STATS_SEED = 2027


def per_query(engine: SearchEngine, queries: pd.DataFrame, qrels: pd.DataFrame, rare: pd.DataFrame) -> pd.DataFrame:
    labels = {qid: dict(zip(g["course_id"], g["grade"])) for qid, g in qrels.groupby("query_id")}
    rare_flag = dict(zip(rare["query_id"], rare["rare"]))
    rows = []
    for _, q in queries.iterrows():
        lab = labels[q["query_id"]]
        for r in engine.RETRIEVERS:
            ranked = engine.search(q["text"], r, K)
            rows.append(
                {
                    "query_id": q["query_id"],
                    "segment": q["segment"],
                    "rare": bool(rare_flag[q["query_id"]]),
                    "retriever": r,
                    "ndcg@10": ndcg_at_k(ranked, lab, K),
                    "mrr@10": mrr_at_k(ranked, lab, K),
                    "recall@10": recall_at_k(ranked, lab, K),
                    "top10": " ".join(ranked),
                }
            )
    return pd.DataFrame(rows)


def summarize(pq: pd.DataFrame) -> pd.DataFrame:
    """Mean metrics for every group the report shows, one row per group and retriever."""
    groups = [("All queries", pq)]
    groups.append(("Common queries", pq[~pq["rare"]]))
    groups.append(("Rare queries", pq[pq["rare"]]))
    for seg in pq["segment"].unique():
        groups.append((seg, pq[pq["segment"] == seg]))
    rows = []
    for name, g in groups:
        for r in SearchEngine.RETRIEVERS:
            s = g[g["retriever"] == r]
            rows.append(
                {
                    "group": name,
                    "retriever": r,
                    "queries": len(s),
                    "ndcg@10": s["ndcg@10"].mean(),
                    "mrr@10": s["mrr@10"].mean(),
                    "recall@10": s["recall@10"].mean(),
                }
            )
    return pd.DataFrame(rows)


def paired(pq: pd.DataFrame, challenger: str, baseline: str = "bm25", metric: str = "ndcg@10") -> dict:
    """Paired comparison of two retrievers on the same queries.

    Returns the relative lift in the mean, a 95% paired-bootstrap interval for
    it, the share of bootstrap samples at or above the 10% target, a two-sided
    sign-flip permutation p-value for the mean difference, and win/tie/loss
    counts.
    """
    wide = pq.pivot(index="query_id", columns="retriever", values=metric)
    base = wide[baseline].to_numpy()
    new = wide[challenger].to_numpy()
    n = len(base)
    rng = np.random.default_rng(STATS_SEED)

    idx = rng.integers(0, n, size=(BOOTSTRAP_SAMPLES, n))
    base_means = base[idx].mean(axis=1)
    lifts = new[idx].mean(axis=1) / base_means - 1.0
    lo, hi = np.percentile(lifts, [2.5, 97.5])

    diff = new - base
    signs = rng.choice([-1.0, 1.0], size=(PERMUTATIONS, n))
    perm = np.abs((signs * diff).mean(axis=1))
    p = (np.sum(perm >= abs(diff.mean()) - 1e-12) + 1) / (PERMUTATIONS + 1)

    return {
        "challenger": challenger,
        "baseline": baseline,
        "queries": n,
        "baseline_mean": base.mean(),
        "challenger_mean": new.mean(),
        "lift": new.mean() / base.mean() - 1.0,
        "ci_low": lo,
        "ci_high": hi,
        "share_at_target": float(np.mean(lifts >= TARGET_LIFT)),
        "p_value": p,
        "wins": int(np.sum(diff > 1e-9)),
        "ties": int(np.sum(np.abs(diff) <= 1e-9)),
        "losses": int(np.sum(diff < -1e-9)),
    }


def comparisons(pq: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, sub in (("All queries", pq), ("Common queries", pq[~pq["rare"]]), ("Rare queries", pq[pq["rare"]])):
        for challenger in ("lsa", "hybrid"):
            rows.append({"group": label, **paired(sub, challenger)})
    return pd.DataFrame(rows)


def sensitivity(catalog: pd.DataFrame, queries, qrels, rare, components=(16, 32, 64, 100, 150)) -> pd.DataFrame:
    """Mean NDCG@10 for LSA and the hybrid as the number of LSA components changes."""
    rows = []
    for k in components:
        engine = SearchEngine(catalog, n_components=k)
        pq = per_query(engine, queries, qrels, rare)
        means = pq.groupby("retriever")["ndcg@10"].mean()
        rare_means = pq[pq["rare"]].groupby("retriever")["ndcg@10"].mean()
        rows.append(
            {
                "lsa_components": k,
                "bm25": means["bm25"],
                "lsa": means["lsa"],
                "hybrid": means["hybrid"],
                "hybrid_lift": means["hybrid"] / means["bm25"] - 1.0,
                "rare_bm25": rare_means["bm25"],
                "rare_lsa": rare_means["lsa"],
                "rare_hybrid": rare_means["hybrid"],
            }
        )
    return pd.DataFrame(rows)
