"""Ranking metrics on graded labels.

NDCG@k uses the exponential gain 2^grade - 1 and a log2(rank + 1) discount,
and the ideal ranking is built from every labelled course, not only the ones
a retriever returned. MRR@k and Recall@k treat grade >= 2 as relevant.
"""

import math

from coursesearch.qrels import RELEVANT_GRADE


def dcg(grades: list[int], k: int) -> float:
    return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(grades[:k]))


def ndcg_at_k(ranked: list[str], labels: dict[str, int], k: int = 10) -> float:
    ideal = dcg(sorted(labels.values(), reverse=True), k)
    if ideal == 0:
        return 0.0
    return dcg([labels.get(d, 0) for d in ranked], k) / ideal


def mrr_at_k(ranked: list[str], labels: dict[str, int], k: int = 10, threshold: int = RELEVANT_GRADE) -> float:
    for i, d in enumerate(ranked[:k], start=1):
        if labels.get(d, 0) >= threshold:
            return 1.0 / i
    return 0.0


def recall_at_k(ranked: list[str], labels: dict[str, int], k: int = 10, threshold: int = RELEVANT_GRADE) -> float:
    relevant = {d for d, g in labels.items() if g >= threshold}
    if not relevant:
        return 0.0
    return len(relevant & set(ranked[:k])) / len(relevant)
