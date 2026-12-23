"""Three retrievers over the same catalog text.

- ``BM25``: keyword baseline, written out here (Okapi BM25, Lucene IDF).
- ``LSA``: TF-IDF followed by TruncatedSVD (latent semantic analysis); ranks
  by cosine similarity in the reduced space, so a course can match a query
  through words that co-occur with the query's words.
- ``Hybrid``: reciprocal rank fusion (RRF) of the two rankings.

Each retriever returns a full score vector aligned with the catalog order;
``rank`` turns scores into a ranked list with a fixed tie-break, so results
are identical on every run and platform.
"""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from coursesearch.text import course_text, tokenize

BM25_K1 = 1.2
BM25_B = 0.75
LSA_COMPONENTS = 64
RRF_K = 60
RRF_DEPTH = 100
SVD_SEED = 2027


def rank(scores: np.ndarray, ids: list[str], k: int | None = None) -> list[str]:
    """Course ids with a positive score, best first; ties broken by catalog order."""
    rounded = np.round(scores, 9)
    order = np.lexsort((np.arange(len(scores)), -rounded))
    ranked = [ids[i] for i in order if rounded[i] > 0]
    return ranked if k is None else ranked[:k]


class BM25:
    name = "BM25 (keyword)"

    def __init__(self, k1: float = BM25_K1, b: float = BM25_B):
        self.k1 = k1
        self.b = b

    def fit(self, docs: list[list[str]]):
        vocab = {}
        rows, cols, vals = [], [], []
        for i, doc in enumerate(docs):
            counts = {}
            for t in doc:
                counts[t] = counts.get(t, 0) + 1
            for t, c in counts.items():
                rows.append(i)
                cols.append(vocab.setdefault(t, len(vocab)))
                vals.append(c)
        self.vocab = vocab
        tf = sparse.csc_matrix((vals, (rows, cols)), shape=(len(docs), len(vocab)), dtype=float)
        n_docs = len(docs)
        doc_len = np.array([len(d) for d in docs], dtype=float)
        df = np.diff(tf.indptr)
        self.idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        norm = self.k1 * (1.0 - self.b + self.b * doc_len / doc_len.mean())
        # BM25 term weight for every (doc, term) pair, stored sparse
        w = tf.tocoo()
        weights = w.data * (self.k1 + 1.0) / (w.data + norm[w.row]) * self.idf[w.col]
        self.weights = sparse.csc_matrix((weights, (w.row, w.col)), shape=tf.shape)
        self.n_docs = n_docs
        return self

    def scores(self, query_terms: list[str]) -> np.ndarray:
        out = np.zeros(self.n_docs)
        for t in query_terms:  # repeated query terms count again, as in Lucene
            j = self.vocab.get(t)
            if j is not None:
                col = self.weights[:, j]
                out[col.indices] += col.data
        return out


class LSA:
    name = "LSA (semantic)"

    def __init__(self, n_components: int = LSA_COMPONENTS, seed: int = SVD_SEED):
        self.n_components = n_components
        self.seed = seed

    def fit(self, texts: list[str]):
        self.vectorizer = TfidfVectorizer(
            tokenizer=tokenize, lowercase=False, token_pattern=None, ngram_range=(1, 2), sublinear_tf=True
        )
        x = self.vectorizer.fit_transform(texts)
        k = min(self.n_components, min(x.shape) - 1)
        self.svd = TruncatedSVD(n_components=k, algorithm="arpack", random_state=self.seed)
        self.doc_vectors = normalize(self.svd.fit_transform(x))
        return self

    def scores(self, query_text: str) -> np.ndarray:
        q = self.svd.transform(self.vectorizer.transform([query_text]))
        if not np.any(q):
            return np.zeros(self.doc_vectors.shape[0])
        return self.doc_vectors @ normalize(q)[0]


def rrf(rankings: list[list[str]], k: int = RRF_K, depth: int = RRF_DEPTH) -> dict[str, float]:
    """Reciprocal rank fusion: score(d) = sum over lists of 1 / (k + rank)."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for r, doc in enumerate(ranking[:depth], start=1):
            fused[doc] = fused.get(doc, 0.0) + 1.0 / (k + r)
    return fused


class SearchEngine:
    """Fits all three retrievers on one catalog and ranks a query with each."""

    RETRIEVERS = ("bm25", "lsa", "hybrid")
    LABELS = {"bm25": "BM25 (keyword)", "lsa": "LSA (semantic)", "hybrid": "Hybrid (RRF)"}

    def __init__(self, catalog: pd.DataFrame, n_components: int = LSA_COMPONENTS):
        self.catalog = catalog.reset_index(drop=True)
        self.ids = self.catalog["course_id"].tolist()
        texts = [course_text(r) for _, r in self.catalog.iterrows()]
        self.bm25 = BM25().fit([tokenize(t) for t in texts])
        self.lsa = LSA(n_components).fit(texts)

    def search(self, query: str, retriever: str, k: int | None = None) -> list[str]:
        if retriever == "bm25":
            return rank(self.bm25.scores(tokenize(query)), self.ids, k)
        if retriever == "lsa":
            return rank(self.lsa.scores(query), self.ids, k)
        if retriever == "hybrid":
            fused = rrf([self.search(query, "bm25"), self.search(query, "lsa")])
            scores = np.array([fused.get(i, 0.0) for i in self.ids])
            return rank(scores, self.ids, k)
        raise ValueError(f"unknown retriever {retriever!r}")

    def search_all(self, query: str, k: int = 10) -> dict[str, list[str]]:
        return {r: self.search(query, r, k) for r in self.RETRIEVERS}
