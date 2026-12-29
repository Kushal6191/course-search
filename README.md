# Search and ranking for a learning marketplace

**[Try the live demo](https://kushalankush-course-search.streamlit.app/)** (free hosting: if it is asleep, press the wake button and wait about a minute)

**Problem:** Is smarter, meaning-based search worth building for a course marketplace?  
**What I built:** Three search methods, a graded benchmark of 30 queries and a side-by-side search app.  
**Result:** The gain was only 1.2%, against a 10% target. My call: ship keyword search first and collect real queries.  
**Data:** Synthetic: 200 generated courses.

![Course search comparing three methods](docs/screenshot.png)

Project 07 of my engineering management portfolio. The question: **does semantic retrieval put the right courses higher than keyword search for three kinds of learners, and by enough to justify building it?**

The project has four parts:

1. **Define the MVP.** One search box over course titles and descriptions, serving career switchers, upskilling professionals and students. Success is mean NDCG@10, with rare queries reported separately. The target is a 10% relative lift over keyword search.
2. **Build a benchmark.** 200 synthetic courses and 30 queries, ten per segment. Every course gets a 0-3 relevance grade for every query, computed from its subtopic, topic, level and audience, so the labels can be reproduced and never depend on the words a retriever matches.
3. **Compare three retrievers.** BM25 keyword matching (written from scratch), LSA semantic retrieval (TF-IDF plus TruncatedSVD in scikit-learn) and a hybrid that fuses the two with reciprocal rank fusion.
4. **Judge the target.** A paired bootstrap and a permutation test across queries show whether the lift is real and whether it reaches 10%.

> **Data notice.** All data is synthetic. The courses, queries and relevance labels were generated for this project; no real learners, search logs or course catalogs are used. The labels follow rules I wrote, so they test whether a retriever recovers the right subtopic, level and audience, not what real learners would click.

## Headline results (synthetic data)

| | |
|---|---|
| Mean NDCG@10, all 30 queries | BM25 0.806, LSA 0.815, hybrid 0.815 |
| Lift over BM25 | LSA +1.2% (95% CI -2.6% to +5.0%), hybrid +1.2% (-1.5% to +4.0%) |
| 10% target | **Not met.** The best setting in the sensitivity sweep reaches +4.9% |
| Mean NDCG@10, 7 rare queries | BM25 0.804, LSA 0.863, hybrid 0.855 |
| LSA lift on rare queries | +7.3% (95% CI +0.8% to +14.7%), closer to the target but from only 7 queries |
| Trade-off | LSA finds more relevant courses (Recall@10 0.946 vs 0.907) but ranks the first one lower (MRR@10 0.907 vs 0.939) |

Keyword search is hard to beat here. Course titles carry the subtopic name and most queries use the catalog's own words, so BM25 already finds most relevant courses. LSA gains when a query shares few words with the right courses ("teach computers to recognize images") and loses when a query names an exact tool ("advanced excel pivot tables and lookups"). The two rankers agree on most of their top 10, so fusing them adds little.

My MVP call from this evidence: ship BM25, log real queries, and test semantic retrieval again with a pretrained embedding model once the real rare queries are known.

The full write-up is in [`evaluation/report.md`](evaluation/report.md) and the chart is [`evaluation/ndcg.svg`](evaluation/ndcg.svg).

## How it works

| Piece | File | What it does |
|---|---|---|
| Catalog | `coursesearch/catalog.py` | Generates 200 courses: 10 topics, 4 subtopics each, 5 courses per subtopic, with level, audience, format and hours. The seed is fixed. |
| Queries | `coursesearch/queries.py` | 30 queries written the way each segment might type them, each with a structured intent: target subtopics, level and related topics. |
| Labels | `coursesearch/qrels.py` | Grades every course 0-3 for every query from its attributes. Flags rare queries by a vocabulary rule, because there is no query log. |
| Tokenizer | `coursesearch/text.py` | One analyzer for every retriever: keeps terms like `node.js` and `ci/cd` whole, drops stopwords, strips plurals. |
| Retrievers | `coursesearch/retrievers.py` | BM25 (k1 1.2, b 0.75), LSA (64 dimensions, cosine) and reciprocal rank fusion (k 60), with a fixed tie-break so rankings never change between runs. |
| Metrics | `coursesearch/metrics.py` | NDCG@10 with graded gain, MRR@10 and Recall@10. |
| Evaluation | `coursesearch/evaluate.py` | Scores every query, groups results by segment and rarity, runs the paired bootstrap and permutation test, and sweeps the LSA dimensions. |
| Report | `coursesearch/report.py`, `run.py` | Writes `data/` (catalog, queries, labels) and `evaluation/` (report, CSVs, SVG chart). |
| App | `app/streamlit_app.py` | Search box that shows all three result lists side by side, with grades for benchmark queries. |

## Run it

```bash
pip install -r requirements.txt -c constraints.txt
python run.py        # regenerates data/ and evaluation/
python -m pytest -q  # 42 tests
```

To try the search app:

```bash
pip install -r requirements-app.txt -c constraints.txt
streamlit run app/streamlit_app.py
```

## What this does not show

- Real relevance. The labels come from rules on the same attributes the catalog was built from. Real search needs human judgments or click data.
- Real catalog text. The descriptions follow a template, which suits keyword matching. Messier text could change the result either way.
- Strong statistics. Thirty queries give wide intervals, and seven rare queries give a hint, not a finding. I also changed the rare-query cut-off once after a first run (from 5 courses to 2, because the old rule called 21 of 30 queries rare). Under the old rule LSA's rare-query lift was +1.1%. The report shows both.
- Pretrained embeddings. I did not test a model such as sentence-transformers. It is the natural next step, because it knows that "images" relates to "cnns" even when the catalog never puts them together.
- The app in CI. The tests cover the app's helper function, not the Streamlit interface.

## Tools

Python (scikit-learn, NumPy, SciPy, pandas), Streamlit and pytest, with GitHub Actions running the tests on Python 3.11 to 3.13.

MIT License. Author: Kushal Swaraj Ankush.
