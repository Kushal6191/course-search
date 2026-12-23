"""Write data/ and evaluation/ from the code in this package.

Everything is deterministic: fixed seeds, a fixed tie-break in rankings and
rounded numbers, so CI can regenerate the files and check they match.
"""

from pathlib import Path

import pandas as pd

from coursesearch.catalog import SEED, build_catalog
from coursesearch.evaluate import (
    BOOTSTRAP_SAMPLES,
    K,
    PERMUTATIONS,
    TARGET_LIFT,
    comparisons,
    paired,
    per_query,
    sensitivity,
    summarize,
)
from coursesearch.qrels import RARE_DF, RELEVANT_GRADE, build_qrels, rarity
from coursesearch.queries import SEGMENTS, load_queries
from coursesearch.retrievers import BM25_B, BM25_K1, LSA_COMPONENTS, RRF_DEPTH, RRF_K, SearchEngine

LABELS = SearchEngine.LABELS
EXAMPLES = ("Q10", "Q11")  # one query each way, explained in the report
GROUP_NAMES = {"All queries": "All queries", "Common queries": "Common queries", "Rare queries": "Rare queries", **SEGMENTS}


def pct(x: float, signed: bool = True) -> str:
    return f"{x * 100:+.1f}%" if signed else f"{x * 100:.1f}%"


def run_all() -> dict:
    catalog = build_catalog()
    queries = load_queries()
    qrels = build_qrels(catalog, queries)
    rare = rarity(catalog, queries)
    engine = SearchEngine(catalog)
    pq = per_query(engine, queries, qrels, rare)
    return {
        "catalog": catalog,
        "queries": queries,
        "qrels": qrels,
        "rare": rare,
        "engine": engine,
        "per_query": pq,
        "summary": summarize(pq),
        "comparisons": comparisons(pq),
        "sensitivity": sensitivity(catalog, queries, qrels, rare),
    }


def _md_table(header: list[str], rows: list[list[str]], align: str) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _bar_path(x: float, y: float, w: float, h: float, r: float = 4.0) -> str:
    """Horizontal bar anchored at x with only the data end rounded."""
    r = min(r, w, h / 2)
    return (
        f"M{x:.1f},{y:.1f} h{w - r:.1f} a{r:.1f},{r:.1f} 0 0 1 {r:.1f},{r:.1f} "
        f"v{h - 2 * r:.1f} a{r:.1f},{r:.1f} 0 0 1 {-r:.1f},{r:.1f} h{-(w - r):.1f} z"
    )


def chart_svg(summary: pd.DataFrame, target: float) -> str:
    """Grouped bar chart of mean NDCG@10, written by hand so it is identical on every run."""
    colors = {"bm25": "#257de0", "lsa": "#f47230", "hybrid": "#00b894"}
    groups = ["All queries", "Common queries", "Rare queries", *SEGMENTS]
    left, plot_w, bar_h, gap, group_gap = 200, 460, 14, 2, 22
    top = 74
    group_h = 3 * bar_h + 2 * gap
    height = top + len(groups) * (group_h + group_gap) + 30
    width = left + plot_w + 70
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Helvetica, Arial, sans-serif" font-size="13">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        '<text x="10" y="22" font-size="15" font-weight="bold" fill="#191919">'
        "Mean NDCG@10 by retriever and query group (synthetic data)</text>",
    ]
    lx = left
    for r in SearchEngine.RETRIEVERS:
        out.append(f'<rect x="{lx}" y="38" width="12" height="12" rx="2" fill="{colors[r]}"/>')
        out.append(f'<text x="{lx + 18}" y="49" fill="#191919">{LABELS[r]}</text>')
        lx += 150
    axis_bottom = top + len(groups) * (group_h + group_gap) - group_gap + 6
    for i in range(6):
        v = i / 5
        x = left + v * plot_w
        out.append(f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{axis_bottom}" stroke="#e6e6e6"/>')
        out.append(f'<text x="{x:.1f}" y="{axis_bottom + 16}" text-anchor="middle" fill="#666666">{v:.1f}</text>')
    y = top
    for g in groups:
        sub = summary[summary["group"] == g].set_index("retriever")
        n = int(sub["queries"].iloc[0])
        out.append(
            f'<text x="{left - 10}" y="{y + group_h / 2 + 5:.1f}" text-anchor="end" fill="#191919">'
            f"{GROUP_NAMES[g]} ({n})</text>"
        )
        for j, r in enumerate(SearchEngine.RETRIEVERS):
            v = float(sub.loc[r, "ndcg@10"])
            by = y + j * (bar_h + gap)
            w = v * plot_w
            out.append(
                f'<path d="{_bar_path(left, by, w, bar_h)}" fill="{colors[r]}">'
                f"<title>{GROUP_NAMES[g]}, {LABELS[r]}: NDCG@10 {v:.3f}</title></path>"
            )
            out.append(
                f'<text x="{left + plot_w + 56}" y="{by + bar_h - 3}" font-size="11" text-anchor="end" '
                f'fill="#191919">{v:.3f}</text>'
            )
        if g == "All queries":
            tx = left + target * plot_w
            out.append(
                f'<line x1="{tx:.1f}" y1="{y - 4}" x2="{tx:.1f}" y2="{y + group_h + 4}" '
                'stroke="#191919" stroke-width="1.5" stroke-dasharray="4 3"/>'
            )
            out.append(
                f'<text x="{tx + 4:.1f}" y="{y - 6}" font-size="11" fill="#191919">'
                f"10% target {target:.3f}</text>"
            )
        y += group_h + group_gap
    out.append("</svg>")
    return "\n".join(out) + "\n"


def _example(res: dict, qid: str, n: int = 5) -> str:
    q = res["queries"].set_index("query_id").loc[qid]
    lab = res["qrels"][res["qrels"]["query_id"] == qid].set_index("course_id")["grade"]
    cat = res["catalog"].set_index("course_id")
    pq = res["per_query"]
    lines = [f'**{qid} "{q["text"]}"** ({SEGMENTS[q["segment"]].lower()})', ""]
    rows = []
    tops = {r: pq[(pq["query_id"] == qid) & (pq["retriever"] == r)].iloc[0] for r in SearchEngine.RETRIEVERS}
    for i in range(n):
        row = [str(i + 1)]
        for r in SearchEngine.RETRIEVERS:
            ids = tops[r]["top10"].split()
            if i < len(ids):
                c = ids[i]
                row.append(f"{cat.loc[c, 'title']} ({int(lab.get(c, 0))})")
            else:
                row.append("-")
        rows.append(row)
    rows.append(["NDCG@10"] + [f"{tops[r]['ndcg@10']:.3f}" for r in SearchEngine.RETRIEVERS])
    lines.append(_md_table(["Rank", *(LABELS[r] for r in SearchEngine.RETRIEVERS)], rows, ["---:", "---", "---", "---"]))
    return "\n".join(lines)


def report_md(res: dict) -> str:
    catalog, queries, qrels, rare = res["catalog"], res["queries"], res["qrels"], res["rare"]
    summary, comp, sens, pq = res["summary"], res["comparisons"], res["sensitivity"], res["per_query"]
    s = summary.set_index(["group", "retriever"])
    c = comp.set_index(["group", "challenger"])
    n_rare = int(rare["rare"].sum())
    relevant = qrels[qrels["grade"] >= RELEVANT_GRADE].groupby("query_id").size()
    grade_counts = qrels["grade"].value_counts().sort_index()
    no_best = int((qrels.groupby("query_id")["grade"].max() < 3).sum())

    base = s.loc[("All queries", "bm25"), "ndcg@10"]
    target = base * (1 + TARGET_LIFT)
    best = max(("lsa", "hybrid"), key=lambda r: c.loc[("All queries", r), "lift"])
    best_c = c.loc[("All queries", best)]
    met = best_c["lift"] >= TARGET_LIFT
    best_sens = sens.loc[sens[["lsa", "hybrid"]].max(axis=1).idxmax()]
    best_sens_lift = max(best_sens["lsa"], best_sens["hybrid"]) / best_sens["bm25"] - 1

    out = []
    out.append(
        """# Evaluation report

Generated by `python run.py`. Every course, query and relevance label is
synthetic. Nothing here comes from real learners or a real catalog.
"""
    )
    out.append("## Setup\n")
    out.append(
        f"- Catalog: {len(catalog)} courses in {catalog['topic'].nunique()} topics, "
        f"{catalog['subtopic'].nunique()} subtopics of 5 courses each (seed {SEED}).\n"
        f"- Queries: {len(queries)}, ten per learner segment. "
        f"{n_rare} are rare by the vocabulary rule below; {len(queries) - n_rare} are common.\n"
        f"- Labels: a 0-3 grade for every course on every query ({len(qrels):,} pairs), computed from subtopic, "
        f"topic, level and audience. Grade counts: "
        + ", ".join(f"{g}: {int(n):,}" for g, n in grade_counts.items())
        + f". Relevant courses (grade {RELEVANT_GRADE}+) per query: "
        f"{relevant.min()} to {relevant.max()}, mean {relevant.mean():.1f}. {no_best} queries have no grade 3 "
        "course, because no course in the target subtopic is aimed at that segment; NDCG still reaches 1.0 "
        "for the best available ranking.\n"
        f"- BM25: k1 = {BM25_K1}, b = {BM25_B}, written from scratch on the shared tokenizer.\n"
        f"- LSA: TF-IDF on words and word pairs (sublinear term frequency), TruncatedSVD to "
        f"{LSA_COMPONENTS} dimensions, cosine similarity. {LSA_COMPONENTS} was set before the first run "
        "and not changed afterwards; the sensitivity table shows what other values give.\n"
        f"- Hybrid: reciprocal rank fusion of the BM25 and LSA rankings, k = {RRF_K}, top {RRF_DEPTH} from each.\n"
        f"- Metrics: NDCG@{K} with gain 2^grade - 1; MRR@{K} and Recall@{K} count grade {RELEVANT_GRADE}+ as relevant.\n"
    )

    out.append(f"## Headline: NDCG@{K} against the 10% target\n")
    rows = []
    for r in SearchEngine.RETRIEVERS:
        row = [LABELS[r]]
        for g in ("All queries", "Common queries", "Rare queries"):
            row.append(f"{s.loc[(g, r), 'ndcg@10']:.3f}")
        if r == "bm25":
            row += ["baseline", "-", "-"]
        else:
            cc = c.loc[("All queries", r)]
            row += [pct(cc["lift"]), f"{pct(cc['ci_low'])} to {pct(cc['ci_high'])}", f"{cc['p_value']:.2f}"]
        rows.append(row)
    n_all = len(queries)
    out.append(
        _md_table(
            ["Retriever", f"All ({n_all})", f"Common ({n_all - n_rare})", f"Rare ({n_rare})", "Lift vs BM25 (all)", "95% CI", "p"],
            rows,
            ["---", "---:", "---:", "---:", "---:", "---:", "---:"],
        )
    )
    out.append("")
    verdict = "met" if met else "not met"
    out.append(
        f"**Target {verdict}.** The target is a mean NDCG@{K} of at least {target:.3f} "
        f"(BM25's {base:.3f} plus 10%). The best retriever at the default setting, {LABELS[best]}, "
        f"reaches {best_c['challenger_mean']:.3f}, a lift of {pct(best_c['lift'])}. "
        + (
            f"None of {BOOTSTRAP_SAMPLES:,} paired bootstrap samples reached a 10% lift"
            if best_c["share_at_target"] == 0
            else f"{pct(best_c['share_at_target'], signed=False)} of {BOOTSTRAP_SAMPLES:,} paired bootstrap "
            "samples reached a 10% lift"
        )
        + f", and a sign-flip permutation test ({PERMUTATIONS:,} flips) gives "
        f"p = {best_c['p_value']:.2f} for any difference at all. Across the sensitivity sweep the best "
        f"lift is {pct(best_sens_lift)} ({int(best_sens['lsa_components'])} LSA dimensions), so the miss "
        "does not depend on the setting chosen.\n"
    )
    cr = c.loc[("Rare queries", "lsa")]
    closer = "but still below it" if cr["lift"] < TARGET_LIFT else "and above it on the point estimate"
    out.append(
        f"On the {n_rare} rare queries LSA does better: {pct(cr['lift'])} over BM25 (95% interval "
        f"{pct(cr['ci_low'])} to {pct(cr['ci_high'])}, p = {cr['p_value']:.2f}). That is closer to the target "
        f"{closer}, and with {n_rare} queries it is a hint, not a finding.\n"
    )

    out.append("## Why the target was missed\n" if not met else "## What drove the result\n")
    wide = pq.pivot(index="query_id", columns="retriever", values="ndcg@10")
    tops = pq.pivot(index="query_id", columns="retriever", values="top10")
    overlap = sum(len(set(a.split()) & set(b.split())) for a, b in zip(tops["bm25"], tops["lsa"])) / len(tops)
    delta = (wide["lsa"] - wide["bm25"]).sort_values()
    text = queries.set_index("query_id")["text"]
    gains = [f'{q} "{text[q]}" ({wide.loc[q, "bm25"]:.2f} to {wide.loc[q, "lsa"]:.2f})' for q in delta.index[::-1][:3]]
    losses = [f'{q} "{text[q]}" ({wide.loc[q, "bm25"]:.2f} to {wide.loc[q, "lsa"]:.2f})' for q in delta.index[:3]]
    ca = c.loc[("All queries", "lsa")]
    out.append(
        f"LSA beats BM25 on {ca['wins']} queries, ties on {ca['ties']} and loses on {ca['losses']}, "
        "so the gains and losses nearly cancel.\n\n"
        f"- Largest LSA gains: {'; '.join(gains)}. Here BM25 either orders the target courses poorly or "
        "lets general words such as \"computers\" and \"budget\" pull in courses from other topics; LSA keeps "
        "the target subtopic together at the top.\n"
        f"- Largest LSA losses: {'; '.join(losses)}. Both retrievers put the same target courses in their top "
        "five; LSA orders them worse, ranking lower-grade courses above the grade 3 ones.\n\n"
        "Three things cap the lift on this benchmark:\n\n"
        f"1. BM25 is already strong (NDCG@{K} {base:.3f}). Course titles carry the subtopic name and "
        "most queries use catalog words, so exact matching finds most relevant courses.\n"
        f"2. LSA only learns from {len(catalog)} short descriptions. It cannot know that \"images\" "
        "relates to \"cnns\" or \"debits\" to \"bookkeeping\" unless those words appear together in the "
        "catalog, and here they never do. That is the job a pretrained embedding model would do; it is "
        "not tested here.\n"
        f"3. The hybrid fuses two rankers that mostly agree: on average {overlap:.1f} of their top {K} courses "
        "are the same. Fusion helps when one finds what the other misses, and here there is little of that.\n"
    )

    out.append("## All metrics by query group\n")
    rows = []
    for g in ["All queries", "Common queries", "Rare queries", *SEGMENTS]:
        for r in SearchEngine.RETRIEVERS:
            v = s.loc[(g, r)]
            rows.append(
                [GROUP_NAMES[g], str(int(v["queries"])), LABELS[r], f"{v['ndcg@10']:.3f}", f"{v['mrr@10']:.3f}", f"{v['recall@10']:.3f}"]
            )
    out.append(
        _md_table(
            ["Group", "Queries", "Retriever", f"NDCG@{K}", f"MRR@{K}", f"Recall@{K}"],
            rows,
            ["---", "---:", "---", "---:", "---:", "---:"],
        )
    )
    out.append("")

    out.append("## Paired comparisons against BM25 (NDCG@10)\n")
    rows = []
    for _, r in comp.iterrows():
        rows.append(
            [
                r["group"],
                LABELS[r["challenger"]],
                f"{r['baseline_mean']:.3f}",
                f"{r['challenger_mean']:.3f}",
                pct(r["lift"]),
                f"{pct(r['ci_low'])} to {pct(r['ci_high'])}",
                pct(r["share_at_target"], signed=False),
                f"{r['p_value']:.2f}",
                f"{r['wins']}/{r['ties']}/{r['losses']}",
            ]
        )
    out.append(
        _md_table(
            ["Group", "Challenger", "BM25", "Challenger", "Lift", "95% CI", "Samples at 10%+", "p", "Win/tie/loss"],
            rows,
            ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        )
    )
    out.append(
        f"\nThe interval comes from {BOOTSTRAP_SAMPLES:,} paired bootstrap samples of queries; p is a two-sided "
        f"sign-flip permutation test on the per-query differences. With {n_rare} rare queries the rare-query "
        "interval is wide, and these numbers describe this query set only.\n"
    )

    out.append("## Worked examples\n")
    out.append("Top five results with each course's grade in brackets.\n")
    for qid in EXAMPLES:
        out.append(_example(res, qid))
        out.append("")
    out.append(
        "In the first example only \"teach\" and \"computers\" occur anywhere in the catalog. BM25 returns just "
        "seven courses, two of them cybersecurity courses whose goal is to \"protect computers from hackers\", "
        "and misses one deep learning course. LSA starts from the same two words but places all five deep "
        "learning courses in its top six. In the second example both retrievers put the five spreadsheet courses "
        "in their top five, so the difference is order: BM25 puts an advanced course first, LSA puts the two "
        "beginner courses first, and NDCG rewards having the grade 3 courses at the top.\n"
    )

    out.append("## Sensitivity to the number of LSA dimensions\n")
    rows = []
    for _, r in sens.iterrows():
        rows.append(
            [
                str(int(r["lsa_components"])) + (" (default)" if int(r["lsa_components"]) == LSA_COMPONENTS else ""),
                f"{r['bm25']:.3f}",
                f"{r['lsa']:.3f}",
                f"{r['hybrid']:.3f}",
                pct(r["lsa"] / r["bm25"] - 1),
                pct(r["hybrid_lift"]),
                f"{r['rare_bm25']:.3f}",
                f"{r['rare_lsa']:.3f}",
                f"{r['rare_hybrid']:.3f}",
            ]
        )
    out.append(
        _md_table(
            ["Dimensions", "BM25", "LSA", "Hybrid", "LSA lift", "Hybrid lift", "Rare BM25", "Rare LSA", "Rare hybrid"],
            rows,
            ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        )
    )
    out.append(
        "\nThis table is for transparency, not for picking a winner: choosing the best row after seeing it "
        "would overstate the lift.\n"
    )

    out.append("## Rare-query rule\n")
    out.append(
        f"There is no query log, so rarity is measured against the catalog's vocabulary. A term is rare if it "
        f"appears in {RARE_DF} or fewer of the {len(catalog)} courses (or none); a query is rare if at least half "
        "of its terms are rare. Each subtopic has five courses, so a rare term cannot describe even a majority "
        "of one subtopic.\n"
    )
    alt = rarity(catalog, queries, threshold=5)
    alt_ids = set(alt.loc[alt["rare"], "query_id"])
    alt_lift = paired(pq[pq["query_id"].isin(alt_ids)], "lsa")["lift"]
    out.append(
        f"The first draft used a cut-off of 5 courses. That flagged {len(alt_ids)} of {len(queries)} queries as "
        f"rare, which is not a tail, so it was replaced with {RARE_DF} before this write-up. The change matters: "
        f"under the old rule LSA's lift on \"rare\" queries was {pct(alt_lift)}, against {pct(cr['lift'])} now. "
        "Read the rare-query numbers with that in mind.\n"
    )
    rows = []
    rr = rare.set_index("query_id")
    for qid in rare.loc[rare["rare"], "query_id"]:
        rows.append([qid, text[qid], rr.loc[qid, "rare_terms"], rr.loc[qid, "unseen_terms"] or "-"])
    out.append(_md_table(["Query", "Text", "Rare terms", "Not in catalog"], rows, ["---", "---", "---", "---"]))
    out.append("")

    out.append("## Per-query NDCG@10\n")
    rows = []
    for _, q in queries.iterrows():
        qid = q["query_id"]
        rows.append(
            [
                qid,
                SEGMENTS[q["segment"]],
                "yes" if rr.loc[qid, "rare"] else "",
                q["text"],
                f"{wide.loc[qid, 'bm25']:.3f}",
                f"{wide.loc[qid, 'lsa']:.3f}",
                f"{wide.loc[qid, 'hybrid']:.3f}",
            ]
        )
    out.append(
        _md_table(["Query", "Segment", "Rare", "Text", "BM25", "LSA", "Hybrid"], rows, ["---", "---", "---", "---", "---:", "---:", "---:"])
    )
    out.append("")
    return "\n".join(out)


def build(root: Path) -> dict:
    root = Path(root)
    data, ev = root / "data", root / "evaluation"
    data.mkdir(exist_ok=True)
    ev.mkdir(exist_ok=True)
    res = run_all()
    fmt = "%.4f"

    res["catalog"].to_csv(data / "catalog.csv", index=False)
    q = res["queries"].merge(res["rare"][["query_id", "rare", "rare_terms"]], on="query_id")
    q.to_csv(data / "queries.csv", index=False)
    qr = res["qrels"]
    qr[qr["grade"] > 0].to_csv(data / "qrels.csv", index=False)

    res["per_query"].to_csv(ev / "per_query.csv", index=False, float_format=fmt)
    res["summary"].to_csv(ev / "summary.csv", index=False, float_format=fmt)
    res["comparisons"].to_csv(ev / "comparisons.csv", index=False, float_format=fmt)
    res["sensitivity"].to_csv(ev / "sensitivity.csv", index=False, float_format=fmt)
    base = res["summary"].set_index(["group", "retriever"]).loc[("All queries", "bm25"), "ndcg@10"]
    (ev / "ndcg.svg").write_text(chart_svg(res["summary"], base * (1 + TARGET_LIFT)))
    (ev / "report.md").write_text(report_md(res))
    return res
