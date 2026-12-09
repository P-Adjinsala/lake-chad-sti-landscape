"""Generate the technical report (Markdown): approach, sources, findings, limitations."""
from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import pandas as pd


def _pct(x: float | None, d: int = 1) -> str:
    return "n/a" if x is None else f"{x * 100:.{d}f}%"


def _md_table(df: pd.DataFrame, cols: dict[str, str], n: int = 10) -> str:
    if df is None or df.empty:
        return "_No data._\n"
    d = df[list(cols)].head(n)
    lines = ["| " + " | ".join(cols.values()) + " |", "|" + "---|" * len(cols)]
    for row in d.itertuples(index=False):
        cells = []
        for v in row:
            if isinstance(v, float):
                v = f"{v:.2f}" if abs(v) < 10 else f"{v:,.0f}"
            cells.append(str(v).replace("|", "/"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def build(cfg, ind: dict[str, Any], net: dict[str, Any], top: dict[str, Any], out: Path) -> Path:
    s = ind["summary"]
    last = cfg.last_complete_year
    focal_names = ", ".join(ind["countries"].loc[ind["countries"]["is_focal"], "country_name"].tolist()) or "-"
    c = ind["countries"]
    top_country = c.iloc[0]
    focal_c = c[c["is_focal"]]
    partners = c[~c["is_focal"]].head(5)
    tr = top["trends"]
    emerging = tr[tr["trend"] == "emerging"]["label"].tolist()
    declining = tr[tr["trend"] == "declining"]["label"].tolist()
    lot = ind["lotka"]
    q_lines = "\n".join(f"- **{q['id']}**: {q['label']}  \n  `title_and_abstract.search: {' '.join(str(q.get('search', '')).split())}`"
                        f"  \n  filters: `{q.get('filters', {})}`" for q in cfg.queries)

    demo = ("> **SYNTHETIC DEMO DATA.** This report was generated from simulated records to test the "
            "pipeline. None of its figures describe real research output.\n\n") if cfg.demo else ""

    policy = ind.get("policy")
    attention = ind.get("attention")
    policy_txt = (f"{policy['works_cited_in_policy']} works ({_pct(policy['share_cited_in_policy'])}) are cited "
                  f"in {policy['policy_documents']} policy documents indexed by Overton."
                  if policy else "No Overton export was supplied (`data/external/overton*.csv`); policy uptake "
                  "was not measured in this run.")
    attention_txt = (f"{attention['works_with_attention']} works ({_pct(attention['share_with_attention'])}) "
                     f"received online attention tracked by Altmetric."
                     if attention else "No Altmetric export was supplied (`data/external/altmetric*.csv`); "
                     "societal attention was not measured in this run.")

    md = f"""# {cfg.project['title']}

*Technical report, generated {dt.date.today().isoformat()} by `stilandscape`. Author: {cfg.project.get('author', '')}.*

{demo}## 1. Key findings

- The corpus holds **{s['n_works']:,} works** published {s['year_min']}-{s['year_max']} in {s['n_sources']:,} venues, by {s['n_authors']:,} authors from {s['n_institutions']:,} institutions in {s['n_countries']} countries.
- Output grew by **{'n/a' if s['cagr_last_decade'] is None else f"{s['cagr_last_decade'] * 100:+.1f}%"} a year** (compound annual growth rate, {s['cagr_window']}).
- **{top_country['country_name']}** is the largest contributor ({int(top_country['works_full'])} works, full count). Among basin countries ({focal_names}), output is spread as follows: {', '.join(f"{r.country_name} {int(r.works_full)}" for r in focal_c.itertuples())}.
- **{_pct(s['share_intl_collab'], 0)}** of works are internationally co-authored; **{_pct(s['share_focal_first_author'], 0)}** have a first author based in a basin country. Main partners outside the basin: {', '.join(partners['country_name'])}.
- Scientific impact: corpus h-index **{s['h_index']}**, mean FWCI **{'n/a' if s['mean_fwci'] is None else f"{s['mean_fwci']:.2f}"}** (1.00 = world average for the same field, year and type), {_pct(s['share_uncited'], 0)} of works not yet cited.
- Emerging research topics: {', '.join(emerging) or 'none above threshold'}. Declining: {', '.join(declining) or 'none above threshold'}.
- Policy uptake: {policy_txt}
- Societal attention: {attention_txt}

## 2. Data sources

| Source | Use | Access |
|---|---|---|
| OpenAlex (OurResearch) | Works, authorships, institutions, topics, SDGs, references, citations, FWCI | REST API, free key (required since 13 Feb 2026); data CC0 |
| Overton | Citations of the corpus in policy documents | Licensed; CSV export matched on DOI |
| Altmetric | News, social media, policy and blog mentions | Licensed (Explorer); CSV export matched on DOI |
| Dimensions / Scopus / Web of Science / SciVal | Cross-validation of coverage and benchmarking | Licensed; DOI lists produced by `export-dois` |

### Search strategy

{q_lines}

Queries are run separately, cached as raw JSONL (`data/raw/`), merged and de-duplicated on the OpenAlex work ID. Each work keeps the list of queries that retrieved it.

## 3. Methods

**Cleaning.** OpenAlex JSON is flattened into nine relational tables (works, authorships, countries, topics, keywords, SDGs, references, funders, citations per year). Abstracts are rebuilt from OpenAlex's inverted index. Works outside {cfg.analysis.get('min_year', 2000)}-{last + 1} or without a title are dropped.

**Counting.** Country output is reported in full counting (one credit per participating country) and fractional counting (each work's credit split equally between its countries). The **leadership ratio** is the share of a country's works in which it holds the first-author position. Growth is a compound annual growth rate that stops at {last}, the last complete year.

**Distributions.** Bradford zones divide venues into three groups each publishing about a third of the works. Lotka's law is fitted by log-log least squares on author productivity: exponent **{'n/a' if lot.get('exponent') is None else f"{lot['exponent']:.2f}"}** (classic value about 2); {_pct(lot.get('share_single_paper_authors'), 0)} of authors have a single paper in the corpus.

**Networks.** Undirected weighted co-occurrence graphs for countries, the top {cfg.analysis['networks'].get('top_institutions', 60)} institutions and the top {cfg.analysis['networks'].get('top_keywords', 80)} keywords (minimum edge weight {cfg.analysis['networks'].get('min_edge_weight', 2)}). Bibliographic coupling links two works sharing at least {cfg.analysis['networks'].get('coupling_min_shared_refs', 2)} references, computed as a sparse product of the work-reference matrix. Communities are detected with Louvain modularity (fixed seed); centralities are weighted degree and betweenness on inverse-weight distance. All graphs are exported as GEXF.

**Topics.** Titles and abstracts are lemmatised (spaCy when installed), vectorised with TF-IDF on uni- and bi-grams, and decomposed with non-negative matrix factorisation. The number of topics is chosen among {cfg.analysis['topics'].get('k_range')} by mean UMass coherence (selected k = {top['k']}). Each work takes its dominant topic. A topic is *emerging* or *declining* when the least-squares slope of its yearly share over the last {cfg.analysis['topics'].get('trend_window', 8)} complete years exceeds a data-driven threshold (at least 0.25 percentage point a year).

## 4. Results

### 4.1 Countries

{_md_table(c, {'country_name': 'Country', 'works_full': 'Works (full)', 'works_fractional': 'Works (fractional)', 'leadership_ratio': 'Leadership ratio', 'mean_citations': 'Mean citations'}, 15)}
### 4.2 Institutions

{_md_table(ind['institutions'], {'institution_name': 'Institution', 'country_name': 'Country', 'institution_type': 'Type', 'works': 'Works', 'citations': 'Citations'}, 15)}
### 4.3 Topics and trends

{_md_table(tr, {'label': 'Topic', 'trend': 'Trend', 'slope_pp_per_year': 'Slope (pp/yr)', 'documents': 'Works', 'top_terms': 'Top terms'}, 20)}
### 4.4 Research fronts (bibliographic coupling)

{_md_table(net['fronts'], {'front': 'Front', 'works': 'Works', 'median_year': 'Median year', 'top_topics': 'Dominant topics'}, 10)}
### 4.5 Networks

{_md_table(pd.DataFrame([{'network': k, **v['stats']} for k, v in net.items() if k != 'fronts']), {'network': 'Network', 'nodes': 'Nodes', 'edges': 'Edges', 'density': 'Density', 'communities': 'Communities'})}
### 4.6 Sustainable Development Goals and funders

{_md_table(ind['sdgs'], {'sdg': 'SDG', 'works': 'Works', 'share': 'Share'}, 10)}
{_md_table(ind['funders'], {'funder': 'Funder', 'works': 'Works'}, 10)}
## 5. Limitations

- **Coverage.** OpenAlex covers more African and non-English venues than Scopus or Web of Science, but grey literature (NGO, UN and government reports) and French-language national journals remain under-indexed. Benchmark coverage against Dimensions or Scopus with the exported DOI lists before drawing country-level conclusions.
- **Search recall and precision.** Keyword queries miss relevant works that use other terms and retrieve some false positives (e.g. "Chad" as a personal name). A manual check of a random sample of 100 records is recommended, and its precision should be reported.
- **Affiliations.** Country and institution assignments rely on OpenAlex's parsing of affiliations; diaspora researchers are counted where their affiliation sits, not by nationality.
- **Citations.** Recent works have had little time to be cited; FWCI and percentile corrections help but remain unstable for works under three years old. Citation counts measure scholarly use, not development impact.
- **Topics.** NMF topics are statistical word patterns; labels are the top terms, not expert categories. They should be reviewed and named by a domain specialist before publication.
- **Partial year.** {last + 1} is incomplete and is excluded from growth rates and trend slopes.

## 6. Reproducibility

Everything is driven by `{Path(cfg.paths.root).name}/config/*.yaml`. Re-run with:

```bash
python -m stilandscape all --config config/lake_chad_food_systems.yaml
```

Raw API responses are kept in `data/raw/`; processed tables in `data/processed/` (Parquet); indicator tables in `outputs/tables/` (CSV); networks in `outputs/networks/` (GEXF).
"""
    out.write_text(md, encoding="utf-8")
    return out
