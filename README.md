# Lake Chad Basin food-systems research: an STI landscape

**Live dashboard:** https://p-adjinsala.github.io/lake-chad-sti-landscape/ · **Technical report:** [docs/technical_report.md](docs/technical_report.md)

A reproducible Python pipeline for large-scale **science, technology and innovation (STI) analytics**: it maps who produces food-systems research on the Lake Chad Basin, with whom, on what topics, with what impact, and which topics are emerging, from 2000 to 2026.

The pipeline is generic: change the YAML config and it maps any research landscape (a country, an FAO programme area, a technology).

```
OpenAlex API ──► raw JSONL cache ──► 9 tidy tables (Parquet) ──► indicators ──┐
 (cursor paging,     (resumable)      works, authorships,        networks   ──┼──► dashboard.html
  retries, key)                       topics, SDGs, refs...       NMF topics ──┘    technical_report.md
                                                                                   tables/*.csv, networks/*.gexf
Overton / Altmetric / Dimensions / Scopus exports (CSV, matched on DOI) ───────────►  policy uptake, attention
```

## What it measures

| Question | Method | Output |
|---|---|---|
| How fast is the field growing? | Annual output, CAGR over complete years | `annual.csv`, dashboard |
| Who produces the research? | Full and **fractional** counting by country and institution | `countries.csv`, `institutions.csv` |
| Do basin countries lead their own research? | **Leadership ratio** (share of first authorships), basin first-author share over time | `countries.csv`, dashboard |
| Who works with whom? | Country and institution co-authorship networks, Louvain communities, betweenness | `networks/*.gexf`, `network_*_nodes.csv` |
| What is it about? | TF-IDF + **NMF topic model**, k chosen by UMass coherence; keyword co-occurrence map | `topics.csv`, `work_topics.csv` |
| What is emerging or declining? | Least-squares slope of each topic's share over the last 8 complete years | `topic_trends.csv` |
| Where are the research fronts? | **Bibliographic coupling** (sparse R·Rᵀ) + Louvain | `research_fronts.csv`, `coupling.gexf` |
| What is its scientific impact? | Citations, corpus h-index, **FWCI**, top-10% share, citation distribution | `summary.json`, `most_cited.csv` |
| Bibliometric laws | Bradford zones (venues), Lotka exponent (authors) | `bradford.csv`, `lotka_distribution.csv` |
| SDG alignment and funding | OpenAlex SDG classifier, funder metadata | `sdgs.csv`, `funders.csv` |
| Does science reach policy? | Overton export matched on DOI | dashboard + report section |
| Does it reach society? | Altmetric export matched on DOI; attention-citation Spearman correlation | dashboard + report section |

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"

# 1. Offline demo on SYNTHETIC records (no key needed): checks the install end to end
python -m stilandscape all --demo
#    -> demo_run/outputs/dashboard.html  (stamped "SYNTHETIC DEMO DATA")

# 2. Real run
copy .env.example .env        # macOS/Linux: cp .env.example .env
#    paste your free key from https://openalex.org/settings/api into .env
python -m stilandscape count  # one request per query: hit counts and pages needed
python -m stilandscape all    # fetch -> build -> analyze -> export-dois
```

Open `outputs/dashboard.html` in a browser. Read `outputs/technical_report.md` for methods and limitations.

### Commands

| Command | Does |
|---|---|
| `count` | Prints hits per query and the number of requests a fetch will need. Use it to tune queries. |
| `fetch [--max-records N] [--no-resume]` | Downloads every query to `data/raw/<query>.jsonl`. Interrupted runs resume where they stopped. |
| `build` | Flattens, de-duplicates and filters into `data/processed/*.parquet`. |
| `analyze` | Indicators, networks, topics, dashboard, report. |
| `export-dois` | Writes DOI lists (1,000 per file) to `outputs/doi_lists/` for Overton, Altmetric, Dimensions or Scopus. |
| `publish-docs` | Copies the dashboard, report and tables into `docs/` for GitHub Pages (refuses demo data). |
| `all` | Runs everything in order. |

## OpenAlex API key (required since February 2026)

Since 13 February 2026 the OpenAlex API needs a free key and bills requests against a daily allowance. The client reads `OPENALEX_API_KEY` from the environment or `.env` (never commit it), retries with exponential back-off on 429/5xx, and caches every page. Run `count` first and use `--max-records 500` for a trial fetch. For very large landscapes, the full OpenAlex snapshot (CC0, S3) is the cheaper route.

## Adding licensed platforms

The licensed STI platforms are not scraped. The pipeline exports DOIs and reads their CSV exports instead:

1. `python -m stilandscape export-dois`
2. Upload the DOI lists to **Overton** (policy citations) and/or **Altmetric Explorer** (attention), and export the results as CSV.
3. Save them as `data/external/overton_*.csv` and `data/external/altmetric_*.csv`, then rerun `analyze`.

Columns are matched by name with tolerance for export-format variants. The same DOI lists can be used in **Dimensions**, **Scopus** or **SciVal** to benchmark coverage.

## Adapting to another landscape

Copy `config/lake_chad_food_systems.yaml`, then edit:
- `queries`: `search` supports `AND`, `OR`, `NOT`, quotes and parentheses (no commas); `filters` takes any OpenAlex work filter (`authorships.countries`, `topics.id`, `primary_topic.field.id`, `institutions.id`, `funders.id`...).
- `focal_countries`: the countries whose leadership is measured.
- `analysis`: topic range, trend window, network thresholds.

Run with `python -m stilandscape all --config config/<your_file>.yaml`.

## Project layout

```
config/                     analysis definition (YAML)
src/stilandscape/
  ingest/openalex.py        API client: cursor paging, retries, resumable JSONL cache
  ingest/external.py        DOI export, Overton / Altmetric CSV importers
  clean.py                  OpenAlex JSON -> 9 relational tables
  indicators.py             counting, growth, leadership, impact, Bradford, Lotka, SDGs, funders
  networks.py               co-authorship, keyword and coupling networks, Louvain, GEXF export
  topics.py                 TF-IDF + NMF, coherence-based k, emerging/declining topics
  viz.py, dashboard.py      Plotly figures and the single-file HTML dashboard
  report.py                 Markdown technical report
  demo.py                   synthetic OpenAlex-shaped records (tests and demo only)
tests/                      14 tests: unit, fake-HTTP client, end-to-end CLI
```

## Tests

```bash
pytest -q
```

CI (GitHub Actions) runs the tests and the offline demo on every push.

## Limitations

OpenAlex coverage of grey literature and French-language national journals is incomplete; keyword queries trade recall for precision; affiliations are parsed automatically; citation indicators are unstable for recent works; NMF topics are word patterns that need expert naming. The technical report details each point and how to mitigate it.

## Licence

Code: MIT. OpenAlex data: CC0. Overton and Altmetric data remain under their providers' licences and are not redistributed.
