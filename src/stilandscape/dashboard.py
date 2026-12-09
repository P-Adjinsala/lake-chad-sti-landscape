"""Assemble a single self-contained HTML dashboard for non-specialist readers."""
from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.io as pio

from . import viz


def _fmt_pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.0f}%"


def _tile(value: str, label: str, note: str = "") -> str:
    return (f'<div class="tile"><div class="v">{html.escape(value)}</div>'
            f'<div class="l">{html.escape(label)}</div><div class="n">{html.escape(note)}</div></div>')


def _table(df: pd.DataFrame, cols: dict[str, str], n: int = 15) -> str:
    if df is None or df.empty:
        return "<p class='muted'>No data.</p>"
    d = df[list(cols)].head(n).copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else (f"{v:.2f}" if abs(v) < 10 else f"{v:,.0f}"))
    head = "".join(f"<th>{html.escape(v)}</th>" for v in cols.values())
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>"
                   for row in d.itertuples(index=False))
    return f"<div class='tw'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def _fig(fig, first: list[bool], mode: str) -> str:
    include = mode if first[0] else False
    first[0] = False
    return pio.to_html(fig, full_html=False, include_plotlyjs=include, default_width="100%",
                       config={"displaylogo": False, "responsive": True,
                               "toImageButtonOptions": {"format": "png", "scale": 2}})


def _card(block: str | tuple[str, str]) -> str:
    """A block is HTML, or ("wide", HTML) for a full-width card."""
    if isinstance(block, tuple):
        return f'<div class="card wide">{block[1]}</div>'
    return f'<div class="card">{block}</div>'


CSS = """
:root{--surface:#fff;--page:#f6f6f4;--text:#191919;--text2:#666;--line:#e4e4e4;--accent:#257de0}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--text);
font:14px/1.5 Inter,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
header{background:#0e3d7e;color:#fff;padding:32px 40px 26px}header h1{margin:0 0 6px;font-size:24px;font-weight:650}
header p{margin:0;opacity:.85;max-width:980px}
.demo{background:#fff3cd;color:#664d03;padding:10px 40px;font-weight:600;border-bottom:1px solid #f2d98a}
main{max-width:1280px;margin:0 auto;padding:24px 28px 60px}
nav{display:flex;gap:6px;flex-wrap:wrap;margin:0 0 18px}nav a{color:var(--text);text-decoration:none;
padding:6px 12px;border:1px solid var(--line);border-radius:999px;background:var(--surface);font-size:13px}
nav a:hover{border-color:var(--accent)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:0 0 26px}
.tile{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.tile .v{font-size:26px;font-weight:650;color:var(--text)}.tile .l{color:var(--text);font-weight:500}
.tile .n{color:var(--text2);font-size:12px}
section{margin:0 0 30px}h2{font-size:18px;margin:0 0 4px}.lead{color:var(--text2);margin:0 0 12px;max-width:900px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:14px}
.card{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:8px 10px;min-width:0;overflow:hidden}
.card.wide{grid-column:1/-1}
.tw{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px}
th{text-align:left;color:var(--text2);font-weight:600;border-bottom:1px solid var(--line);padding:6px 8px}
td{border-bottom:1px solid #f0f0f0;padding:6px 8px;vertical-align:top}
.muted{color:var(--text2)}footer{color:var(--text2);font-size:12px;margin-top:30px}
@media(max-width:600px){.grid{grid-template-columns:1fr}header,main{padding-left:16px;padding-right:16px}}
"""


def build(cfg, ind: dict[str, Any], net: dict[str, Any], top: dict[str, Any], out: Path) -> Path:
    s, last, focal = ind["summary"], cfg.last_complete_year, cfg.focal_countries
    mode = cfg.outputs_cfg.get("plotlyjs", "cdn")
    first = [True]
    F = lambda fig: _fig(fig, first, mode)  # noqa: E731

    tiles = "".join([
        _tile(f"{s['n_works']:,}", "Works", f"{s['year_min']}-{s['year_max']}"),
        _tile("n/a" if s["cagr_last_decade"] is None else f"{s['cagr_last_decade'] * 100:+.1f}%",
              "Annual growth", f"CAGR {s['cagr_window']}"),
        _tile(f"{s['n_countries']}", "Countries", f"{s['n_institutions']:,} institutions"),
        _tile(_fmt_pct(s["share_intl_collab"]), "International co-authorship", "works with 2+ countries"),
        _tile(_fmt_pct(s["share_focal_first_author"]), "Basin-led", "first author in a basin country"),
        _tile(f"{s['h_index']}", "Corpus h-index", f"{s['total_citations']:,} citations"),
        _tile("n/a" if s["mean_fwci"] is None else f"{s['mean_fwci']:.2f}", "Mean FWCI", "1.00 = world average"),
        _tile(_fmt_pct(s["share_oa"]), "Open access", ""),
    ])

    sections = []
    sections.append(("output", "Output and growth",
                     "How much research is produced each year, and how open and collaborative it is.",
                     [F(viz.annual_output(ind["annual"], last)), F(viz.shares_over_time(ind["annual"], last))]))
    sections.append(("countries", "Who produces the research",
                     "Full counting credits every country on a paper; fractional counting splits each paper "
                     "between its countries. The leadership ratio shows how often a country holds first "
                     "authorship when it takes part, an indicator of research equity.",
                     [F(viz.countries_bar(ind["countries"])), F(viz.leadership(ind["countries"], focal)),
                      F(viz.focal_trends(ind["focal_trends"], last)),
                      F(viz.network(net["countries"]["graph"], "International collaboration network "
                                    "(node size = works, colour = Louvain cluster)"))]))
    sections.append(("institutions", "Institutions",
                     "The most productive organisations and how they co-publish.",
                     [_table(ind["institutions"], {"institution_name": "Institution", "country_name": "Country",
                                                   "institution_type": "Type", "works": "Works",
                                                   "citations": "Citations"}),
                      F(viz.network(net["institutions"]["graph"], "Institutional co-authorship network"))]))
    sections.append(("topics", "What the research is about",
                     f"Topics are discovered from titles and abstracts with NMF (k = {top['k']}, chosen by "
                     "UMass coherence). Trends compare each topic's share over the last "
                     f"{cfg.analysis['topics'].get('trend_window', 8)} complete years.",
                     [("wide", F(viz.topic_slopes(top["trends"]))),
                      ("wide", F(viz.topic_heatmap(top["share"], top["topics"], last))),
                      ("wide", _table(top["trends"], {"label": "Topic", "trend": "Trend", "slope_pp_per_year": "pp/year",
                                             "documents": "Works", "top_terms": "Top terms"}, n=30)),
                      ("wide", F(viz.network(net["keywords"]["graph"], "Keyword co-occurrence map "
                                             "(colour = thematic cluster)")))]))
    sections.append(("fronts", "Research fronts",
                     "Bibliographic coupling links papers that cite the same literature; its clusters are "
                     "research fronts.",
                     [_table(net["fronts"], {"front": "Front", "works": "Works", "median_year": "Median year",
                                             "citations": "Citations", "top_topics": "Dominant OpenAlex topics"}),
                      F(viz.hbar(ind["fields"], "primary_field", "works", "Works by OpenAlex field"))]))
    sections.append(("impact", "Scientific impact",
                     "Citation counts depend on age and field; FWCI (field-weighted citation impact) "
                     "corrects for both.",
                     [F(viz.citation_hist(ind["citation_dist"])),
                      _table(ind["most_cited"], {"title": "Most-cited works", "year": "Year",
                                                 "source_name": "Source", "cited_by_count": "Citations",
                                                 "fwci": "FWCI"}, n=12)]))
    sections.append(("sdg", "SDGs, funders and venues", "",
                     [F(viz.hbar(ind["sdgs"], "sdg", "works", "Works by Sustainable Development Goal")),
                      F(viz.hbar(ind["funders"], "funder", "works", "Most frequent funders")),
                      _table(ind["sources"], {"source_name": "Journal / venue", "works": "Works",
                                              "citations": "Citations", "share_oa": "OA share"}, n=15),
                      _table(ind["bradford"], {"zone": "Bradford zone", "sources": "Sources", "works": "Works"})]))
    if ind.get("policy"):
        p = ind["policy"]
        sections.append(("policy", "From science to policy (Overton)",
                         f"{p['works_cited_in_policy']} works ({p['share_cited_in_policy'] * 100:.1f}%) are cited "
                         f"in {p['policy_documents']} policy documents.",
                         [F(viz.hbar(p["by_policy_source"], "policy_source", "citations", "Citing policy sources",
                                     xaxis_title="Citations")),
                          F(viz.hbar(p["by_policy_country"], "policy_country", "citations",
                                     "Citations by policy-source country", xaxis_title="Citations"))]))
    if ind.get("attention"):
        a = ind["attention"]
        sections.append(("attention", "Societal attention (Altmetric)",
                         f"{a['works_with_attention']} works have online attention. Spearman correlation "
                         f"between attention and citations: {a['spearman_attention_vs_citations']}.",
                         [_table(a["top"], {"title": "Title", "year": "Year", "altmetric_score": "Attention score",
                                            "cited_by_count": "Citations"})]))

    nav = "".join(f'<a href="#{sid}">{html.escape(t)}</a>' for sid, t, _, _ in sections)
    body = "".join(
        f'<section id="{sid}"><h2>{html.escape(t)}</h2><p class="lead">{html.escape(lead)}</p>'
        f'<div class="grid">{"".join(_card(b) for b in blocks)}</div></section>'
        for sid, t, lead, blocks in sections)
    demo = ('<div class="demo">SYNTHETIC DEMO DATA: every number on this page is simulated to test the '
            'pipeline. Do not cite.</div>') if cfg.demo else ""
    title = cfg.outputs_cfg.get("dashboard_title", cfg.project["title"])
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>
<style>{CSS}</style></head><body>
<header><h1>{html.escape(title)}</h1><p>{html.escape(cfg.project['title'])}. Source: OpenAlex (CC0).
Prepared by {html.escape(cfg.project.get('author', ''))}.</p></header>{demo}
<main><div class="tiles">{tiles}</div><nav>{nav}</nav>{body}
<footer>Generated by stilandscape. Methods, data sources and limitations: see the technical report
(outputs/technical_report.md). Network files (GEXF) open in Gephi.</footer></main></body></html>"""
    out.write_text(page, encoding="utf-8")
    return out
