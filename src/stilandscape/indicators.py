"""Bibliometric and scientometric indicators.

Conventions
-----------
* Full counting: a work counts 1 for every country / institution on it.
* Fractional counting: a work's credit is split equally between its countries,
  so country totals sum to the number of works (no double counting).
* Growth rates and trend slopes stop at `last_complete_year`; the current
  year is partial and would bias them downwards.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

try:
    import pycountry
except ImportError:  # pragma: no cover
    pycountry = None


def country_name(code: str | None) -> str:
    if not code:
        return "Unknown"
    if pycountry:
        c = pycountry.countries.get(alpha_2=code.upper())
        if c:
            return getattr(c, "common_name", None) or c.name
    return code


def h_index(citations: pd.Series) -> int:
    c = np.sort(citations.fillna(0).to_numpy())[::-1]
    return int(np.sum(c >= np.arange(1, len(c) + 1)))


def cagr(series: pd.Series, start: int, end: int) -> float | None:
    """Compound annual growth rate between two years of a year-indexed series."""
    if start not in series.index or end not in series.index or end <= start:
        return None
    a, b = series.loc[start], series.loc[end]
    if a <= 0 or b <= 0:
        return None
    return (b / a) ** (1 / (end - start)) - 1


# ---------------------------------------------------------------------------
def summary(t: dict[str, pd.DataFrame], focal: list[str], last_year: int) -> dict[str, Any]:
    w = t["works"]
    yearly = w.groupby("year").size()
    complete = yearly[yearly.index <= last_year]
    # growth over the last decade of complete years
    start = max(int(complete.index.min()), last_year - 10) if len(complete) else None
    focal_set = set(focal)
    has_focal = w["countries"].fillna("").str.split(";").map(lambda cs: bool(focal_set & set(cs)))
    first_focal = w["first_author_countries"].fillna("").str.split(";").map(lambda cs: bool(focal_set & set(cs)))
    fwci = pd.to_numeric(w["fwci"], errors="coerce")
    return {
        "n_works": int(len(w)),
        "year_min": int(w["year"].min()),
        "year_max": int(w["year"].max()),
        "n_sources": int(w["source_id"].nunique()),
        "n_authors": int(t["authorships"]["author_id"].nunique()) if not t["authorships"].empty else 0,
        "n_institutions": int(t["authorships"]["institution_id"].nunique()) if not t["authorships"].empty else 0,
        "n_countries": int(t["work_countries"]["country"].nunique()) if not t["work_countries"].empty else 0,
        "total_citations": int(w["cited_by_count"].sum()),
        "mean_citations": float(w["cited_by_count"].mean()),
        "median_citations": float(w["cited_by_count"].median()),
        "share_uncited": float((w["cited_by_count"] == 0).mean()),
        "h_index": h_index(w["cited_by_count"]),
        "mean_fwci": float(fwci.mean()) if fwci.notna().any() else None,
        "share_top10pct": float(w["top10pct"].astype("boolean").mean()) if w["top10pct"].notna().any() else None,
        "share_oa": float(w["is_oa"].mean()),
        "share_intl_collab": float((w["n_countries"] > 1).mean()),
        "share_with_focal_author": float(has_focal.mean()),
        "share_focal_first_author": float(first_focal.mean()),
        "cagr_last_decade": cagr(complete, start, last_year) if start else None,
        "cagr_window": f"{start}-{last_year}" if start else None,
        "mean_authors_per_work": float(w["n_authors"].mean()),
    }


def annual_output(t: dict[str, pd.DataFrame], focal: list[str]) -> pd.DataFrame:
    w = t["works"].copy()
    focal_set = set(focal)
    w["intl"] = w["n_countries"] > 1
    w["focal_first"] = w["first_author_countries"].fillna("").str.split(";").map(lambda cs: bool(focal_set & set(cs)))
    w["fwci_num"] = pd.to_numeric(w["fwci"], errors="coerce")
    g = w.groupby("year")
    out = pd.DataFrame({
        "works": g.size(),
        "citations": g["cited_by_count"].sum(),
        "share_oa": g["is_oa"].mean(),
        "share_intl_collab": g["intl"].mean(),
        "share_focal_first_author": g["focal_first"].mean(),
        "mean_fwci": g["fwci_num"].mean(),
    }).reset_index()
    return out


def output_by_query(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    w = t["works"][["work_id", "year", "query_ids"]].copy()
    w["query_id"] = w["query_ids"].str.split(";")
    w = w.explode("query_id")
    return w.groupby(["year", "query_id"]).size().rename("works").reset_index()


def country_contribution(t: dict[str, pd.DataFrame], focal: list[str]) -> pd.DataFrame:
    wc = t["work_countries"]
    w = t["works"][["work_id", "n_countries", "cited_by_count", "first_author_countries"]]
    df = wc.merge(w, on="work_id")
    df["fractional"] = 1 / df["n_countries"].clip(lower=1)
    df["is_first"] = [c in (f or "").split(";") for c, f in zip(df["country"], df["first_author_countries"])]
    g = df.groupby("country")
    out = pd.DataFrame({
        "works_full": g.size(),
        "works_fractional": g["fractional"].sum(),
        "first_author_works": g["is_first"].sum(),
        "citations": g["cited_by_count"].sum(),
    })
    out["mean_citations"] = out["citations"] / out["works_full"]
    out["share_full"] = out["works_full"] / len(t["works"])
    # Leadership ratio: how often the country leads (first author) when it takes part.
    out["leadership_ratio"] = out["first_author_works"] / out["works_full"]
    out = out.reset_index()
    out["country_name"] = out["country"].map(country_name)
    out["is_focal"] = out["country"].isin(focal)
    return out.sort_values("works_full", ascending=False).reset_index(drop=True)


def focal_country_trends(t: dict[str, pd.DataFrame], focal: list[str]) -> pd.DataFrame:
    df = t["work_countries"].merge(t["works"][["work_id", "year"]], on="work_id")
    df = df[df["country"].isin(focal)]
    out = df.groupby(["year", "country"]).size().rename("works").reset_index()
    out["country_name"] = out["country"].map(country_name)
    return out


def top_institutions(t: dict[str, pd.DataFrame], n: int) -> pd.DataFrame:
    a = t["authorships"].dropna(subset=["institution_id"])
    a = a.drop_duplicates(["work_id", "institution_id"])
    a = a.merge(t["works"][["work_id", "cited_by_count"]], on="work_id")
    g = a.groupby(["institution_id", "institution_name", "institution_country", "institution_type"], dropna=False)
    out = g.agg(works=("work_id", "nunique"), citations=("cited_by_count", "sum")).reset_index()
    out["country_name"] = out["institution_country"].map(country_name)
    return out.sort_values(["works", "citations"], ascending=False).head(n).reset_index(drop=True)


def institution_types(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    a = t["authorships"].dropna(subset=["institution_id"]).drop_duplicates(["work_id", "institution_type"])
    return a["institution_type"].fillna("unknown").value_counts().rename_axis("institution_type").rename("works").reset_index()


def top_sources(t: dict[str, pd.DataFrame], n: int) -> pd.DataFrame:
    w = t["works"].dropna(subset=["source_name"])
    g = w.groupby(["source_id", "source_name", "source_type"], dropna=False)
    out = g.agg(works=("work_id", "size"), citations=("cited_by_count", "sum"),
                share_oa=("is_oa", "mean")).reset_index()
    return out.sort_values("works", ascending=False).head(n).reset_index(drop=True)


def bradford_zones(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Bradford's law: split sources into three zones each holding ~1/3 of the articles."""
    counts = t["works"].dropna(subset=["source_name"]).groupby("source_name").size().sort_values(ascending=False)
    if counts.empty:
        return pd.DataFrame(columns=["zone", "sources", "works"])
    cum = counts.cumsum() / counts.sum()
    zone = np.where(cum <= 1 / 3, 1, np.where(cum <= 2 / 3, 2, 3))
    # The source that crosses a threshold belongs to the zone it completes.
    df = pd.DataFrame({"source_name": counts.index, "works": counts.values, "zone": zone})
    return df.groupby("zone").agg(sources=("source_name", "size"), works=("works", "sum")).reset_index()


def lotka(t: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Lotka's law: number of authors with x papers ~ C / x^n. Fit n by log-log OLS."""
    a = t["authorships"].dropna(subset=["author_id"]).drop_duplicates(["work_id", "author_id"])
    if a.empty:
        return {"exponent": None, "distribution": pd.DataFrame()}
    per_author = a.groupby("author_id").size()
    dist = per_author.value_counts().sort_index().rename_axis("papers").rename("authors").reset_index()
    if len(dist) < 3:
        return {"exponent": None, "distribution": dist}
    x, y = np.log(dist["papers"]), np.log(dist["authors"])
    slope, _ = np.polyfit(x, y, 1)
    return {"exponent": float(-slope), "distribution": dist,
            "share_single_paper_authors": float((per_author == 1).mean())}


def field_mix(t: dict[str, pd.DataFrame], level: str = "primary_field", n: int = 15) -> pd.DataFrame:
    w = t["works"]
    return w[level].fillna("Unclassified").value_counts().head(n).rename_axis(level).rename("works").reset_index()


def sdg_profile(t: dict[str, pd.DataFrame], min_score: float = 0.4) -> pd.DataFrame:
    s = t["sdgs"]
    if s.empty:
        return pd.DataFrame(columns=["sdg", "works", "share"])
    s = s[s["score"].fillna(0) >= min_score].drop_duplicates(["work_id", "sdg"])
    out = s.groupby("sdg").size().rename("works").reset_index().sort_values("works", ascending=False)
    out["share"] = out["works"] / len(t["works"])
    return out.reset_index(drop=True)


def top_funders(t: dict[str, pd.DataFrame], n: int) -> pd.DataFrame:
    f = t["funders"]
    if f.empty:
        return pd.DataFrame(columns=["funder", "works"])
    f = f.drop_duplicates(["work_id", "funder"])
    out = f.groupby("funder").size().rename("works").reset_index().sort_values("works", ascending=False)
    out["share_of_funded"] = out["works"] / f["work_id"].nunique()
    return out.head(n).reset_index(drop=True)


def citation_distribution(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    bins = [-1, 0, 1, 5, 10, 25, 50, 100, math.inf]
    labels = ["0", "1", "2-5", "6-10", "11-25", "26-50", "51-100", ">100"]
    c = pd.cut(t["works"]["cited_by_count"], bins=bins, labels=labels)
    return c.value_counts().reindex(labels).rename_axis("citations").rename("works").reset_index()


def most_cited(t: dict[str, pd.DataFrame], n: int) -> pd.DataFrame:
    cols = ["work_id", "title", "year", "source_name", "cited_by_count", "fwci", "doi", "countries"]
    return t["works"].sort_values("cited_by_count", ascending=False)[cols].head(n).reset_index(drop=True)


def policy_uptake(t: dict[str, pd.DataFrame], overton: pd.DataFrame | None) -> dict[str, Any] | None:
    """Science -> policy linkage from an Overton export (see ingest/external.py)."""
    if overton is None or overton.empty:
        return None
    from .ingest.external import normalise_doi
    w = t["works"].assign(doi_n=t["works"]["doi"].map(normalise_doi))
    m = overton.merge(w[["work_id", "doi_n", "year", "primary_field"]], left_on="doi", right_on="doi_n")
    cited = m["work_id"].nunique()
    return {
        "works_cited_in_policy": int(cited),
        "share_cited_in_policy": cited / max(len(w), 1),
        "policy_documents": int(m["policy_doc_id"].nunique()),
        "by_policy_source": m.groupby("policy_source").size().sort_values(ascending=False).head(15)
                            .rename("citations").reset_index(),
        "by_policy_country": m.groupby("policy_country").size().sort_values(ascending=False).head(15)
                             .rename("citations").reset_index(),
        "by_field": m.drop_duplicates("work_id").groupby("primary_field").size()
                    .sort_values(ascending=False).rename("works").reset_index(),
    }


def attention(t: dict[str, pd.DataFrame], altmetric: pd.DataFrame | None) -> dict[str, Any] | None:
    """Societal attention from an Altmetric export (see ingest/external.py)."""
    if altmetric is None or altmetric.empty:
        return None
    from .ingest.external import normalise_doi
    w = t["works"].assign(doi_n=t["works"]["doi"].map(normalise_doi))
    m = w.merge(altmetric, left_on="doi_n", right_on="doi", how="left", suffixes=("", "_alt"))
    tracked = m["altmetric_score"].notna()
    score = pd.to_numeric(m["altmetric_score"], errors="coerce")
    rho = None
    if tracked.sum() > 10:
        rho = float(pd.Series(score[tracked]).rank().corr(m.loc[tracked, "cited_by_count"].rank()))
    return {
        "works_with_attention": int(tracked.sum()),
        "share_with_attention": float(tracked.mean()),
        "median_score_tracked": float(score[tracked].median()) if tracked.any() else None,
        "spearman_attention_vs_citations": rho,
        "mention_totals": {c: float(pd.to_numeric(m[c], errors="coerce").sum())
                           for c in ["news_mentions", "policy_mentions", "x_mentions", "blog_mentions",
                                     "mendeley_readers"] if c in m},
        "top": m.loc[tracked].sort_values("altmetric_score", ascending=False)
                [["title", "year", "altmetric_score", "cited_by_count"]].head(15),
    }


def compute_all(t: dict[str, pd.DataFrame], cfg) -> dict[str, Any]:
    focal, n, last = cfg.focal_countries, cfg.analysis.get("top_n", 20), cfg.last_complete_year
    from .ingest.external import load_altmetric, load_overton
    res = {
        "summary": summary(t, focal, last),
        "annual": annual_output(t, focal),
        "by_query": output_by_query(t),
        "countries": country_contribution(t, focal),
        "focal_trends": focal_country_trends(t, focal),
        "institutions": top_institutions(t, n),
        "institution_types": institution_types(t),
        "sources": top_sources(t, n),
        "bradford": bradford_zones(t),
        "lotka": lotka(t),
        "fields": field_mix(t, "primary_field"),
        "subfields": field_mix(t, "primary_subfield", n),
        "sdgs": sdg_profile(t),
        "funders": top_funders(t, n),
        "citation_dist": citation_distribution(t),
        "most_cited": most_cited(t, n),
        "policy": policy_uptake(t, load_overton(cfg.paths.external)),
        "attention": attention(t, load_altmetric(cfg.paths.external)),
    }
    return res
