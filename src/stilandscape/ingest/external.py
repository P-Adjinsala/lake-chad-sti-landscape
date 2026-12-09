"""Bridges to licensed STI platforms (Overton, Altmetric, Dimensions, Scopus/SciVal).

These platforms need an institutional licence or a personal account, so the
pipeline does not scrape them. Instead it:
  1. exports the corpus DOIs (`export-dois`) in batches that the platforms'
     DOI-list search accepts;
  2. reads back the CSV exports you download from them, matching on DOI.

Column names differ between export versions, so matching is by candidate lists.
Drop the files in data/external/:  overton*.csv  and  altmetric*.csv
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

DOI_RE = re.compile(r"10\.\d{4,9}/\S+", re.IGNORECASE)


def normalise_doi(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    m = DOI_RE.search(value.strip())
    return m.group(0).rstrip(".,;").lower() if m else None


def export_dois(works: pd.DataFrame, out_dir: Path, batch_size: int = 1000) -> list[Path]:
    dois = works["doi"].dropna().map(normalise_doi).dropna().drop_duplicates().tolist()
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(0, len(dois), batch_size):
        p = out_dir / f"dois_batch_{i // batch_size + 1:02d}.txt"
        p.write_text("\n".join(dois[i:i + batch_size]) + "\n", encoding="utf-8")
        paths.append(p)
    log.info("Exported %d DOIs in %d batch(es) to %s", len(dois), len(paths), out_dir)
    return paths


def _pick(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    for cand in candidates:  # partial match as a fallback
        for lc, orig in lower.items():
            if cand.lower() in lc:
                return orig
    return None


def load_overton(external_dir: Path) -> pd.DataFrame | None:
    """Overton export -> one row per (scholarly DOI, citing policy document)."""
    files = sorted(external_dir.glob("overton*.csv"))
    if not files:
        return None
    frames = []
    for f in files:
        df = pd.read_csv(f)
        doi_col = _pick(df, ["cited_doi", "scholarly doi", "doi", "cited work doi"])
        if not doi_col:
            log.warning("%s: no DOI column found - skipped", f.name)
            continue
        def col(cands: list[str], default=None):
            c = _pick(df, cands)
            return df[c] if c else default

        year = col(["published_on", "year", "date"])
        out = pd.DataFrame({
            "doi": df[doi_col].map(normalise_doi),
            "policy_doc_id": col(["policy_document_id", "overton_id", "id", "url"], pd.Series(range(len(df)))),
            "policy_title": col(["title", "policy title"]),
            "policy_source": col(["source", "publisher", "source_title"]),
            "policy_country": col(["country", "source_country"]),
            "policy_source_type": col(["source_type", "type"]),
            "policy_year": pd.to_numeric(year.astype(str).str[:4], errors="coerce") if year is not None else None,
        })
        frames.append(out.dropna(subset=["doi"]))
    return pd.concat(frames, ignore_index=True) if frames else None


def load_altmetric(external_dir: Path) -> pd.DataFrame | None:
    """Altmetric Explorer export -> one row per DOI with attention counts."""
    files = sorted(external_dir.glob("altmetric*.csv"))
    if not files:
        return None
    frames = []
    for f in files:
        df = pd.read_csv(f)
        doi_col = _pick(df, ["doi", "DOI"])
        if not doi_col:
            log.warning("%s: no DOI column found - skipped", f.name)
            continue
        cols = {
            "altmetric_score": ["altmetric attention score", "score"],
            "news_mentions": ["news mentions"],
            "policy_mentions": ["policy mentions"],
            "x_mentions": ["x mentions", "twitter mentions"],
            "facebook_mentions": ["facebook mentions"],
            "blog_mentions": ["blog mentions"],
            "mendeley_readers": ["mendeley readers", "number of mendeley readers"],
        }
        out = pd.DataFrame({"doi": df[doi_col].map(normalise_doi)})
        for target, cands in cols.items():
            c = _pick(df, cands)
            out[target] = pd.to_numeric(df[c], errors="coerce") if c else pd.NA
        frames.append(out.dropna(subset=["doi"]))
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True).drop_duplicates("doi")
