"""Flatten raw OpenAlex works into tidy relational tables (Parquet).

Tables written to data/processed/:
  works            one row per de-duplicated work
  authorships      work x author x institution
  work_countries   work x country (distinct)
  topics           work x OpenAlex topic (with subfield / field / domain)
  keywords         work x OpenAlex keyword
  sdgs             work x Sustainable Development Goal
  references       work x referenced work (for coupling networks)
  funders          work x funder
  citations_year   work x year x citations received that year
"""
from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from .config import Config
from .ingest.openalex import read_jsonl

log = logging.getLogger(__name__)

TABLES = ["works", "authorships", "work_countries", "topics", "keywords", "sdgs",
          "references", "funders", "citations_year"]


def short_id(value: str | None) -> str | None:
    """'https://openalex.org/W123' -> 'W123'."""
    if not value:
        return None
    return str(value).rstrip("/").rsplit("/", 1)[-1]


def reconstruct_abstract(inverted: dict[str, list[int]] | None) -> str:
    """OpenAlex stores abstracts as an inverted index {word: [positions]}."""
    if not inverted:
        return ""
    positions: list[tuple[int, str]] = []
    for word, idxs in inverted.items():
        positions.extend((i, word) for i in idxs)
    return " ".join(w for _, w in sorted(positions))


def _sdg_name(item: dict[str, Any]) -> str:
    return item.get("display_name") or item.get("name") or ""


def _funders(work: dict[str, Any]) -> list[tuple[str | None, str]]:
    """Funding metadata moved from `grants` to `funders`/`awards` in 2025; read all."""
    out: list[tuple[str | None, str]] = []
    for f in work.get("funders") or []:
        out.append((short_id(f.get("id")), f.get("display_name") or ""))
    for g in work.get("grants") or []:
        out.append((short_id(g.get("funder")), g.get("funder_display_name") or ""))
    for a in work.get("awards") or []:
        funder = a.get("funder") if isinstance(a.get("funder"), dict) else {}
        fid = a.get("funder_id") or funder.get("id")
        name = a.get("funder_display_name") or funder.get("display_name") or ""
        out.append((short_id(fid), name))
    seen, uniq = set(), []
    for fid, name in out:
        key = fid or name
        if key and key not in seen:
            seen.add(key)
            uniq.append((fid, name))
    return uniq


def flatten(works: Iterable[dict[str, Any]], query_ids: dict[str, set[str]]) -> dict[str, pd.DataFrame]:
    rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for w in works:
        wid = short_id(w.get("id"))
        if not wid:
            continue
        loc = w.get("primary_location") or {}
        src = loc.get("source") or {}
        oa = w.get("open_access") or {}
        pt = w.get("primary_topic") or {}
        cnp = w.get("citation_normalized_percentile") or {}

        countries: set[str] = set()
        inst_seen: set[tuple[str, str]] = set()
        auths = w.get("authorships") or []
        first_countries: set[str] = set()
        corr_countries: set[str] = set()
        for a in auths:
            author = a.get("author") or {}
            insts = a.get("institutions") or []
            a_countries = {c.upper() for c in (a.get("countries") or []) if c}
            a_countries |= {i.get("country_code", "").upper() for i in insts if i.get("country_code")}
            countries |= a_countries
            if a.get("author_position") == "first":
                first_countries |= a_countries
            if a.get("is_corresponding"):
                corr_countries |= a_countries
            base = {
                "work_id": wid,
                "author_id": short_id(author.get("id")),
                "author_name": author.get("display_name"),
                "author_position": a.get("author_position"),
                "is_corresponding": bool(a.get("is_corresponding")),
            }
            if not insts:
                rows["authorships"].append({**base, "institution_id": None, "institution_name": None,
                                            "institution_country": next(iter(a_countries), None),
                                            "institution_type": None})
            for inst in insts:
                iid = short_id(inst.get("id"))
                rows["authorships"].append({
                    **base,
                    "institution_id": iid,
                    "institution_name": inst.get("display_name"),
                    "institution_country": (inst.get("country_code") or "").upper() or None,
                    "institution_type": inst.get("type"),
                })
                if iid:
                    inst_seen.add((iid, inst.get("display_name") or ""))

        for c in sorted(countries):
            rows["work_countries"].append({"work_id": wid, "country": c})

        rows["works"].append({
            "work_id": wid,
            "doi": w.get("doi"),
            "title": w.get("display_name") or w.get("title") or "",
            "abstract": reconstruct_abstract(w.get("abstract_inverted_index")),
            "year": w.get("publication_year"),
            "publication_date": w.get("publication_date"),
            "type": w.get("type"),
            "language": w.get("language"),
            "source_id": short_id(src.get("id")),
            "source_name": src.get("display_name"),
            "source_type": src.get("type"),
            "is_oa": bool(oa.get("is_oa")),
            "oa_status": oa.get("oa_status"),
            "cited_by_count": int(w.get("cited_by_count") or 0),
            "fwci": w.get("fwci"),
            "citation_percentile": cnp.get("value"),
            "top10pct": bool(cnp.get("is_in_top_10_percent")) if cnp else None,
            "primary_topic": pt.get("display_name"),
            "primary_subfield": (pt.get("subfield") or {}).get("display_name"),
            "primary_field": (pt.get("field") or {}).get("display_name"),
            "primary_domain": (pt.get("domain") or {}).get("display_name"),
            "n_authors": len(auths),
            "n_institutions": len(inst_seen),
            "n_countries": len(countries),
            "countries": ";".join(sorted(countries)),
            "first_author_countries": ";".join(sorted(first_countries)),
            "corresponding_countries": ";".join(sorted(corr_countries)),
            "n_references": len(w.get("referenced_works") or []),
            "query_ids": ";".join(sorted(query_ids.get(wid, set()))),
        })

        for t in w.get("topics") or []:
            rows["topics"].append({
                "work_id": wid,
                "topic_id": short_id(t.get("id")),
                "topic": t.get("display_name"),
                "subfield": (t.get("subfield") or {}).get("display_name"),
                "field": (t.get("field") or {}).get("display_name"),
                "domain": (t.get("domain") or {}).get("display_name"),
                "score": t.get("score"),
            })
        for k in w.get("keywords") or []:
            name = k.get("display_name") or k.get("keyword")
            if name:
                rows["keywords"].append({"work_id": wid, "keyword": name.lower(), "score": k.get("score")})
        for s in w.get("sustainable_development_goals") or []:
            rows["sdgs"].append({"work_id": wid, "sdg_id": short_id(s.get("id")),
                                 "sdg": _sdg_name(s), "score": s.get("score")})
        for r in w.get("referenced_works") or []:
            rows["references"].append({"work_id": wid, "referenced_work": short_id(r)})
        for fid, name in _funders(w):
            rows["funders"].append({"work_id": wid, "funder_id": fid, "funder": name})
        for cy in w.get("counts_by_year") or []:
            rows["citations_year"].append({"work_id": wid, "year": cy.get("year"),
                                           "cited_by_count": cy.get("cited_by_count", 0)})

    frames = {name: pd.DataFrame(rows.get(name, [])) for name in TABLES}
    return frames


def load_raw(raw_dir: Path, query_ids_in_cfg: list[str]) -> tuple[list[dict[str, Any]], dict[str, set[str]]]:
    """Read every query cache, de-duplicate on work ID, remember provenance."""
    by_id: dict[str, dict[str, Any]] = {}
    provenance: dict[str, set[str]] = defaultdict(set)
    for qid in query_ids_in_cfg:
        path = raw_dir / f"{qid}.jsonl"
        if not path.exists():
            log.warning("No raw cache for query %s (%s) - run `fetch` first", qid, path)
            continue
        n = 0
        for w in read_jsonl(path):
            wid = short_id(w.get("id"))
            if not wid:
                continue
            by_id.setdefault(wid, w)
            provenance[wid].add(qid)
            n += 1
        log.info("%s: %d records read", qid, n)
    return list(by_id.values()), provenance


def apply_quality_rules(frames: dict[str, pd.DataFrame], min_year: int, max_year: int) -> dict[str, pd.DataFrame]:
    """Drop records outside the window, retracted-like empties, and propagate the filter."""
    works = frames["works"]
    before = len(works)
    works = works[works["year"].between(min_year, max_year)]
    works = works[works["title"].str.strip().str.len() > 0]
    keep = set(works["work_id"])
    out = {"works": works.reset_index(drop=True)}
    for name, df in frames.items():
        if name == "works":
            continue
        out[name] = df[df["work_id"].isin(keep)].reset_index(drop=True) if not df.empty else df
    log.info("Quality rules: %d -> %d works", before, len(works))
    return out


def build(cfg: Config) -> dict[str, pd.DataFrame]:
    works, prov = load_raw(cfg.paths.raw, [q["id"] for q in cfg.queries])
    if not works:
        raise RuntimeError("No raw records found. Run `python -m stilandscape fetch` (or use --demo).")
    frames = flatten(works, prov)
    frames = apply_quality_rules(frames, int(cfg.analysis.get("min_year", 2000)), cfg.last_complete_year + 1)
    for name, df in frames.items():
        df.to_parquet(cfg.paths.processed / f"{name}.parquet", index=False)
    log.info("Wrote %d tables to %s", len(frames), cfg.paths.processed)
    return frames


def load_processed(cfg: Config) -> dict[str, pd.DataFrame]:
    out = {}
    for name in TABLES:
        p = cfg.paths.processed / f"{name}.parquet"
        out[name] = pd.read_parquet(p) if p.exists() else pd.DataFrame()
    if out["works"].empty:
        raise RuntimeError("Processed tables are missing. Run `python -m stilandscape build` first.")
    return out
