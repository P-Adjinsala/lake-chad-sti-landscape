"""End-to-end and unit tests on the synthetic corpus (no network access needed)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from stilandscape import clean, indicators, networks, topics
from stilandscape.__main__ import main
from stilandscape.config import load_config
from stilandscape.ingest.external import load_overton, normalise_doi
from stilandscape.ingest.openalex import build_filter

CONFIG = Path(__file__).resolve().parents[1] / "config" / "lake_chad_food_systems.yaml"


@pytest.fixture(scope="session")
def demo_cfg(tmp_path_factory):
    root = tmp_path_factory.mktemp("proj")
    cfg = load_config(CONFIG, root=root, demo=True)
    from stilandscape.demo import write_demo

    write_demo(cfg.paths.raw, [q["id"] for q in cfg.queries], n=400)
    clean.build(cfg)
    return cfg


@pytest.fixture(scope="session")
def tables(demo_cfg):
    return clean.load_processed(demo_cfg)


# -- unit ------------------------------------------------------------------
def test_reconstruct_abstract():
    assert clean.reconstruct_abstract({"food": [0, 2], "security": [1]}) == "food security food"
    assert clean.reconstruct_abstract(None) == ""


def test_build_filter_and_comma_guard():
    f = build_filter({"id": "q", "search": '"Lake Chad"', "filters": {"publication_year": "2000-2026"}})
    assert f == 'title_and_abstract.search:"Lake Chad",publication_year:2000-2026'
    with pytest.raises(ValueError):
        build_filter({"id": "q", "search": "a, b"})


def test_h_index_and_cagr():
    assert indicators.h_index(pd.Series([10, 8, 5, 4, 3])) == 4
    s = pd.Series({2015: 100, 2025: 200})
    assert indicators.cagr(s, 2015, 2025) == pytest.approx(2 ** 0.1 - 1)


def test_normalise_doi():
    assert normalise_doi("https://doi.org/10.1016/J.GFS.2020.1") == "10.1016/j.gfs.2020.1"
    assert normalise_doi("no doi") is None


def test_dedupe_terms():
    assert topics.dedupe_terms(["food", "food insecurity", "insecurity", "conflict"], 3) == \
        ["food insecurity", "conflict"]


# -- pipeline ----------------------------------------------------------------
def test_deduplication(tables):
    w = tables["works"]
    assert w["work_id"].is_unique
    assert (w["query_ids"].str.contains(";")).any(), "some works should come from both queries"


def test_fractional_counts_sum_to_works(tables, demo_cfg):
    c = indicators.country_contribution(tables, demo_cfg.focal_countries)
    with_country = tables["works"]["n_countries"].gt(0).sum()
    assert c["works_full"].sum() >= with_country
    assert c["works_fractional"].sum() == pytest.approx(with_country)


def test_partial_year_excluded_from_growth(tables, demo_cfg):
    s = indicators.summary(tables, demo_cfg.focal_countries, demo_cfg.last_complete_year)
    assert s["cagr_window"].endswith(str(demo_cfg.last_complete_year))


def test_networks_have_communities(tables, demo_cfg):
    net = networks.build_all(tables, demo_cfg)
    assert net["countries"]["stats"]["nodes"] > 3
    assert net["coupling"]["stats"]["communities"] >= 2
    assert (demo_cfg.paths.networks / "countries.gexf").exists()


def test_topics_recover_structure(tables, demo_cfg):
    res = topics.run(tables, demo_cfg)
    assert res["k"] in demo_cfg.analysis["topics"]["k_range"]
    assert set(res["trends"]["trend"]) <= {"emerging", "stable", "declining"}
    assert res["doc_topics"]["work_id"].is_unique


def test_overton_import(tables, demo_cfg, tmp_path):
    w = tables["works"].head(5)
    pd.DataFrame({"cited_doi": w["doi"], "title": "Policy brief", "source": "FAO",
                  "country": "IGO", "published_on": "2024-01-01"}).to_csv(tmp_path / "overton_export.csv", index=False)
    ov = load_overton(tmp_path)
    p = indicators.policy_uptake(tables, ov)
    assert p["works_cited_in_policy"] == 5


def test_cli_demo_end_to_end(tmp_path, monkeypatch):
    # copy config into an isolated project root
    (tmp_path / "config").mkdir()
    cfg_path = tmp_path / "config" / CONFIG.name
    cfg_path.write_text(CONFIG.read_text(encoding="utf-8"), encoding="utf-8")
    assert main(["all", "--demo", "--config", str(cfg_path)]) == 0
    out = tmp_path / "demo_run" / "outputs"
    assert (out / "dashboard.html").stat().st_size > 10_000
    assert "SYNTHETIC DEMO DATA" in (out / "dashboard.html").read_text(encoding="utf-8")
    assert "SYNTHETIC DEMO DATA" in (out / "technical_report.md").read_text(encoding="utf-8")
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["synthetic_demo"] is True and summary["n_works"] > 100
