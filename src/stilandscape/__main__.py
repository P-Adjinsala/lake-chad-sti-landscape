"""Command-line interface.

    python -m stilandscape count      --config config/lake_chad_food_systems.yaml
    python -m stilandscape fetch      --config ...   [--max-records 500] [--no-resume]
    python -m stilandscape build      --config ...
    python -m stilandscape analyze    --config ...
    python -m stilandscape export-dois --config ...
    python -m stilandscape publish-docs --config ...   (dashboard -> docs/ for GitHub Pages)
    python -m stilandscape all        --config ...   [--demo]

--demo generates synthetic OpenAlex-shaped records in ./demo_run and runs the
whole pipeline offline (no API key needed). Outputs are stamped as synthetic.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time

import pandas as pd

from . import clean, dashboard, indicators, networks, report, topics
from .config import Config, load_config

log = logging.getLogger("stilandscape")


def cmd_count(cfg: Config) -> None:
    from .ingest.openalex import OpenAlexClient

    client = OpenAlexClient(cfg)
    counts = {q["id"]: client.count(q) for q in cfg.queries}
    for qid, n in counts.items():
        print(f"{qid:<35} {n:>8,} works")
    print(f"{'TOTAL (before de-duplication)':<35} {sum(counts.values()):>8,}")
    pages = sum(-(-n // client.per_page) for n in counts.values())
    print(f"~{pages} list requests needed at per_page={client.per_page}")
    rl = client.rate_limit()
    if rl:
        print("Rate limit:", json.dumps(rl.get("rate_limit", rl), indent=2))


def cmd_fetch(cfg: Config, max_records: int | None, resume: bool) -> None:
    if cfg.demo:
        from .demo import write_demo

        write_demo(cfg.paths.raw, [q["id"] for q in cfg.queries])
        log.info("Synthetic raw records written to %s", cfg.paths.raw)
        return
    from .ingest.openalex import fetch_all

    fetch_all(cfg, max_records=max_records, resume=resume)


def cmd_analyze(cfg: Config) -> dict:
    t = clean.load_processed(cfg)
    t0 = time.time()
    ind = indicators.compute_all(t, cfg)
    log.info("Indicators computed (%.1fs)", time.time() - t0)
    net = networks.build_all(t, cfg)
    log.info("Networks built (%.1fs)", time.time() - t0)
    top = topics.run(t, cfg)
    log.info("Topics: k=%d (%.1fs)", top["k"], time.time() - t0)

    tables = cfg.paths.tables
    for name in ["annual", "by_query", "countries", "focal_trends", "institutions", "institution_types", "sources",
                 "bradford", "fields", "subfields", "sdgs", "funders", "citation_dist", "most_cited"]:
        ind[name].to_csv(tables / f"{name}.csv", index=False)
    ind["lotka"]["distribution"].to_csv(tables / "lotka_distribution.csv", index=False)
    top["topics"].to_csv(tables / "topics.csv", index=False)
    top["trends"].to_csv(tables / "topic_trends.csv", index=False)
    top["share"].to_csv(tables / "topic_share_by_year.csv", index=False)
    top["doc_topics"].to_csv(tables / "work_topics.csv", index=False)
    net["fronts"].to_csv(tables / "research_fronts.csv", index=False)
    for k in ["countries", "institutions", "keywords", "coupling"]:
        net[k]["nodes"].to_csv(tables / f"network_{k}_nodes.csv", index=False)
    summary = {**ind["summary"], "lotka_exponent": ind["lotka"].get("exponent"), "topics_k": top["k"],
               "topics_k_scores": top["k_scores"], "synthetic_demo": cfg.demo}
    (cfg.paths.outputs / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    dash = dashboard.build(cfg, ind, net, top, cfg.paths.outputs / "dashboard.html")
    rep = report.build(cfg, ind, net, top, cfg.paths.outputs / "technical_report.md")
    log.info("Dashboard: %s", dash)
    log.info("Report:    %s", rep)
    return {"indicators": ind, "networks": net, "topics": top}


def cmd_export_dois(cfg: Config) -> None:
    from .ingest.external import export_dois

    works = pd.read_parquet(cfg.paths.processed / "works.parquet")
    paths = export_dois(works, cfg.paths.outputs / "doi_lists")
    print("\n".join(str(p) for p in paths))


def cmd_publish_docs(cfg: Config) -> None:
    """Copy the dashboard and report into docs/ so GitHub Pages can serve them."""
    import shutil

    docs = cfg.paths.root / "docs"
    docs.mkdir(exist_ok=True)
    src = cfg.paths.outputs
    for name, target in [("dashboard.html", "index.html"), ("technical_report.md", "technical_report.md"),
                         ("summary.json", "summary.json")]:
        if not (src / name).exists():
            raise SystemExit(f"{src / name} not found - run `analyze` first")
        shutil.copy2(src / name, docs / target)
    shutil.copytree(src / "tables", docs / "tables", dirs_exist_ok=True)
    print(f"Published to {docs} - commit it, then enable GitHub Pages on the docs/ folder.")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="stilandscape", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["count", "fetch", "build", "analyze", "export-dois", "publish-docs", "all"])
    p.add_argument("--config", default="config/lake_chad_food_systems.yaml")
    p.add_argument("--demo", action="store_true", help="offline run on synthetic records")
    p.add_argument("--max-records", type=int, default=None, help="cap per query (useful for a first test)")
    p.add_argument("--no-resume", action="store_true", help="restart fetching from scratch")
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(a.config, demo=a.demo)

    if a.command == "count":
        cmd_count(cfg)
    elif a.command == "fetch":
        cmd_fetch(cfg, a.max_records, not a.no_resume)
    elif a.command == "build":
        clean.build(cfg)
    elif a.command == "analyze":
        cmd_analyze(cfg)
    elif a.command == "export-dois":
        cmd_export_dois(cfg)
    elif a.command == "publish-docs":
        if cfg.demo:
            raise SystemExit("publish-docs refuses demo outputs: synthetic data must not be published.")
        cmd_publish_docs(cfg)
    elif a.command == "all":
        cmd_fetch(cfg, a.max_records, not a.no_resume)
        clean.build(cfg)
        cmd_analyze(cfg)
        cmd_export_dois(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
