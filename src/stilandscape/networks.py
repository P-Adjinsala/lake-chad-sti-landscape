"""Collaboration, keyword and bibliographic-coupling networks.

All graphs are undirected and weighted. Communities use Louvain modularity
(networkx). Every graph is exported as GEXF so it opens directly in Gephi or
VOSviewer-style tools for publication-quality layouts.
"""
from __future__ import annotations

import itertools
import logging
from collections import Counter
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse

from .indicators import country_name

log = logging.getLogger(__name__)


def _cooccurrence_graph(groups: pd.Series, min_weight: int, node_counts: Counter) -> nx.Graph:
    edges: Counter = Counter()
    for items in groups:
        items = sorted(set(items))
        for a, b in itertools.combinations(items, 2):
            edges[(a, b)] += 1
    g = nx.Graph()
    for node, cnt in node_counts.items():
        g.add_node(node, works=int(cnt))
    for (a, b), wgt in edges.items():
        if wgt >= min_weight:
            g.add_edge(a, b, weight=int(wgt))
    g.remove_nodes_from([n for n in list(g.nodes) if g.degree(n) == 0])
    return g


def annotate(g: nx.Graph, resolution: float = 1.0, seed: int = 42) -> pd.DataFrame:
    """Add centrality + Louvain community to nodes; return a node table."""
    if g.number_of_nodes() == 0:
        return pd.DataFrame()
    strength = dict(g.degree(weight="weight"))
    degree = dict(g.degree())
    # Betweenness on distance = 1/weight (strong ties are short).
    for _, _, d in g.edges(data=True):
        d["distance"] = 1.0 / d["weight"]
    k = min(200, g.number_of_nodes()) if g.number_of_nodes() > 500 else None
    betw = nx.betweenness_centrality(g, weight="distance", k=k, seed=seed)
    comms = nx.community.louvain_communities(g, weight="weight", resolution=resolution, seed=seed)
    comm_of = {n: i for i, c in enumerate(sorted(comms, key=len, reverse=True)) for n in c}
    for n in g.nodes:
        g.nodes[n].update(degree=degree[n], strength=strength[n], betweenness=betw[n], community=comm_of[n])
    df = pd.DataFrame([{"node": n, **d} for n, d in g.nodes(data=True)])
    return df.sort_values("strength", ascending=False).reset_index(drop=True)


def country_network(t: dict[str, pd.DataFrame], min_weight: int) -> nx.Graph:
    wc = t["work_countries"]
    groups = wc.groupby("work_id")["country"].apply(list)
    groups = groups[groups.map(len) > 1]
    counts = Counter(wc["country"])
    g = _cooccurrence_graph(groups, min_weight, counts)
    for n in g.nodes:
        g.nodes[n]["label"] = country_name(n)
    return g


def institution_network(t: dict[str, pd.DataFrame], top_n: int, min_weight: int) -> nx.Graph:
    a = t["authorships"].dropna(subset=["institution_id"]).drop_duplicates(["work_id", "institution_id"])
    top = a["institution_id"].value_counts().head(top_n).index
    a = a[a["institution_id"].isin(top)]
    names = a.drop_duplicates("institution_id").set_index("institution_id")
    groups = a.groupby("work_id")["institution_id"].apply(list)
    groups = groups[groups.map(len) > 1]
    g = _cooccurrence_graph(groups, min_weight, Counter(a["institution_id"]))
    for n in g.nodes:
        g.nodes[n]["label"] = names.at[n, "institution_name"]
        g.nodes[n]["country"] = names.at[n, "institution_country"] or ""
    return g


def keyword_network(t: dict[str, pd.DataFrame], top_n: int, min_weight: int) -> nx.Graph:
    k = t["keywords"]
    if k.empty:
        return nx.Graph()
    k = k.drop_duplicates(["work_id", "keyword"])
    top = k["keyword"].value_counts().head(top_n).index
    k = k[k["keyword"].isin(top)]
    groups = k.groupby("work_id")["keyword"].apply(list)
    g = _cooccurrence_graph(groups[groups.map(len) > 1], min_weight, Counter(k["keyword"]))
    for n in g.nodes:
        g.nodes[n]["label"] = n
    return g


def coupling_network(t: dict[str, pd.DataFrame], min_shared: int, max_edges: int = 150_000) -> nx.Graph:
    """Bibliographic coupling: two works are linked by the references they share.
    Coupled clusters approximate research fronts. Computed as R @ R.T (sparse)."""
    r = t["references"].dropna()
    if r.empty:
        return nx.Graph()
    works = pd.Index(r["work_id"].unique())
    refs = pd.Index(r["referenced_work"].unique())
    m = sparse.csr_matrix((np.ones(len(r)), (works.get_indexer(r["work_id"]), refs.get_indexer(r["referenced_work"]))),
                          shape=(len(works), len(refs)))
    m.data[:] = 1
    c = (m @ m.T).tocoo()
    upper = c.row < c.col
    mask = upper & (c.data >= min_shared)
    # Large corpora: raise the threshold until the graph stays tractable.
    while mask.sum() > max_edges:
        min_shared += 1
        mask = upper & (c.data >= min_shared)
    if min_shared > 1:
        log.info("Coupling threshold: %d shared references", min_shared)
    g = nx.Graph()
    info = t["works"].set_index("work_id")
    for i, j, wgt in zip(c.row[mask], c.col[mask], c.data[mask]):
        g.add_edge(works[i], works[j], weight=int(wgt))
    for n in g.nodes:
        if n in info.index:
            g.nodes[n].update(label=str(info.at[n, "title"])[:90], year=int(info.at[n, "year"]),
                              works=int(info.at[n, "cited_by_count"]))
    return g


def describe_fronts(g: nx.Graph, t: dict[str, pd.DataFrame], n_fronts: int = 8) -> pd.DataFrame:
    """Characterise each coupling community by size, years and dominant topics."""
    if g.number_of_nodes() == 0:
        return pd.DataFrame()
    nodes = pd.DataFrame([{"work_id": n, "community": d.get("community")} for n, d in g.nodes(data=True)])
    tp = t["topics"].sort_values("score", ascending=False).drop_duplicates("work_id")[["work_id", "topic"]]
    df = nodes.merge(t["works"][["work_id", "year", "cited_by_count"]], on="work_id").merge(tp, on="work_id", how="left")
    rows = []
    for cid, grp in df.groupby("community"):
        rows.append({
            "front": int(cid),
            "works": len(grp),
            "median_year": float(grp["year"].median()),
            "citations": int(grp["cited_by_count"].sum()),
            "top_topics": "; ".join(grp["topic"].dropna().value_counts().head(3).index),
        })
    return pd.DataFrame(rows).sort_values("works", ascending=False).head(n_fronts).reset_index(drop=True)


def build_all(t: dict[str, pd.DataFrame], cfg) -> dict[str, Any]:
    nc = cfg.analysis.get("networks", {})
    mw = int(nc.get("min_edge_weight", 2))
    res, seed, resol = {}, int(nc.get("random_state", 42)), float(nc.get("louvain_resolution", 1.0))
    graphs = {
        "countries": country_network(t, mw),
        "institutions": institution_network(t, int(nc.get("top_institutions", 60)), mw),
        "keywords": keyword_network(t, int(nc.get("top_keywords", 80)), mw),
        "coupling": coupling_network(t, int(nc.get("coupling_min_shared_refs", 2)),
                                     int(nc.get("coupling_max_edges", 150_000))),
    }
    out_dir: Path = cfg.paths.networks
    for name, g in graphs.items():
        nodes = annotate(g, resolution=resol, seed=seed)
        res[name] = {"graph": g, "nodes": nodes,
                     "stats": {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(),
                               "density": nx.density(g) if g.number_of_nodes() > 1 else 0.0,
                               "communities": int(nodes["community"].nunique()) if not nodes.empty else 0}}
        h = g.copy()
        for _, _, d in h.edges(data=True):
            d.pop("distance", None)
        nx.write_gexf(h, out_dir / f"{name}.gexf")
        log.info("Network %s: %s", name, res[name]["stats"])
    res["fronts"] = describe_fronts(graphs["coupling"], t)
    return res
