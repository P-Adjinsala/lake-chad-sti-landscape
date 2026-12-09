"""Plotly figures. One visual system for every chart:
fixed categorical order (never cycled), one-hue sequential scale, blue<->red
diverging scale with a gray midpoint, recessive grid, hover on every mark.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER = "#b3b3b3"
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#ececec", "#ffffff"
SEQ = [[0, "#f4f8fe"], [0.15, "#cce3fd"], [0.35, "#84b9f3"], [0.55, "#338ced"], [0.75, "#1b64be"], [1, "#0e3d7e"]]
POS, NEG = "#257de0", "#ec4647"
FONT = "Inter, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif"


def _layout(fig: go.Figure, title: str, height: int = 380, legend: bool = True, **kw) -> go.Figure:
    fig.update_layout(
        title={"text": title, "x": 0, "xanchor": "left", "font": {"size": 15, "color": TEXT}},
        font={"family": FONT, "size": 12, "color": TEXT2},
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, height=height,
        margin={"l": 10, "r": 20, "t": 50, "b": 40}, autosize=True,
        showlegend=legend,
        # Legend under the plot so it never collides with the title.
        legend={"orientation": "h", "y": -0.12, "yanchor": "top", "x": 0, "font": {"color": TEXT}},
        hoverlabel={"bgcolor": "#ffffff", "font": {"family": FONT, "color": TEXT}, "bordercolor": "#dddddd"},
        bargap=0.25, **kw,
    )
    fig.update_xaxes(showgrid=False, linecolor="#cccccc", ticks="", automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="#cccccc", automargin=True)
    return fig


def _bar_style(fig: go.Figure) -> go.Figure:
    fig.update_traces(marker_line_color=SURFACE, marker_line_width=2, selector={"type": "bar"})
    return fig


# ---------------------------------------------------------------------------
def annual_output(annual: pd.DataFrame, last_year: int) -> go.Figure:
    a = annual.copy()
    partial = a["year"] > last_year
    fig = go.Figure(go.Bar(
        x=a["year"], y=a["works"], marker_color=[OTHER if p else SERIES[0] for p in partial],
        hovertemplate="%{x}: <b>%{y}</b> works<extra></extra>", name="Works"))
    if partial.any():
        fig.add_annotation(x=a.loc[partial, "year"].iloc[-1], y=a.loc[partial, "works"].iloc[-1],
                           text="partial year", showarrow=False, yshift=12, font={"size": 11, "color": TEXT2})
    return _bar_style(_layout(fig, "Publications per year", legend=False, yaxis_title="Works"))


def shares_over_time(annual: pd.DataFrame, last_year: int) -> go.Figure:
    a = annual[annual["year"] <= last_year]
    fig = go.Figure()
    series = [("share_intl_collab", "International collaboration"),
              ("share_focal_first_author", "Basin-country first author"),
              ("share_oa", "Open access")]
    for i, (col, name) in enumerate(series):
        fig.add_trace(go.Scatter(x=a["year"], y=a[col] * 100, name=name, mode="lines",
                                 line={"width": 2, "color": SERIES[i]},
                                 hovertemplate=f"{name}: %{{y:.0f}}%<extra></extra>"))
    fig = _layout(fig, "Collaboration, leadership and openness (% of works)", yaxis_title="%",
                  hovermode="x unified")
    fig.update_yaxes(range=[0, 100])
    return fig


def countries_bar(countries: pd.DataFrame, n: int = 20) -> go.Figure:
    c = countries.head(n).iloc[::-1]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=c["country_name"], x=c["works_full"], orientation="h", name="Full count",
                         marker_color=SERIES[0], hovertemplate="%{y}: %{x} works (full)<extra></extra>"))
    fig.add_trace(go.Bar(y=c["country_name"], x=c["works_fractional"], orientation="h", name="Fractional count",
                         marker_color=SERIES[1], hovertemplate="%{y}: %{x:.1f} works (fractional)<extra></extra>"))
    return _bar_style(_layout(fig, f"Top {n} contributing countries", height=max(380, 24 * len(c) + 80),
                              barmode="group", xaxis_title="Works"))


def leadership(countries: pd.DataFrame, focal: list[str], n: int = 15) -> go.Figure:
    c = countries.head(n).sort_values("leadership_ratio")
    fig = go.Figure()
    for is_focal, name, color in [(True, "Basin country", SERIES[0]), (False, "Partner country", OTHER)]:
        d = c[c["country"].isin(focal) == is_focal]
        fig.add_trace(go.Bar(y=d["country_name"], x=d["leadership_ratio"] * 100, orientation="h", name=name,
                             marker_color=color, customdata=d[["first_author_works", "works_full"]],
                             hovertemplate="%{y}: leads %{x:.0f}% of its works (%{customdata[0]} of %{customdata[1]})<extra></extra>"))
    fig = _layout(fig, "Leadership ratio: share of a country's works where it holds first authorship",
                  height=max(380, 24 * len(c) + 80), xaxis_title="% of the country's works")
    fig.update_yaxes(categoryorder="array", categoryarray=c["country_name"].tolist())
    return _bar_style(fig)


def focal_trends(ft: pd.DataFrame, last_year: int) -> go.Figure:
    ft = ft[ft["year"] <= last_year]
    fig = go.Figure()
    order = ft.groupby("country_name")["works"].sum().sort_values(ascending=False).index
    for i, name in enumerate(order[:8]):
        d = ft[ft["country_name"] == name]
        fig.add_trace(go.Scatter(x=d["year"], y=d["works"], name=name, mode="lines",
                                 line={"width": 2, "color": SERIES[i]},
                                 hovertemplate=f"{name}: %{{y}} works<extra></extra>"))
    return _layout(fig, "Output by basin country (full count)", yaxis_title="Works", hovermode="x unified")


def hbar(df: pd.DataFrame, label: str, value: str, title: str, fmt: str = "%{x}", color: str = SERIES[0],
         xaxis_title: str = "Works") -> go.Figure:
    d = df.iloc[::-1]
    fig = go.Figure(go.Bar(y=d[label].astype(str).str.slice(0, 60), x=d[value], orientation="h", marker_color=color,
                           hovertemplate="%{y}: <b>" + fmt + "</b><extra></extra>"))
    return _bar_style(_layout(fig, title, height=max(320, 24 * len(d) + 80), legend=False, xaxis_title=xaxis_title))


def citation_hist(cd: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Bar(x=cd["citations"].astype(str), y=cd["works"], marker_color=SERIES[0],
                           hovertemplate="%{x} citations: <b>%{y}</b> works<extra></extra>"))
    return _bar_style(_layout(fig, "Citation distribution", legend=False, xaxis_title="Citations received",
                              yaxis_title="Works"))


def topic_heatmap(share: pd.DataFrame, topics: pd.DataFrame, last_year: int) -> go.Figure:
    s = share[share["year"] <= last_year].merge(topics[["topic", "label"]], on="topic")
    piv = s.pivot_table(index="label", columns="year", values="share", fill_value=0)
    piv = piv.loc[piv.mean(axis=1).sort_values().index]
    fig = go.Figure(go.Heatmap(z=piv.values * 100, x=piv.columns, y=piv.index, colorscale=SEQ, xgap=2, ygap=2,
                               colorbar={"title": "% of works", "thickness": 10},
                               hovertemplate="%{y}<br>%{x}: <b>%{z:.1f}%</b> of works<extra></extra>"))
    return _layout(fig, "Topic share by year (NMF topics from titles and abstracts)",
                   height=max(380, 34 * len(piv) + 100), legend=False)


def topic_slopes(tr: pd.DataFrame) -> go.Figure:
    d = tr.sort_values("slope_pp_per_year")
    colors = [POS if s > 0 else NEG for s in d["slope_pp_per_year"]]
    fig = go.Figure(go.Bar(y=d["label"], x=d["slope_pp_per_year"], orientation="h", marker_color=colors,
                           customdata=d[["trend", "documents"]],
                           hovertemplate="%{y}<br>%{x:+.2f} pp/year · %{customdata[0]} · %{customdata[1]} works<extra></extra>"))
    fig = _layout(fig, "Emerging (blue) and declining (red) topics: change in share, percentage points per year",
                  height=max(360, 34 * len(d) + 90), legend=False, xaxis_title="pp / year")
    fig.add_vline(x=0, line_color="#999999", line_width=1)
    return _bar_style(fig)


def network(g: nx.Graph, title: str, max_nodes: int = 80, seed: int = 42, label_top: int = 10) -> go.Figure:
    if g.number_of_nodes() == 0:
        return _layout(go.Figure(), title + " (no edges above threshold)", legend=False)
    nodes = sorted(g.nodes, key=lambda n: g.nodes[n].get("strength", 0), reverse=True)[:max_nodes]
    h = g.subgraph(nodes).copy()
    pos = nx.spring_layout(h, weight="weight", seed=seed, k=1.2 / np.sqrt(max(h.number_of_nodes(), 1)))
    fig = go.Figure()
    wmax = max((d["weight"] for _, _, d in h.edges(data=True)), default=1)
    for a, b, d in h.edges(data=True):
        fig.add_trace(go.Scatter(x=[pos[a][0], pos[b][0]], y=[pos[a][1], pos[b][1]], mode="lines",
                                 line={"width": 0.5 + 3 * d["weight"] / wmax, "color": "rgba(120,120,120,0.25)"},
                                 hoverinfo="skip", showlegend=False))
    comm = [h.nodes[n].get("community", 0) for n in h.nodes]
    sizes = np.array([h.nodes[n].get("works", 1) for n in h.nodes], dtype=float)
    sizes = 8 + 30 * np.sqrt(sizes / sizes.max())
    ranked = set(sorted(h.nodes, key=lambda n: h.nodes[n].get("strength", 0), reverse=True)[:label_top])
    labels = [str(h.nodes[n].get("label", n))[:28] if n in ranked else "" for n in h.nodes]
    hover = [f"<b>{h.nodes[n].get('label', n)}</b><br>works: {h.nodes[n].get('works')}"
             f"<br>links: {h.nodes[n].get('degree')} · strength: {h.nodes[n].get('strength')}"
             f"<br>cluster: {h.nodes[n].get('community')}" for n in h.nodes]
    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in h.nodes], y=[pos[n][1] for n in h.nodes], mode="markers+text",
        text=labels, textposition="top center", textfont={"size": 10, "color": TEXT},
        marker={"size": sizes, "color": [SERIES[c] if c < len(SERIES) else OTHER for c in comm],
                "line": {"color": SURFACE, "width": 2}},
        hovertext=hover, hoverinfo="text", showlegend=False))
    fig = _layout(fig, title, height=560, legend=False)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig
