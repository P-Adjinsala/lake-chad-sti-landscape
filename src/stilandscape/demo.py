"""Synthetic, OpenAlex-shaped records for offline demos and tests.

!!! These records are SYNTHETIC. They mimic the structure of OpenAlex work
objects so the full pipeline can run without an API key, but every title,
author, institution affiliation, citation count and trend is simulated. Any
output produced from them is stamped "SYNTHETIC DEMO DATA". Never cite
these numbers.
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np

THEMES = {
    "fisheries": {
        "terms": ["fish catch", "fisheries", "lake level", "open water", "fishing communities", "floodplain",
                  "fish trade", "aquatic resources", "water surface", "seasonal flooding"],
        "keywords": ["fisheries", "lake level", "floodplain", "fish trade"],
        "topic": ("Fish Biology and Ecology Studies", "Aquatic Science", "Agricultural and Biological Sciences", "Life Sciences"),
        "sdgs": [("14", "Life below water"), ("2", "Zero hunger")], "trend": -0.04,
    },
    "pastoralism": {
        "terms": ["pastoralism", "transhumance", "livestock mobility", "herders", "grazing corridors",
                  "farmer herder conflict", "cattle markets", "rangeland", "pastoral livelihoods", "water points"],
        "keywords": ["pastoralism", "transhumance", "livestock", "rangeland"],
        "topic": ("Livestock Farming and Pastoral Systems", "Animal Science and Zoology", "Agricultural and Biological Sciences", "Life Sciences"),
        "sdgs": [("2", "Zero hunger"), ("16", "Peace, justice and strong institutions")], "trend": 0.0,
    },
    "crops_climate": {
        "terms": ["sorghum", "pearl millet", "crop yield", "rainfall variability", "drought", "growing season",
                  "climate change", "yield gap", "smallholder farmers", "adaptation strategies"],
        "keywords": ["crop yield", "rainfall variability", "drought", "millet"],
        "topic": ("Climate Change Impacts on Agriculture", "Agronomy and Crop Science", "Agricultural and Biological Sciences", "Life Sciences"),
        "sdgs": [("2", "Zero hunger"), ("13", "Climate action")], "trend": 0.01,
    },
    "conflict_food": {
        "terms": ["food insecurity", "armed conflict", "displacement", "internally displaced", "humanitarian assistance",
                  "household food access", "market disruption", "insurgency", "resilience", "livelihood recovery"],
        "keywords": ["food insecurity", "armed conflict", "displacement", "humanitarian assistance"],
        "topic": ("Food Security and Conflict", "Development", "Social Sciences", "Social Sciences"),
        "sdgs": [("2", "Zero hunger"), ("16", "Peace, justice and strong institutions")], "trend": 0.09,
    },
    "nutrition": {
        "terms": ["child malnutrition", "stunting", "wasting", "dietary diversity", "micronutrient", "anthropometric",
                  "infant feeding", "maternal nutrition", "household survey", "under five"],
        "keywords": ["malnutrition", "stunting", "dietary diversity", "child health"],
        "topic": ("Child Nutrition and Water Access", "Public Health, Environmental and Occupational Health", "Medicine", "Health Sciences"),
        "sdgs": [("2", "Zero hunger"), ("3", "Good health and well-being")], "trend": 0.03,
    },
    "hydrology": {
        "terms": ["hydrological model", "river discharge", "groundwater recharge", "chari logone", "water balance",
                  "evaporation", "lake shrinkage", "inter basin transfer", "aquifer", "streamflow"],
        "keywords": ["hydrology", "groundwater", "water balance", "lake shrinkage"],
        "topic": ("Hydrology and Watershed Management Studies", "Water Science and Technology", "Environmental Science", "Physical Sciences"),
        "sdgs": [("6", "Clean water and sanitation"), ("13", "Climate action")], "trend": -0.06,
    },
    "remote_sensing_ai": {
        "terms": ["remote sensing", "sentinel imagery", "machine learning", "land cover", "random forest", "ndvi",
                  "deep learning", "crop mapping", "google earth engine", "early warning"],
        "keywords": ["remote sensing", "machine learning", "land cover", "early warning"],
        "topic": ("Remote Sensing in Agriculture", "Computers in Earth Sciences", "Earth and Planetary Sciences", "Physical Sciences"),
        "sdgs": [("2", "Zero hunger"), ("15", "Life on land")], "trend": 0.14,
    },
    "irrigation": {
        "terms": ["irrigation schemes", "polder agriculture", "water management", "rice production", "recession agriculture",
                  "small scale irrigation", "water user associations", "flood recession", "canal", "wheat"],
        "keywords": ["irrigation", "polders", "rice", "water management"],
        "topic": ("Irrigation Practices and Water Management", "Agronomy and Crop Science", "Agricultural and Biological Sciences", "Life Sciences"),
        "sdgs": [("2", "Zero hunger"), ("6", "Clean water and sanitation")], "trend": -0.01,
    },
}

def _h(text: str) -> int:
    """Stable across runs (built-in hash() is salted per process)."""
    return zlib.crc32(text.encode("utf-8"))


FILLER = ["this", "study", "examines", "the", "role", "of", "in", "and", "across", "the", "basin", "we", "find",
          "that", "results", "show", "significant", "effects", "on", "using", "data", "from", "with",
          "implications", "for", "policy", "local", "households", "during", "period"]

INSTITUTIONS = {
    "TD": ["Université de N'Djamena", "Institut Tchadien de Recherche Agronomique pour le Développement", "Université de Pala", "Université Adam Barka d'Abéché"],
    "CM": ["University of Yaoundé I", "University of Maroua", "Institute of Agricultural Research for Development", "University of Dschang"],
    "NE": ["Université Abdou Moumouni", "Institut National de la Recherche Agronomique du Niger", "Université de Diffa"],
    "NG": ["University of Maiduguri", "Ahmadu Bello University", "Bayero University Kano", "University of Ibadan"],
    "CF": ["Université de Bangui"],
    "FR": ["Institut de Recherche pour le Développement", "CIRAD", "Université Paris Cité"],
    "US": ["Cornell University", "International Food Policy Research Institute", "University of Florida"],
    "GB": ["University of Reading", "Overseas Development Institute"],
    "DE": ["University of Bonn"], "NL": ["Wageningen University & Research"],
    "BE": ["Université Catholique de Louvain"], "CH": ["University of Bern"],
    "KE": ["International Livestock Research Institute"], "SN": ["Université Cheikh Anta Diop"],
    "BF": ["Université Joseph Ki-Zerbo"], "IT": ["Food and Agriculture Organization of the United Nations"],
}
INST_TYPE = {"Food and Agriculture Organization of the United Nations": "nonprofit",
             "International Food Policy Research Institute": "nonprofit", "Overseas Development Institute": "nonprofit",
             "International Livestock Research Institute": "nonprofit", "CIRAD": "government",
             "Institut de Recherche pour le Développement": "government",
             "Institut Tchadien de Recherche Agronomique pour le Développement": "government",
             "Institute of Agricultural Research for Development": "government",
             "Institut National de la Recherche Agronomique du Niger": "government"}
SOURCES = ["Food Security", "Global Food Security", "Journal of Arid Environments", "Pastoralism",
           "Agricultural Systems", "Water", "Remote Sensing", "Journal of Hydrology", "Food Policy",
           "Maternal and Child Nutrition", "World Development", "African Journal of Agricultural Research",
           "Sustainability", "Land", "Regional Environmental Change", "Cahiers Agricultures",
           "PLOS ONE", "Frontiers in Sustainable Food Systems", "Journal of Hydrology: Regional Studies",
           "International Journal of Remote Sensing"]
FUNDERS = ["European Commission", "Bill & Melinda Gates Foundation", "USAID", "Agence Française de Développement",
           "Deutsche Forschungsgemeinschaft", "CGIAR", "World Bank", "UK Foreign, Commonwealth and Development Office",
           "Swiss National Science Foundation", "Tertiary Education Trust Fund"]


def _inverted(text: str) -> dict[str, list[int]]:
    inv: dict[str, list[int]] = {}
    for i, w in enumerate(text.split()):
        inv.setdefault(w, []).append(i)
    return inv


def generate(n: int = 900, seed: int = 7, years: tuple[int, int] = (2000, 2026)) -> list[dict]:
    rng = np.random.default_rng(seed)
    theme_names = list(THEMES)
    yrs = np.arange(years[0], years[1] + 1)
    growth = np.exp(0.09 * (yrs - yrs[0]))
    growth[-1] *= 0.55  # current year is partial
    year_p = growth / growth.sum()
    authors = [f"A{100000 + i}" for i in range(1400)]
    author_w = 1 / np.arange(1, len(authors) + 1) ** 0.9
    author_w /= author_w.sum()
    author_country = {a: rng.choice(list(INSTITUTIONS), p=None) for a in authors}
    # anchor most authors in basin countries
    for a in authors[: int(len(authors) * 0.55)]:
        author_country[a] = rng.choice(["TD", "CM", "NE", "NG", "NG", "NG", "CM", "CF"])
    ref_pool = {th: [f"W9{idx:02d}{j:05d}" for j in range(120)] for idx, th in enumerate(theme_names)}
    shared_refs = [f"W8000{j:05d}" for j in range(60)]
    works = []
    for i in range(n):
        year = int(rng.choice(yrs, p=year_p))
        rel = (year - years[0]) / (years[1] - years[0])
        tw = np.array([max(0.02, 0.125 + THEMES[t]["trend"] * (rel - 0.5) * 2) for t in theme_names])
        th = theme_names[rng.choice(len(theme_names), p=tw / tw.sum())]
        second = theme_names[rng.integers(len(theme_names))]
        spec = THEMES[th]
        terms = list(rng.choice(spec["terms"], 4, replace=False))
        title = f"{terms[0].capitalize()} and {terms[1]} in the Lake Chad Basin: evidence on {terms[2]}"
        body = []
        for _ in range(int(rng.integers(55, 110))):
            r = rng.random()
            if r < 0.30:
                body.append(str(rng.choice(spec["terms"])))
            elif r < 0.36:
                body.append(str(rng.choice(THEMES[second]["terms"])))
            else:
                body.append(str(rng.choice(FILLER)))
        abstract = " ".join(body) if rng.random() > 0.12 else ""
        n_auth = int(np.clip(rng.poisson(3.5) + 1, 1, 14))
        lead = str(rng.choice(authors, p=author_w))
        # Co-authors mostly come from the lead author's country (domestic teams dominate).
        same = [a for a in authors if author_country[a] == author_country[lead] and a != lead]
        chosen = [lead]
        while len(chosen) < n_auth:
            pool = same if (rng.random() < 0.75 and same) else authors
            cand = str(rng.choice(pool))
            if cand not in chosen:
                chosen.append(cand)
        auths = []
        for pos, a in enumerate(chosen):
            cc = author_country[a]
            inst = INSTITUTIONS[cc][_h(a) % len(INSTITUTIONS[cc])]
            iid = f"I{_h(inst) % 10**8}"
            auths.append({
                "author_position": "first" if pos == 0 else ("last" if pos == n_auth - 1 else "middle"),
                "author": {"id": f"https://openalex.org/{a}", "display_name": f"Author {a[1:]}"},
                "institutions": [{"id": f"https://openalex.org/{iid}", "display_name": inst,
                                  "country_code": cc, "type": INST_TYPE.get(inst, "education")}],
                "countries": [cc], "is_corresponding": pos == 0,
            })
        cites = int(rng.negative_binomial(1.2, 1.2 / (1.2 + 2.5 * (2026 - year) ** 0.9 + 0.3)))
        refs = list(rng.choice(ref_pool[th], int(rng.integers(8, 30)), replace=False))
        refs += list(rng.choice(shared_refs, int(rng.integers(0, 4)), replace=False))
        fwci = float(np.round(rng.lognormal(-0.2, 0.8), 2)) if year < 2026 else None
        pct = float(np.clip(rng.beta(2, 2.2), 0, 1))
        works.append({
            "id": f"https://openalex.org/W7{i:07d}",
            "doi": f"https://doi.org/10.99999/synthetic.{i:05d}",
            "display_name": title,
            "publication_year": year,
            "publication_date": f"{year}-{int(rng.integers(1, 13)):02d}-15",
            "type": str(rng.choice(["article", "article", "article", "review", "book-chapter", "preprint"])),
            "language": "en" if rng.random() > 0.18 else "fr",
            "primary_location": {"source": {"id": f"https://openalex.org/S{_h(s := str(rng.choice(SOURCES))) % 10**7}",
                                            "display_name": s, "type": "journal"}},
            "open_access": {"is_oa": bool(rng.random() < 0.25 + 0.4 * rel),
                            "oa_status": str(rng.choice(["gold", "green", "hybrid", "bronze", "closed"]))},
            "cited_by_count": cites,
            "fwci": fwci,
            "citation_normalized_percentile": {"value": pct, "is_in_top_1_percent": pct > 0.99,
                                               "is_in_top_10_percent": pct > 0.9},
            "authorships": auths,
            "primary_topic": {"display_name": spec["topic"][0], "subfield": {"display_name": spec["topic"][1]},
                              "field": {"display_name": spec["topic"][2]}, "domain": {"display_name": spec["topic"][3]}},
            "topics": [{"id": f"https://openalex.org/T{_h(spec['topic'][0]) % 10**5}", "display_name": spec["topic"][0],
                        "score": 0.95, "subfield": {"display_name": spec["topic"][1]},
                        "field": {"display_name": spec["topic"][2]}, "domain": {"display_name": spec["topic"][3]}}],
            "keywords": [{"display_name": k, "score": round(float(rng.uniform(0.3, 0.8)), 2)}
                         for k in rng.choice(spec["keywords"] + THEMES[second]["keywords"][:2], 3, replace=False)],
            "sustainable_development_goals": [{"id": f"https://metadata.un.org/sdg/{sid}", "display_name": name,
                                               "score": round(float(rng.uniform(0.35, 0.95)), 2)}
                                              for sid, name in spec["sdgs"]],
            "referenced_works": [f"https://openalex.org/{r}" for r in refs],
            "funders": [{"id": f"https://openalex.org/F{_h(f) % 10**6}", "display_name": f}
                        for f in rng.choice(FUNDERS, int(rng.integers(0, 3)), replace=False)],
            "counts_by_year": [{"year": y, "cited_by_count": int(c)} for y, c in
                               zip(range(max(year, 2012), 2027), rng.multinomial(cites, np.ones(2027 - max(year, 2012)) / (2027 - max(year, 2012))))],
            "abstract_inverted_index": _inverted(abstract) if abstract else None,
        })
    return works


def write_demo(raw_dir: Path, query_ids: list[str], n: int = 900, seed: int = 7) -> None:
    """Split the synthetic corpus across the configured queries (with overlap)."""
    works = generate(n=n, seed=seed)
    rng = np.random.default_rng(seed + 1)
    raw_dir.mkdir(parents=True, exist_ok=True)
    for k, qid in enumerate(query_ids):
        with (raw_dir / f"{qid}.jsonl").open("w", encoding="utf-8") as fh:
            for i, w in enumerate(works):
                # first query gets ~60%, others ~70%, overlapping -> tests de-duplication
                if rng.random() < (0.6 if k == 0 else 0.7) or (k == len(query_ids) - 1 and i % 3 == 0):
                    fh.write(json.dumps(w, ensure_ascii=False) + "\n")
