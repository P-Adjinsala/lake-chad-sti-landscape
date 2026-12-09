"""Topic modelling of titles + abstracts and topic trend analysis (foresight).

Method: TF-IDF (uni- and bi-grams) -> NMF. The number of topics k is chosen
from a candidate list by mean UMass coherence of each topic's top terms,
computed on the corpus itself. Each topic is then tracked over time:
its yearly share of documents, and a least-squares slope over the last
`trend_window` complete years labels it as emerging, stable or declining.

NMF is used rather than LDA because it is deterministic with a fixed seed and
behaves better on short texts (many records have a title but a short or
missing abstract). spaCy lemmatisation is used when installed
(`pip install spacy && python -m spacy download en_core_web_sm`), otherwise
a light regex tokenizer is used.
"""
from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer

log = logging.getLogger(__name__)

TOKEN_RE = re.compile(r"[a-z][a-z\-]{2,}")


def _lemmatizer():
    try:
        import spacy

        nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
        log.info("Using spaCy lemmatisation")

        def lemmatize(texts: list[str]) -> list[str]:
            return [" ".join(tok.lemma_.lower() for tok in doc if tok.is_alpha and len(tok) > 2)
                    for doc in nlp.pipe(texts, batch_size=256)]
        return lemmatize
    except Exception:  # spaCy or the model absent
        log.info("spaCy not available - regex tokenisation")
        return lambda texts: [" ".join(TOKEN_RE.findall(t.lower())) for t in texts]


def prepare_corpus(works: pd.DataFrame) -> pd.DataFrame:
    df = works[["work_id", "year", "title", "abstract"]].copy()
    df["text"] = (df["title"].fillna("") + ". " + df["abstract"].fillna("")).str.strip()
    df = df[df["text"].str.len() > 20].reset_index(drop=True)
    df["clean"] = _lemmatizer()(df["text"].tolist())
    return df


def dedupe_terms(terms: list[str], n: int) -> list[str]:
    """Drop unigrams already covered by a chosen bigram ("food" vs "food insecurity")."""
    chosen: list[str] = []
    for term in terms:
        words = set(term.split())
        if any(words <= set(c.split()) for c in chosen):
            continue
        # a bigram absorbs the unigrams it contains
        chosen = [c for c in chosen if not (len(c.split()) == 1 and c in words)]
        chosen.append(term)
        if len(chosen) == n:
            break
    return chosen


def umass_coherence(binary_dtm, top_idx: list[int]) -> float:
    """UMass coherence: mean log((D(wi,wj)+1)/D(wj)) over ordered top-term pairs."""
    sub = binary_dtm[:, top_idx]
    df = np.asarray(sub.sum(axis=0)).ravel()
    co = (sub.T @ sub).toarray()
    score, n = 0.0, 0
    for i in range(1, len(top_idx)):
        for j in range(i):
            if df[j] > 0:
                score += np.log((co[i, j] + 1) / df[j])
                n += 1
    return score / n if n else float("nan")


def fit(works: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    corpus = prepare_corpus(works)
    stop = list(ENGLISH_STOP_WORDS.union(cfg.get("extra_stopwords", [])))
    n_docs = len(corpus)
    min_df = min(int(cfg.get("min_df", 3)), max(1, n_docs // 50))
    tfidf = TfidfVectorizer(stop_words=stop, ngram_range=(1, 2), min_df=min_df,
                            max_df=float(cfg.get("max_df", 0.6)),
                            max_features=int(cfg.get("max_features", 6000)), sublinear_tf=True)
    X = tfidf.fit_transform(corpus["clean"])
    vocab = np.array(tfidf.get_feature_names_out())
    binary = CountVectorizer(vocabulary=tfidf.vocabulary_, binary=True, ngram_range=(1, 2)).fit_transform(corpus["clean"]).tocsc()

    n_top = int(cfg.get("n_top_terms", 10))
    seed = int(cfg.get("random_state", 42))
    scores, models = {}, {}
    for k in cfg.get("k_range", [8, 10, 12]):
        if k >= n_docs:
            continue
        model = NMF(n_components=k, init="nndsvd", random_state=seed, max_iter=600)
        W = model.fit_transform(X)
        coh = [umass_coherence(binary, list(np.argsort(comp)[::-1][:n_top])) for comp in model.components_]
        scores[k] = float(np.nanmean(coh))
        models[k] = (model, W, coh)
        log.info("NMF k=%d  mean UMass coherence=%.3f", k, scores[k])
    best_k = max(scores, key=scores.get)
    model, W, coh = models[best_k]

    topics = []
    for i, comp in enumerate(model.components_):
        ranked = list(vocab[np.argsort(comp)[::-1][: n_top * 3]])
        top = dedupe_terms(ranked, n_top)
        topics.append({"topic": i, "label": " / ".join(top[:3]), "top_terms": ", ".join(top),
                       "coherence": coh[i]})
    topics = pd.DataFrame(topics)

    W_norm = W / np.clip(W.sum(axis=1, keepdims=True), 1e-12, None)
    corpus["topic"] = W_norm.argmax(axis=1)
    corpus["topic_weight"] = W_norm.max(axis=1)
    corpus.loc[W.sum(axis=1) == 0, "topic"] = -1
    sizes = corpus["topic"].value_counts()
    topics["documents"] = topics["topic"].map(sizes).fillna(0).astype(int)
    return {"k": best_k, "k_scores": scores, "topics": topics,
            "doc_topics": corpus[["work_id", "year", "topic", "topic_weight"]],
            "W": W_norm}


def trends(result: dict[str, Any], last_year: int, window: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (trend table, yearly topic shares) with emerging / declining labels."""
    dt = result["doc_topics"]
    dt = dt[dt["topic"] >= 0]
    share = (dt.groupby(["year", "topic"]).size() / dt.groupby("year").size()).rename("share").reset_index()
    years = list(range(last_year - window + 1, last_year + 1))
    rows = []
    for tid, grp in share.groupby("topic"):
        s = grp.set_index("year")["share"].reindex(years).fillna(0)
        slope = float(np.polyfit(np.arange(len(years)), s.values, 1)[0]) if len(years) > 2 else 0.0
        rows.append({"topic": tid, "slope_pp_per_year": slope * 100,
                     "share_start": float(s.iloc[: max(1, window // 3)].mean()),
                     "share_end": float(s.iloc[-max(1, window // 3):].mean())})
    tr = pd.DataFrame(rows)
    if tr.empty:
        return tr, share
    thr = max(0.25, tr["slope_pp_per_year"].abs().median())  # >= 0.25 percentage point / year
    tr["trend"] = np.select([tr["slope_pp_per_year"] >= thr, tr["slope_pp_per_year"] <= -thr],
                            ["emerging", "declining"], "stable")
    tr = tr.merge(result["topics"][["topic", "label", "top_terms", "documents"]], on="topic")
    return tr.sort_values("slope_pp_per_year", ascending=False).reset_index(drop=True), share


def run(t: dict[str, pd.DataFrame], cfg) -> dict[str, Any]:
    tc = cfg.analysis.get("topics", {})
    res = fit(t["works"], tc)
    res["trends"], res["share"] = trends(res, cfg.last_complete_year, int(tc.get("trend_window", 8)))
    return res
