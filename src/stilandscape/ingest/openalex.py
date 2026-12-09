"""OpenAlex ingestion: cursor paging, retries with back-off, raw JSONL cache.

Since 13 February 2026 the OpenAlex API requires a (free) API key and bills
requests against a daily budget. This client therefore:
  * reads the key from OPENALEX_API_KEY and refuses to page without it;
  * offers `count_query` (one request, per_page=1) to size a query first;
  * writes every page to a raw JSONL file and can resume an interrupted run.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Iterator

import requests

from ..config import Config

log = logging.getLogger(__name__)


class OpenAlexError(RuntimeError):
    pass


def build_filter(query: dict[str, Any]) -> str:
    """Turn a query block from the config into an OpenAlex `filter` string.

    The free-text part goes into `title_and_abstract.search`, which supports
    boolean operators (AND / OR / NOT, quotes, parentheses). Filter values
    must not contain commas: commas separate filters in OpenAlex.
    """
    parts: list[str] = []
    search = " ".join(str(query.get("search", "")).split())
    if search:
        if "," in search:
            raise ValueError(f"Query {query['id']}: remove commas from the search string")
        parts.append(f"title_and_abstract.search:{search}")
    for key, value in (query.get("filters") or {}).items():
        parts.append(f"{key}:{value}")
    return ",".join(parts)


class OpenAlexClient:
    def __init__(self, cfg: Config, session: requests.Session | None = None) -> None:
        oa = cfg.openalex
        self.base_url = oa["base_url"].rstrip("/")
        self.per_page = int(oa.get("per_page", 200))
        self.sleep = float(oa.get("sleep_seconds", 0.15))
        self.max_retries = int(oa.get("max_retries", 6))
        self.api_key = cfg.api_key
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": "stilandscape/1.0 (STI landscape analysis)"})

    # -- low level -----------------------------------------------------------
    def _get(self, endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
        if self.api_key:
            params = {**params, "api_key": self.api_key}
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        delay = 1.0
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.session.get(url, params=params, timeout=60)
            except requests.RequestException as exc:
                log.warning("Network error (%s), retry %d/%d", exc, attempt, self.max_retries)
                time.sleep(delay)
                delay = min(delay * 2, 60)
                continue
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in (429, 500, 502, 503, 504):
                retry_after = resp.headers.get("Retry-After")
                wait = float(retry_after) if retry_after and retry_after.isdigit() else delay
                log.warning("HTTP %s, waiting %.0fs (retry %d/%d)", resp.status_code, wait,
                            attempt, self.max_retries)
                time.sleep(wait)
                delay = min(delay * 2, 60)
                continue
            raise OpenAlexError(f"HTTP {resp.status_code} on {resp.url.split('api_key')[0]}: {resp.text[:500]}")
        raise OpenAlexError(f"Gave up after {self.max_retries} retries on {url}")

    # -- public --------------------------------------------------------------
    def count(self, query: dict[str, Any]) -> int:
        data = self._get("works", {"filter": build_filter(query), "per_page": 1})
        return int(data["meta"]["count"])

    def rate_limit(self) -> dict[str, Any] | None:
        if not self.api_key:
            return None
        return self._get("rate-limit", {})

    def iter_works(self, query: dict[str, Any], cursor: str = "*",
                   max_records: int | None = None) -> Iterator[tuple[list[dict], str | None]]:
        """Yield (page_results, next_cursor) until exhausted or capped."""
        if not self.api_key:
            raise OpenAlexError(
                "OPENALEX_API_KEY is not set. Cursor paging needs a free key from "
                "https://openalex.org/settings/api - put it in a .env file at the project root."
            )
        fetched = 0
        params: dict[str, Any] = {"filter": build_filter(query), "per_page": self.per_page}
        select = query.get("select")
        if select:
            params["select"] = ",".join(select)
        while cursor:
            data = self._get("works", {**params, "cursor": cursor})
            results = data.get("results", [])
            cursor = data.get("meta", {}).get("next_cursor")
            if not results:
                break
            fetched += len(results)
            yield results, cursor
            if max_records and fetched >= max_records:
                log.warning("Query %s capped at %d records", query["id"], max_records)
                break
            time.sleep(self.sleep)


def fetch_query(client: OpenAlexClient, query: dict[str, Any], raw_dir: Path,
                max_records: int | None = None, resume: bool = True) -> Path:
    """Fetch one query into data/raw/<query_id>.jsonl (resumable)."""
    out = raw_dir / f"{query['id']}.jsonl"
    state = raw_dir / f"{query['id']}.cursor.json"
    cursor = "*"
    n = 0
    mode = "w"
    if resume and state.exists() and out.exists():
        st = json.loads(state.read_text(encoding="utf-8"))
        if st.get("done"):
            log.info("Query %s already complete (%s records) - skipping", query["id"], st.get("n"))
            return out
        cursor, n, mode = st["cursor"], int(st["n"]), "a"
        log.info("Resuming %s at %d records", query["id"], n)

    with out.open(mode, encoding="utf-8") as fh:
        for results, next_cursor in client.iter_works(query, cursor=cursor,
                                                      max_records=(max_records - n) if max_records else None):
            for work in results:
                fh.write(json.dumps(work, ensure_ascii=False) + "\n")
            n += len(results)
            state.write_text(json.dumps({"cursor": next_cursor, "n": n, "done": False}), encoding="utf-8")
            log.info("%s: %d records", query["id"], n)
    state.write_text(json.dumps({"cursor": None, "n": n, "done": True}), encoding="utf-8")
    return out


def fetch_all(cfg: Config, max_records: int | None = None, resume: bool = True) -> list[Path]:
    client = OpenAlexClient(cfg)
    cap = max_records or cfg.openalex.get("max_records_per_query")
    return [fetch_query(client, q, cfg.paths.raw, max_records=cap, resume=resume) for q in cfg.queries]


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)
