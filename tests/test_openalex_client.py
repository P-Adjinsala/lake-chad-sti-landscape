"""OpenAlex client tested against a fake HTTP session (paging, retries, resume, key handling)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from stilandscape.config import load_config
from stilandscape.ingest.openalex import OpenAlexClient, OpenAlexError, fetch_query

CONFIG = Path(__file__).resolve().parents[1] / "config" / "lake_chad_food_systems.yaml"


class FakeResp:
    def __init__(self, status: int, payload: dict | None = None):
        self.status_code, self._p, self.headers, self.url, self.text = status, payload or {}, {}, "fake", ""

    def json(self):
        return self._p


class FakeSession:
    """Three pages of two works; the first call answers 429 once."""

    def __init__(self):
        self.headers, self.calls, self.failed = {}, [], False

    def get(self, url, params=None, timeout=None):
        self.calls.append(params)
        if not self.failed:
            self.failed = True
            return FakeResp(429)
        pages = {"*": ("c1", 0), "c1": ("c2", 2), "c2": (None, 4)}
        nxt, start = pages[params["cursor"]]
        results = [{"id": f"https://openalex.org/W{i}"} for i in range(start, start + 2)]
        return FakeResp(200, {"meta": {"next_cursor": nxt, "count": 6}, "results": results})


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", "test-key")
    c = load_config(CONFIG, root=tmp_path)
    c.data["openalex"]["sleep_seconds"] = 0
    return c


def test_paging_retry_and_key(cfg, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    session = FakeSession()
    client = OpenAlexClient(cfg, session=session)
    out = fetch_query(client, cfg.queries[0], cfg.paths.raw)
    ids = [json.loads(line)["id"] for line in out.read_text().splitlines()]
    assert len(ids) == 6
    assert all(p["api_key"] == "test-key" for p in session.calls)
    state = json.loads((cfg.paths.raw / f"{cfg.queries[0]['id']}.cursor.json").read_text())
    assert state["done"] and state["n"] == 6
    # A second run is a no-op thanks to the resume state.
    n_calls = len(session.calls)
    fetch_query(client, cfg.queries[0], cfg.paths.raw)
    assert len(session.calls) == n_calls


def test_refuses_to_page_without_key(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    c = load_config(CONFIG, root=tmp_path)
    with pytest.raises(OpenAlexError):
        next(OpenAlexClient(c, session=FakeSession()).iter_works(c.queries[0]))
