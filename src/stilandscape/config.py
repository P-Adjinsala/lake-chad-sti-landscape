"""Configuration loading and project paths."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

try:  # optional: a .env file at the project root
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


@dataclass
class Paths:
    root: Path
    raw: Path = field(init=False)
    processed: Path = field(init=False)
    external: Path = field(init=False)
    outputs: Path = field(init=False)
    tables: Path = field(init=False)
    networks: Path = field(init=False)

    def __post_init__(self) -> None:
        self.raw = self.root / "data" / "raw"
        self.processed = self.root / "data" / "processed"
        self.external = self.root / "data" / "external"
        self.outputs = self.root / "outputs"
        self.tables = self.outputs / "tables"
        self.networks = self.outputs / "networks"

    def ensure(self) -> "Paths":
        for p in (self.raw, self.processed, self.external, self.outputs, self.tables, self.networks):
            p.mkdir(parents=True, exist_ok=True)
        return self


@dataclass
class Config:
    data: dict[str, Any]
    paths: Paths
    demo: bool = False

    # Convenience accessors -------------------------------------------------
    @property
    def project(self) -> dict[str, Any]:
        return self.data["project"]

    @property
    def openalex(self) -> dict[str, Any]:
        return self.data["openalex"]

    @property
    def queries(self) -> list[dict[str, Any]]:
        return self.data["queries"]

    @property
    def analysis(self) -> dict[str, Any]:
        return self.data["analysis"]

    @property
    def outputs_cfg(self) -> dict[str, Any]:
        return self.data.get("outputs", {})

    @property
    def focal_countries(self) -> list[str]:
        return [c.upper() for c in self.project.get("focal_countries", [])]

    @property
    def last_complete_year(self) -> int:
        return int(self.project["last_complete_year"])

    @property
    def api_key(self) -> str | None:
        return os.environ.get("OPENALEX_API_KEY") or None


def load_config(path: str | Path, root: str | Path | None = None, demo: bool = False) -> Config:
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    root_dir = Path(root) if root else path.resolve().parent.parent
    paths = Paths(root_dir)
    if demo:
        # Demo runs never touch real data folders.
        paths = Paths(root_dir / "demo_run")
    return Config(data=data, paths=paths.ensure(), demo=demo)
