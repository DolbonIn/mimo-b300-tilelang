from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CATALOG = ROOT / "configs" / "experiment_matrix.json"


def load_catalog(path: str | Path = DEFAULT_CATALOG) -> dict[str, Any]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        catalog = json.load(f)
    if "experiments" not in catalog or not isinstance(catalog["experiments"], list):
        raise ValueError(f"Invalid experiment catalog: {p}")
    return catalog


def get_experiment(experiment_id: str, path: str | Path = DEFAULT_CATALOG) -> dict[str, Any]:
    catalog = load_catalog(path)
    for exp in catalog["experiments"]:
        if exp.get("id") == experiment_id:
            return exp
    raise KeyError(f"Unknown experiment id: {experiment_id}")


def list_experiments(path: str | Path = DEFAULT_CATALOG) -> list[dict[str, str]]:
    catalog = load_catalog(path)
    return [
        {"id": exp["id"], "phase": exp.get("phase", ""), "title": exp.get("title", "")}
        for exp in catalog["experiments"]
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="List MiMo B300 TileLang experiments")
    parser.add_argument("--catalog", default=str(DEFAULT_CATALOG))
    args = parser.parse_args()
    for exp in list_experiments(args.catalog):
        print(f"{exp['id']:<34} {exp['phase']:<24} {exp['title']}")


if __name__ == "__main__":
    main()
