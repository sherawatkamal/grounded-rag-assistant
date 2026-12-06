"""Shared evaluation code: labels, metrics and provenance."""

from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
from importlib.metadata import version
from math import sqrt
from pathlib import Path
from typing import Any

from grounded_rag.corpus import load_corpus

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "evaluation/results"
Span = tuple[str, int, int]


def load_split(split: str) -> list[dict[str, Any]]:
    """Load a frozen split and attach document offsets to its evidence."""
    path = ROOT / f"evaluation/datasets/{split}.jsonl"
    expected = dict(
        reversed(line.split()) for line in (path.parent / "SHA256SUMS").read_text().splitlines()
    )
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected[path.name]:
        raise SystemExit(f"{path.name} differs from its frozen checksum")
    docs = {d.doc_id: d.text for d in load_corpus(ROOT / "data/corpus")}
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        row["spans"] = [
            [
                (e["doc_id"], (at := docs[e["doc_id"]].index(e["quote"])), at + len(e["quote"]))
                for e in group
            ]
            for group in row.get("evidence", [])
        ]
    return rows


def holds(region: Span, span: Span) -> bool:
    """True if the region contains at least half of the evidence, or lies inside it."""
    (doc, start, end), (d, s, e) = region, span
    overlap = min(end, e) - max(start, s)
    return doc == d and overlap > 0 and (overlap >= 0.5 * (e - s) or overlap == end - start)


def completion_rank(regions: list[Span], groups: list[list[Span]]) -> int | None:
    """First rank at which the regions so far hold one passage from every evidence group."""
    missing = list(range(len(groups)))
    for rank, region in enumerate(regions, start=1):
        missing = [g for g in missing if not any(holds(region, s) for s in groups[g])]
        if not missing:
            return rank
    return None


def correct(answer: str, label: dict[str, Any]) -> bool:
    """Deterministic: each fact group matches one of its patterns, and no forbidden one does."""

    def found(pattern: str) -> bool:
        return re.search(pattern, answer, re.IGNORECASE) is not None

    facts = all(any(found(p) for p in group) for group in label["required_facts"])
    return facts and not any(found(p) for p in label.get("forbidden", []))


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def wilson(successes: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a proportion. Unlike the bootstrap it stays honest at 0/n and n/n."""
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def provenance(**extra: Any) -> dict[str, Any]:
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"],  # noqa: S607
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    packages = ("faiss-cpu", "sentence-transformers", "langchain-text-splitters")
    return {
        "commit": git.stdout.strip() if git.returncode == 0 else "uncommitted",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {p: version(p) for p in packages},
        "dataset_sha256": (ROOT / "evaluation/datasets/SHA256SUMS").read_text().split()[::2],
        **extra,
    }


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")
