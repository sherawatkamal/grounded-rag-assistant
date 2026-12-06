"""Prove that the frozen questions are consistent with the corpus.

Every evidence quote must occur verbatim, expected answers must satisfy their own fact
patterns, and every pattern that would make an "unanswerable" question answerable must be absent.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from common import correct

from grounded_rag.corpus import load_corpus

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    docs = {d.doc_id: d.text for d in load_corpus(ROOT / "data/corpus")}
    errors: list[str] = []
    for split in ("dev", "test"):
        path = ROOT / f"evaluation/datasets/{split}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if len({r["id"] for r in rows}) != len(rows):
            errors.append(f"{split}: duplicate ids")
        for row in rows:
            if row["answerable"]:
                for ev in (e for group in row["evidence"] for e in group):
                    count = docs[ev["doc_id"]].count(ev["quote"])
                    if count == 0:
                        errors.append(f"{row['id']}: quote missing from {ev['doc_id']}")
                examples = row.get("graded_examples", {"correct": [], "incorrect": []})
                for text in [row["expected_answer"], *examples["correct"]]:
                    if not correct(text, row):
                        errors.append(f"{row['id']}: right answer rejected: {text}")
                for text in examples["incorrect"]:
                    if correct(text, row):
                        errors.append(f"{row['id']}: wrong answer accepted: {text}")
            else:
                for pattern in row["absent_patterns"]:
                    hits = [d for d, text in docs.items() if re.search(pattern, text, re.I)]
                    if hits:
                        errors.append(f"{row['id']}: pattern {pattern!r} found in {hits}")
        answerable = sum(r["answerable"] for r in rows)
        print(f"{split}: {answerable} answerable, {len(rows) - answerable} unanswerable")
    print("\n".join(errors) or "dataset valid")
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
