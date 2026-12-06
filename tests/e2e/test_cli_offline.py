"""The shipped corpus, the CLI and the mock provider together, without network or model files."""

import json
from pathlib import Path

import pytest

from grounded_rag.cli import main

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def offline(monkeypatch, settings, tmp_path):
    monkeypatch.setenv("RAG_LLM_PROVIDER", "mock")
    monkeypatch.setenv("RAG_EMBEDDER", "hashing")
    monkeypatch.setenv("RAG_CORPUS_DIR", str(ROOT / "data/corpus"))
    monkeypatch.setenv("RAG_INDEX_DIR", str(tmp_path / "index"))


def test_cited_answer_matches_the_source_document(capsys):
    question = "Individual Secrets are limited in size to how much?"
    assert main(["ask", "--json", question]) == 0
    answer = json.loads(capsys.readouterr().out)
    assert answer["status"] == "answered"
    citation = answer["citations"][0]
    source = (ROOT / f"data/corpus/docs/{citation['doc_id']}.md").read_text()
    assert source[citation["start"] : citation["end"]] == citation["quote"]


def test_human_readable_output_and_abstention(capsys):
    assert main(["ask", "Who won the 1998 football world cup final?"]) == 0
    assert "do not contain enough evidence" in capsys.readouterr().out


def test_errors_exit_nonzero(capsys):
    assert main(["ask", " "]) == 1
    assert "error:" in capsys.readouterr().err
