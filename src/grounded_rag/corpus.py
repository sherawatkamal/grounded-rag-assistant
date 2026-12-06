"""Corpus preparation: turn Hugo-flavoured Markdown into clean text with provenance."""

from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import BaseModel


class Document(BaseModel):
    doc_id: str
    title: str
    url: str
    source_path: str
    license: str
    retrieved: str
    sha256: str
    text: str = ""


_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_TOOLTIP = re.compile(r"{{[<%]\s*glossary_tooltip\b(.*?)[>%]}}", re.DOTALL)
_FEATURE = re.compile(r"{{[<%]\s*feature-state\b(.*?)[>%]}}", re.DOTALL)
_SHORTCODE = re.compile(r"{{[<%].*?[>%]}}", re.DOTALL)
_LINK = re.compile(r"(?<!!)\[([^\]]+)\]\((?:[^()\s]|\([^()]*\))*(?:\s+\"[^\"]*\")?\)")
_ANCHOR = re.compile(r"[ \t]*\{#[^}]+\}")


def _attr(body: str, name: str) -> str | None:
    match = re.search(rf'{name}\s*=\s*"([^"]*)"', body)
    return match.group(1) if match else None


def _tooltip(match: re.Match[str]) -> str:
    body = match.group(1)
    return _attr(body, "text") or (_attr(body, "term_id") or "").replace("-", " ")


def _feature(match: re.Match[str]) -> str:
    version = _attr(match.group(1), "for_k8s_version")
    state = _attr(match.group(1), "state")
    return f"Feature state: Kubernetes {version} [{state}]" if version and state else ""


def clean_markdown(raw: str) -> tuple[str, str]:
    """Return ``(title, text)``. Tooltip text is kept because it carries sentence content."""
    title = ""
    front = _FRONT_MATTER.match(raw)
    if front:
        found = re.search(r"^title:\s*(.+)$", front.group(1), re.MULTILINE)
        title = found.group(1).strip().strip("\"'") if found else ""
        raw = raw[front.end() :]
    text = _COMMENT.sub("", raw)
    text = _TOOLTIP.sub(_tooltip, text)
    text = _FEATURE.sub(_feature, text)
    text = re.sub(r'{{[<%]\s*heading\s+"([^"]+)"\s*[>%]}}', r"\1", text)
    text = _SHORTCODE.sub("", text)
    text = _LINK.sub(r"\1", text)
    text = _ANCHOR.sub("", text)
    # Reference lists of links say nothing on their own.
    text = re.split(r"^##\s+whatsnext\s*$", text, flags=re.MULTILINE)[0]
    text = re.sub(r"[ \t]+$", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"
    return title, text


def load_corpus(directory: Path) -> list[Document]:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    documents = []
    for entry in manifest["documents"]:
        text = (directory / "docs" / f"{entry['doc_id']}.md").read_text(encoding="utf-8")
        documents.append(Document(**entry, text=text))
    if not documents:
        raise ValueError(f"no documents listed in {directory / 'manifest.json'}")
    return documents
