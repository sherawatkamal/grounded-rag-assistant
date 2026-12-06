import json

import pytest

from conftest import TEXTS, make_doc
from grounded_rag.chunking import chunk_document
from grounded_rag.corpus import clean_markdown, load_corpus


def test_clean_markdown_keeps_sentence_content_and_drops_markup():
    raw = (
        '---\ntitle: "My Page"\nweight: 3\n---\n<!-- hidden -->\n'
        'A {{< glossary_tooltip text="Pod" term_id="pod" >}} and a '
        '{{< glossary_tooltip term_id="kube-proxy" >}}. See [the docs](/a/(b)/c "t").\n'
        '{{< feature-state for_k8s_version="v1.2" state="beta" >}}\n{{< note >}}\nKeep.\n'
        '## Title {#anchor}\n## {{% heading "whatsnext" %}}\n* dropped\n'
    )
    title, text = clean_markdown(raw)
    assert title == "My Page"
    assert "A Pod and a kube proxy. See the docs." in text
    assert "Feature state: Kubernetes v1.2 [beta]" in text
    assert "Keep." in text
    assert "## Title\n" in text
    for gone in ("hidden", "{{", "dropped", "#anchor"):
        assert gone not in text


def test_load_corpus_rejects_empty_manifest(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"documents": []}))
    with pytest.raises(ValueError, match="no documents"):
        load_corpus(tmp_path)


@pytest.mark.parametrize("strategy", ["fixed", "structured", "contextual"])
def test_offsets_always_point_at_the_chunk_text(strategy):
    doc = make_doc("d", "\n\n".join(f"## H{i}\n\n" + f"word{i} " * 120 for i in range(5)))
    chunks = chunk_document(doc, strategy, size=300, overlap=50)
    assert len(chunks) > 5
    assert all(doc.text[c.start : c.end] == c.text for c in chunks)
    covered = set().union(*(range(c.start, c.end) for c in chunks))
    missing = "".join(ch for i, ch in enumerate(doc.text) if i not in covered)
    assert missing.strip() == ""


def test_structured_chunks_respect_headings_but_not_comments_in_code():
    chunks = chunk_document(make_doc("job", TEXTS["job"]), "structured")
    assert [c.section for c in chunks] == ["", "Retries", "Retries > Per index"]
    assert "# not a heading" in chunks[1].text


def test_contextual_prefix_is_indexed_but_not_shown():
    chunk = chunk_document(make_doc("job", TEXTS["job"]), "contextual")[1]
    assert chunk.index_text.startswith("Job > Retries\n")
    assert not chunk.text.startswith("Job")


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError, match="overlap"):
        chunk_document(make_doc("d", "x"), "fixed", size=200, overlap=200)
