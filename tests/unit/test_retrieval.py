import numpy as np
import pytest

from grounded_rag.embeddings import HashingEmbedder
from grounded_rag.retrieval import BM25, Index, tokenize


def test_tokenize_splits_identifiers_and_keeps_the_whole():
    assert tokenize("What is .spec.backoffLimit?") == ["spec", "backofflimit", "backoff", "limit"]


def test_bm25_prefers_rare_terms_and_scores_unknown_terms_zero():
    bm25 = BM25(["common rare", "common common", "common"])
    assert int(np.argmax(bm25.scores("common rare"))) == 0
    assert bm25.scores("absent").sum() == 0


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_search_finds_the_relevant_section(index, mode):
    hits = index.search("What is the default backoffLimit?", mode, 2).hits
    assert hits[0].chunk.section == "Retries"
    assert hits == sorted(hits, key=lambda h: -h.score)


def test_bm25_returns_nothing_when_no_term_matches(index):
    assert index.search("zzz qqq", "bm25", 3).hits == []


def test_best_similarity_does_not_depend_on_mode(index):
    values = {
        round(index.search("secret size limit", m, 1).best_similarity, 5)
        for m in ("dense", "bm25", "hybrid")
    }
    assert len(values) == 1


def test_cache_is_reused_and_invalidated_by_content(documents, settings):
    class Counting(HashingEmbedder):
        calls = 0

        def embed(self, texts):
            Counting.calls += 1
            return super().embed(texts)

    Index.build(documents, settings, Counting())
    Index.build(documents, settings, Counting())
    assert Counting.calls == 1
    documents[0] = documents[0].model_copy(update={"text": "changed\n"})
    Index.build(documents, settings, Counting())
    assert Counting.calls == 2


def test_mismatched_vectors_are_rejected(index):
    with pytest.raises(ValueError, match="differ"):
        Index(index.chunks, np.zeros((1, 512), dtype=np.float32), HashingEmbedder())
