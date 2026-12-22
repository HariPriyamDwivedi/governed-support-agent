import math
from pathlib import Path

from support_agent.embeddings import HashingEmbeddings
from support_agent.retriever import Chunk, KeywordRetriever, fuse, is_grounded, tokenize
from support_agent.vector_store import VectorRetriever

KB = Path(__file__).resolve().parent.parent / "data" / "kb"


def test_single_letters_from_possessives_are_not_tokens():
    assert "s" not in tokenize("What is the CEO's favourite colour?")


def test_chunks_are_paragraphs_not_headings():
    chunks = KeywordRetriever(KB).chunks
    assert chunks and not any(c.text.startswith("#") for c in chunks)


def test_hashing_embeddings_are_deterministic_and_normalised():
    emb = HashingEmbeddings(dim=64)
    a, b = emb.embed_query("express delivery"), emb.embed_query("express delivery")
    assert a == b and len(a) == 64
    assert math.isclose(math.sqrt(sum(x * x for x in a)), 1.0, rel_tol=1e-6)


def test_vector_search_finds_express_delivery():
    hits = VectorRetriever(KB, HashingEmbeddings()).search("how fast is express delivery", k=3)
    assert hits[0].method == "vector"
    assert any(h.source == "express_delivery.md" and "1 to 2 working days" in h.text for h in hits)
    assert all(0.0 <= h.score <= 1.0 for h in hits)


def test_fuse_merges_duplicates_and_ranks_agreement_first():
    a = Chunk("a.md", "shared", 0.4, "keyword")
    only_kw = Chunk("b.md", "keyword only", 0.9, "keyword")
    a_vec = Chunk("a.md", "shared", 0.7, "vector")
    only_vec = Chunk("c.md", "vector only", 0.8, "vector")
    fused = fuse([only_kw, a], [a_vec, only_vec], k=3)
    assert fused[0].text == "shared"
    assert fused[0].method == "keyword+vector"
    assert len({(c.source, c.text) for c in fused}) == len(fused)


def test_index_rebuilds_when_kb_changes(tmp_path):
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "a.md").write_text("# A\n\nParcels go by bullock cart.\n")
    store = tmp_path / "chroma"
    assert "bullock" in VectorRetriever(kb, HashingEmbeddings(), persist_dir=store).search("bullock cart", k=1)[0].text
    (kb / "a.md").write_text("# A\n\nParcels go by drone.\n")
    assert "drone" in VectorRetriever(kb, HashingEmbeddings(), persist_dir=store).search("drone", k=1)[0].text


def test_grounding_uses_either_method():
    assert is_grounded([Chunk("a.md", "x", 0.30, "keyword")])
    assert is_grounded([Chunk("a.md", "x", 0.90, "vector")])
    assert not is_grounded([Chunk("a.md", "x", 0.10, "keyword"), Chunk("b.md", "y", 0.20, "vector")])
    assert not is_grounded([])


def test_ship_matches_shipping_and_locked_matches_lock():
    assert tokenize("Do you ship abroad?")[0] == tokenize("International shipping")[1]
    assert tokenize("locked") == tokenize("lock")
    assert tokenize("delivered") == tokenize("deliver")


def test_placeholders_are_not_search_words():
    assert tokenize("Do you ship to <LOCATION_1>?") == tokenize("Do you ship to?")


def test_one_shared_word_is_not_grounding():
    chunk = Chunk("cod_policy.md", "Cash on delivery is not available for remote pin codes.", 0.47, "keyword")
    assert not is_grounded([chunk], query="Are you hiring delivery partners?")
    assert is_grounded([chunk], query="Is cash on delivery available for remote pin codes?")


def test_arrived_matches_arrives():
    assert tokenize("arrived") == tokenize("arrives") == tokenize("arrive")


def test_coverage_counts_the_document_title():
    chunk = Chunk("payment_methods.md", "Kirana Cart accepts UPI, debit and credit cards.", 0.4, "keyword")
    assert is_grounded([chunk], query="Which payment methods do you accept?")


def test_document_title_helps_keyword_search():
    top = KeywordRetriever(KB).search("Which payment methods do you accept?", k=1)[0]
    assert top.source == "payment_methods.md" and "accepts UPI" in top.text
