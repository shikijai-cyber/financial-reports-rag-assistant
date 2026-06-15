from src.rag.keyword_retriever import reciprocal_rank_fusion, lexical_rerank, tokenize

try:
    from langchain_core.documents import Document
except ModuleNotFoundError:  # pragma: no cover
    from src.rag.keyword_retriever import Document


def make_doc(chunk_id, text, source):
    return Document(page_content=text, metadata={"chunk_id": chunk_id, "retrieval_source": source})


def test_tokenize_keeps_domain_terms():
    assert "higher-for-longer" in tokenize("Higher-for-longer rates")


def test_rrf_deduplicates_and_preserves_sources():
    d1 = make_doc("a", "sound money rates", "dense_vector")
    d2 = make_doc("a", "sound money rates", "keyword_bm25")
    fused = reciprocal_rank_fusion([[d1], [d2]], top_k=1)
    assert len(fused) == 1
    assert "dense_vector" in fused[0].metadata["retrieval_source"]
    assert "keyword_bm25" in fused[0].metadata["retrieval_source"]


def test_lexical_rerank_prefers_query_coverage():
    docs = [make_doc("a", "equities only", "dense_vector"), make_doc("b", "sound money interest rates", "keyword_bm25")]
    ranked = lexical_rerank("sound money rates", docs, top_k=1)
    assert ranked[0].metadata["chunk_id"] == "b"
