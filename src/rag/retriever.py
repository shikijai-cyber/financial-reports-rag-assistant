"""Retriever utilities for AlphaQuery."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.utils.config import load_config

VECTORSTORE = None  # Global variable to hold the loaded vector store instance


def load_vectorstore():
    """Load persisted Chroma vector store."""
    global VECTORSTORE
    if VECTORSTORE is None:
        from langchain_chroma import Chroma
        from src.providers.embeddings import get_embeddings

        config = load_config()
        embeddings = get_embeddings(config["embeddings"])

        VECTORSTORE = Chroma(
            persist_directory=config["paths"]["chroma_dir"],
            embedding_function=embeddings,
            collection_name=config["retrieval"].get("collection_name", "alphaquery_financial_docs"),
        )
    return VECTORSTORE


def build_filter(
    publisher: Optional[str] = None,
    year: Optional[int] = None,
    document_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Build Chroma metadata filter dictionary."""
    filter_dict: Dict[str, Any] = {}

    if publisher:
        filter_dict["publisher"] = publisher
    if year:
        filter_dict["year"] = year
    if document_name:
        filter_dict["document_name"] = document_name

    return filter_dict


def _dense_search(
    query: str,
    top_k: int,
    publisher: Optional[str] = None,
    year: Optional[int] = None,
    document_name: Optional[str] = None,
) -> List:
    """Retrieve chunks using vector similarity only."""
    vectorstore = load_vectorstore()
    filter_dict = build_filter(
        publisher=publisher,
        year=year,
        document_name=document_name,
    )

    search_kwargs: Dict[str, Any] = {"k": top_k}
    if filter_dict:
        search_kwargs["filter"] = filter_dict

    docs_and_scores = vectorstore.similarity_search_with_score(query, **search_kwargs)
    documents: List = []
    for doc, score in docs_and_scores:
        doc.metadata = dict(doc.metadata)
        doc.metadata["dense_score"] = round(float(score), 6)
        doc.metadata["retrieval_source"] = "dense_vector"
        documents.append(doc)
    return documents


def _enhanced_hybrid_search(
    query: str,
    top_k: int,
    publisher: Optional[str] = None,
    year: Optional[int] = None,
    document_name: Optional[str] = None,
) -> List:
    """Retrieve chunks using dense + BM25 hybrid retrieval with reranking."""
    from src.rag.keyword_retriever import keyword_search, lexical_rerank, reciprocal_rank_fusion

    config = load_config()
    hybrid_config = config.get("retrieval", {}).get("hybrid", {})
    candidate_k = int(hybrid_config.get("candidate_k", max(top_k * 4, 12)))
    rrf_k = int(hybrid_config.get("rrf_k", 60))

    dense_docs = _dense_search(
        query=query,
        top_k=candidate_k,
        publisher=publisher,
        year=year,
        document_name=document_name,
    )
    keyword_docs = keyword_search(
        query=query,
        top_k=candidate_k,
        publisher=publisher,
        year=year,
        document_name=document_name,
    )
    fused_docs = reciprocal_rank_fusion([dense_docs, keyword_docs], top_k=candidate_k, rrf_k=rrf_k)
    return lexical_rerank(query=query, documents=fused_docs, top_k=top_k)


def retrieve_chunks(
    query: str,
    top_k: Optional[int] = None,
    publisher: Optional[str] = None,
    year: Optional[int] = None,
    document_name: Optional[str] = None,
    strategy: Optional[str] = None,
) -> List:
    """Retrieve relevant chunks with optional metadata filtering.

    Strategies:
        baseline: dense vector retrieval only.
        enhanced: dense vector + keyword BM25 hybrid retrieval with RRF and reranking.
    """
    config = load_config()
    retrieval_config = config.get("retrieval", {})
    selected_strategy = (strategy or retrieval_config.get("strategy", "enhanced")).lower()
    k = top_k or int(retrieval_config.get("top_k", 4))

    if selected_strategy == "baseline":
        return _dense_search(
            query=query,
            top_k=k,
            publisher=publisher,
            year=year,
            document_name=document_name,
        )
    if selected_strategy == "enhanced":
        return _enhanced_hybrid_search(
            query=query,
            top_k=k,
            publisher=publisher,
            year=year,
            document_name=document_name,
        )

    raise ValueError(
        f"Unknown retrieval strategy '{strategy}'. Use 'baseline' or 'enhanced'."
    )
