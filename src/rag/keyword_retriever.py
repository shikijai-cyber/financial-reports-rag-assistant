"""Keyword retrieval and hybrid ranking utilities for AlphaQuery.

The enhanced pipeline intentionally keeps keyword retrieval dependency-light: a
small BM25 implementation is enough for this assignment corpus and avoids adding
another local service just to demonstrate hybrid retrieval.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:  # keeps lightweight tests importable before project dependencies are installed
    from langchain_core.documents import Document  # type: ignore
except ModuleNotFoundError:  # pragma: no cover - dependency exists after `pip install -r requirements.txt`
    @dataclass
    class Document:  # type: ignore
        page_content: str
        metadata: Dict[str, Any]

from src.rag.retriever import build_filter
from src.utils.config import load_config

TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9\-']+")


def tokenize(text: str) -> List[str]:
    """Tokenise text for lexical matching."""
    return [token.lower() for token in TOKEN_PATTERN.findall(text or "")]


def _safe_metadata_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _chunk_to_document(chunk: Dict[str, Any]) -> Document:
    metadata = {
        "chunk_id": chunk["chunk_id"],
        "doc_id": chunk["doc_id"],
        "document_name": chunk["document_name"],
        "source_file": chunk["source_file"],
        "publisher": chunk["publisher"],
        "year": chunk["year"],
        "doc_type": chunk["doc_type"],
        "page_number": chunk["page_number"],
        "chunk_index": chunk["chunk_index"],
        "page_chunk_index": chunk["page_chunk_index"],
        "section_title": chunk.get("section_title"),
    }
    return Document(
        page_content=chunk["text"],
        metadata={key: _safe_metadata_value(value) for key, value in metadata.items()},
    )


@lru_cache(maxsize=1)
def load_keyword_corpus() -> Tuple[Tuple[Document, ...], Tuple[Counter, ...], Tuple[int, ...], Dict[str, int]]:
    """Load Silver chunks and pre-compute term statistics for BM25."""
    config = load_config()
    silver_dir = Path(config["paths"]["silver_dir"])
    silver_files = sorted(silver_dir.glob("*_chunks.json"))

    if not silver_files:
        raise FileNotFoundError(
            f"No Silver chunk files found in {silver_dir}. Run `make ingest silver` first."
        )

    chunk_records: List[dict] = []
    for path in silver_files:
        with path.open("r", encoding="utf-8") as file:
            chunk_records.extend(json.load(file))

    documents = tuple(_chunk_to_document(chunk) for chunk in chunk_records)
    term_frequencies = tuple(Counter(tokenize(doc.page_content)) for doc in documents)
    doc_lengths = tuple(sum(counter.values()) for counter in term_frequencies)

    document_frequencies: Dict[str, int] = defaultdict(int)
    for counter in term_frequencies:
        for term in counter:
            document_frequencies[term] += 1

    return documents, term_frequencies, doc_lengths, dict(document_frequencies)


def _metadata_matches(metadata: Dict[str, Any], filters: Dict[str, Any]) -> bool:
    """Return True when a document metadata record satisfies all filters."""
    return all(metadata.get(key) == value for key, value in filters.items())


def _bm25_score(
    query_terms: Sequence[str],
    term_frequency: Counter,
    doc_length: int,
    document_frequencies: Dict[str, int],
    corpus_size: int,
    avg_doc_length: float,
    k1: float = 1.5,
    b: float = 0.75,
) -> float:
    """Compute BM25 score for one document chunk."""
    if not query_terms or not doc_length:
        return 0.0

    score = 0.0
    for term in query_terms:
        tf = term_frequency.get(term, 0)
        if tf == 0:
            continue
        df = document_frequencies.get(term, 0)
        idf = math.log(1 + (corpus_size - df + 0.5) / (df + 0.5))
        denominator = tf + k1 * (1 - b + b * doc_length / max(avg_doc_length, 1.0))
        score += idf * ((tf * (k1 + 1)) / denominator)
    return score


def keyword_search(
    query: str,
    top_k: int,
    publisher: Optional[str] = None,
    year: Optional[int] = None,
    document_name: Optional[str] = None,
) -> List[Document]:
    """Retrieve chunks using BM25-style keyword scoring over Silver chunks."""
    documents, term_frequencies, doc_lengths, document_frequencies = load_keyword_corpus()
    query_terms = tokenize(query)
    filters = build_filter(publisher=publisher, year=year, document_name=document_name)
    avg_doc_length = sum(doc_lengths) / max(len(doc_lengths), 1)

    scored: List[Tuple[float, Document]] = []
    for doc, counter, doc_length in zip(documents, term_frequencies, doc_lengths):
        if filters and not _metadata_matches(doc.metadata, filters):
            continue
        score = _bm25_score(
            query_terms=query_terms,
            term_frequency=counter,
            doc_length=doc_length,
            document_frequencies=document_frequencies,
            corpus_size=len(documents),
            avg_doc_length=avg_doc_length,
        )
        if score <= 0:
            continue
        doc_copy = Document(page_content=doc.page_content, metadata=dict(doc.metadata))
        doc_copy.metadata["keyword_score"] = round(score, 6)
        doc_copy.metadata["retrieval_source"] = "keyword_bm25"
        scored.append((score, doc_copy))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [doc for _, doc in scored[:top_k]]


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Iterable[Document]],
    top_k: int,
    rrf_k: int = 60,
) -> List[Document]:
    """Fuse multiple ranked lists using Reciprocal Rank Fusion."""
    fused_scores: Dict[str, float] = defaultdict(float)
    documents_by_id: Dict[str, Document] = {}
    sources_by_id: Dict[str, set] = defaultdict(set)

    for ranked_docs in ranked_lists:
        for rank, doc in enumerate(ranked_docs, start=1):
            chunk_id = doc.metadata.get("chunk_id") or f"{doc.metadata.get('document_name')}:{doc.metadata.get('page_number')}:{rank}"
            fused_scores[chunk_id] += 1.0 / (rrf_k + rank)
            documents_by_id.setdefault(chunk_id, doc)
            source = doc.metadata.get("retrieval_source")
            if source:
                sources_by_id[chunk_id].add(source)

    fused_docs: List[Document] = []
    for chunk_id, score in sorted(fused_scores.items(), key=lambda item: item[1], reverse=True):
        doc = documents_by_id[chunk_id]
        doc.metadata["hybrid_rrf_score"] = round(score, 6)
        doc.metadata["retrieval_source"] = "+".join(sorted(sources_by_id[chunk_id])) or "hybrid"
        fused_docs.append(doc)
        if len(fused_docs) >= top_k:
            break

    return fused_docs


def lexical_rerank(query: str, documents: List[Document], top_k: int) -> List[Document]:
    """Apply a lightweight final rerank using query-token coverage and fused score."""
    query_terms = set(tokenize(query))
    if not query_terms:
        return documents[:top_k]

    scored: List[Tuple[float, Document]] = []
    for doc in documents:
        doc_terms = set(tokenize(doc.page_content))
        coverage = len(query_terms.intersection(doc_terms)) / len(query_terms)
        fused = float(doc.metadata.get("hybrid_rrf_score", 0.0))
        keyword = float(doc.metadata.get("keyword_score", 0.0))
        final_score = fused + (0.05 * coverage) + (0.001 * keyword)
        doc.metadata["rerank_score"] = round(final_score, 6)
        scored.append((final_score, doc))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [doc for _, doc in scored[:top_k]]
