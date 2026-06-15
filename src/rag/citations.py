"""Citation formatting utilities."""

from __future__ import annotations

import re
from typing import List


def _normalise(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9]+", (text or "").lower()))


def format_citations(retrieved_docs: List, answer: str) -> List[str]:
    """Return deduplicated citations relevant to the generated answer.

    The generator is asked to cite inline, but models are not perfectly
    consistent. This helper therefore keeps any citation already mentioned in
    the answer and falls back to the highest-overlap retrieved chunks.
    """
    citations = []
    answer_tokens = _normalise(answer)

    for doc in retrieved_docs:
        document_name = doc.metadata.get("document_name", "Unknown Document")
        page_number = doc.metadata.get("page_number", "?")
        citation = f"[{document_name}, p. {page_number}]"
        chunk_tokens = _normalise(doc.page_content)
        overlap = len(answer_tokens.intersection(chunk_tokens))

        if citation in answer or overlap >= 3:
            citations.append(citation)

    if not citations and retrieved_docs:
        doc = retrieved_docs[0]
        citations.append(
            f"[{doc.metadata.get('document_name', 'Unknown Document')}, p. {doc.metadata.get('page_number', '?')}]"
        )

    return list(dict.fromkeys(citations))
