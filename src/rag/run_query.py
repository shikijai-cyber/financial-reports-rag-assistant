"""Simple local query runner for AlphaQuery."""

from __future__ import annotations

from src.rag.chain import answer_question


def main() -> None:
    """Run one example query locally using the enhanced pipeline."""
    question = "Which document says bonds are back?"

    result = answer_question(question=question, retrieval_strategy="enhanced")

    print("\nQUESTION:")
    print(question)

    print("\nRETRIEVAL STRATEGY:")
    print(result["retrieval_strategy"])

    print("\nANSWER:")
    print(result["answer"])

    print("\nCITATIONS:")
    for citation in result["citations"]:
        print(f"- {citation}")

    print("\nLATENCY:")
    print(result["latency_seconds"], "seconds")

    print("\nRETRIEVED CHUNKS:")
    for i, doc in enumerate(result["retrieved_docs"], start=1):
        print(f"\n--- Chunk {i} ---")
        print(doc.metadata)
        print(doc.page_content[:400])


if __name__ == "__main__":
    main()
