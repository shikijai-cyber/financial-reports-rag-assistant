# AlphaQuery Architecture

AlphaQuery is organised as a reproducible Retrieval-Augmented Generation pipeline.

```text
Public financial outlook PDFs
  -> Bronze: page-level extraction with metadata
  -> Silver: cleaned, page-bounded chunks
  -> Gold: Chroma vector index using sentence-transformer embeddings
  -> Baseline retrieval: dense vector similarity
  -> Enhanced retrieval: dense retrieval + BM25 + Reciprocal Rank Fusion + lexical reranking
  -> Grounded prompt generation with document/page citations
  -> Evaluation over gold-set questions
```

The project separates ingestion, retrieval, generation and evaluation so each part can be tested or replaced independently. This is important because RAG quality depends on both retrieval quality and answer grounding.
