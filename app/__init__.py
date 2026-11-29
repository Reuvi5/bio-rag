"""BioWeaver: a retrieval-grounded biography writer.

The package is deliberately flat. Each module owns one stage of the pipeline:

    textutil   normalising, tokenising and sentence-splitting text
    chunking   cutting documents into overlapping, stably-identified chunks
    embeddings turning text into vectors (offline hash / Voyage / OpenAI)
    store      SQLite + numpy persistence for documents, chunks and vectors
    retrieval  dense + BM25 hybrid search with an explicit relevance gate
    queries    the 20 assignment queries as {person} templates
    prompts    the strict "only these snippets" prompt builders
    llm        generation clients (Anthropic / OpenAI / scripted stub)
    grounding  citation parsing and sentence-level audit of the output
    runlog     append-only JSONL run logs with secret redaction
    pipeline   orchestration: ingest, run the 20 queries, weave, canary
    corpus     fetching Wikipedia pages about the subject
    gutenberg  public-domain books by or about the subject
    wikisource the subject's own writings, via the Author: namespace
    server     FastAPI app serving the single-page UI and JSON API
    cli        command line entry point
"""

__version__ = "1.0.0"
