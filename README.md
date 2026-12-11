# Paper data extractor (FAISS + BM25 + reranker + Gemini)

Upload several scientific papers, name the fields you want, get one table where every value
carries a page reference and a verifiable evidence quote.

```
pip install -r requirements.txt
export GEMINI_API_KEY=your_key
streamlit run app.py                 # web app
python cli.py ingest ./papers        # or CLI
python cli.py extract --fields-file fields.example.json [--no-rerank] [--paper PAPER_ID]
python cli.py ask "What dose was used?"
python tests/smoke_test.py           # offline self-test, no key or downloads needed
```

## Layout (one file per component)

| File | Role |
|---|---|
| `rag/config.py` | every tunable setting (models, chunk size, retrieval depths, workers) |
| `rag/parsing.py` | PDF -> section-aware chunks with page numbers (pymupdf4llm) |
| `rag/embeddings.py` | dense embeddings (sentence-transformers, bge) |
| `rag/vector_store.py` | FAISS, one index per paper, saved to `data/index/` |
| `rag/keyword_search.py` | BM25 keyword search |
| `rag/retriever.py` | FAISS + BM25 -> reciprocal rank fusion -> reranker |
| `rag/reranker.py` | cross-encoder reranker (bge-reranker) |
| `rag/llm.py` | Gemini client with retry/backoff on rate limits |
| `rag/schemas.py` | extraction schema built from the user's fields |
| `rag/extractor.py` | per-paper extraction + quote verification (page/section taken from the matched chunk) |
| `rag/tables.py` | results -> table, references table, Excel export |
| `rag/pipeline.py` | orchestration: ingest, parallel extraction, Q&A |
| `app.py` / `cli.py` | Streamlit UI / command line |

Each component can be swapped independently: for example replace `llm.py` with another provider
exposing `generate(system, prompt, schema=None)`, or pass `reranker=None` to disable reranking.

## Notes

- **Layout**: the `rag/` folder is a Python package; run `app.py` / `cli.py` from the project root.
- **Model**: default is `gemini-3.5-flash` (override with `GEMINI_MODEL` or the sidebar). Google has marked it
  deprecated and routes it to a newer Flash model, so switch to the current Flash model ID when convenient.
- **First run** downloads the bge embedding and reranker models (~1 GB total); later runs use the cache.
- **Scanned PDFs** are not OCR'd; they fail with a clear message. Run OCR (e.g. `ocrmypdf`) first.
- **Reading the output**: pages and sections come from the matched source chunk, never from the model.
  `(unverified)` means the quote was not found in the retrieved text, so check those by hand.
- The reference list is skipped during indexing so citations don't pollute retrieval.
