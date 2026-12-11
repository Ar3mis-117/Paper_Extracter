# Paper data extractor (FAISS + BM25 + reranker + Gemini)

Upload several scientific papers, name the fields you want, and get one table. Each value comes with a
page reference and an evidence quote. Quotes are checked against the retrieved source text, and any
that can't be matched are flagged `(unverified)`.

## Quick start

Run everything from the project root.

```
pip install -r requirements.txt
export GEMINI_API_KEY=your_key      # Windows PowerShell: $env:GEMINI_API_KEY="your_key"
streamlit run streamli_app.py
```

The first run downloads two models from Hugging Face (`BAAI/bge-small-en-v1.5` and
`BAAI/bge-reranker-base`), so it needs an internet connection and some disk space.

## Project structure

```
project/
├── app.py              # Streamlit UI
├── cli.py              # command line
├── requirements.txt
├── README.md
├── .env                # optional, holds GEMINI_API_KEY
├── data/               # created automatically
│   ├── uploads/        # saved PDFs
│   └── index/          # one FAISS index per paper
└── rag/
    ├── __init__.py
    ├── config.py
    ├── parsing.py
    ├── embeddings.py
    ├── vector_store.py
    ├── keyword_search.py
    ├── retriever.py
    ├── reranker.py
    ├── llm.py
    ├── schemas.py
    ├── extractor.py
    ├── tables.py
    └── pipeline.py
```

`streamlit_app.py` and `cli.py` import from the `rag` package (`from rag import ...`), so the component files
must live inside a `rag/` folder next to them.

## Web app

```
streamlit run streamlit_app.py
```

1. Upload one or more PDFs.
2. Edit the table of fields to extract (a name plus an optional hint).
3. Click **Extract data**.

The results appear in two tabs: **Table** (one row per paper, cells like `value [p.N]`) and
**References** (one row per paper and field, with section, quote and verification flag). Both can be
downloaded as CSV or Excel. You can enter the API key in the sidebar instead of using the environment
variable.

## Command line

Global options (`--data-dir`, `--no-rerank`) go **before** the subcommand.

```
# 1. Index a folder of PDFs
python cli.py ingest ./papers

# 2. Extract fields from every indexed paper
python cli.py extract --fields-file fields.json
python cli.py --no-rerank extract --fields-file fields.json   # faster, less accurate

# 3. Ask a free-form question across all indexed papers
python cli.py ask "What dose was used?"
```

`fields.json` maps each field name to a short hint:

```json
{
  "sample size": "number of participants",
  "study design": "RCT, cohort, simulation...",
  "primary outcome": ""
}
```

Without `--fields-file`, the CLI asks for the fields interactively. `extract` writes `results.csv`
(the references table) and `results.xlsx` (table + references) to the current folder.

## Configuration

| Setting | How to change it |
|---|---|
| API key | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) environment variable, a `.env` file, or the app sidebar |
| Gemini model | `GEMINI_MODEL` environment variable, or the sidebar field |
| Everything else (embedding/reranker models, chunk size, retrieval depths, workers) | `rag/config.py` |

A `.env` file is read automatically if `python-dotenv` is installed (`pip install python-dotenv`).

If you hit Gemini rate limits, lower the number of parallel papers (`max_workers` in `config.py`, or the
sidebar slider). Rate-limit errors are retried automatically with backoff.

## How it works

1. **Parse**: PDF to section-aware chunks with page numbers (pymupdf4llm).
2. **Index**: dense embeddings go into one FAISS index per paper, and a BM25 index is built for keyword search.
3. **Retrieve**: for each field, FAISS and BM25 results are merged with reciprocal rank fusion, then reranked by a cross-encoder.
4. **Extract**: Gemini returns schema-constrained JSON (value, evidence quote, page) for every field.
5. **Verify**: each quote is searched for in the retrieved text. On a match, the page and section are taken from the matched chunk.

Re-uploading the same file is skipped, because files are identified by a hash of their content.

## Components

| File | Role |
|---|---|
| `rag/config.py` | every tunable setting |
| `rag/parsing.py` | PDF to section-aware chunks with page numbers |
| `rag/embeddings.py` | dense embeddings (sentence-transformers, bge) |
| `rag/vector_store.py` | FAISS, one index per paper, saved to `data/index/` |
| `rag/keyword_search.py` | BM25 keyword search |
| `rag/retriever.py` | FAISS + BM25, reciprocal rank fusion, reranker |
| `rag/reranker.py` | cross-encoder reranker (bge-reranker) |
| `rag/llm.py` | Gemini client with retry/backoff on rate limits |
| `rag/schemas.py` | extraction schema built from the user's fields |
| `rag/extractor.py` | per-paper extraction and quote verification |
| `rag/tables.py` | results to table, references table, Excel export |
| `rag/pipeline.py` | orchestration: ingest, parallel extraction, Q&A |

Each component can be swapped independently. For example, replace `llm.py` with another provider that
exposes `generate(system, prompt, schema=None)`, or pass `reranker=None` to disable reranking.

## Limitations

- **Scanned PDFs** are not supported. Run OCR first, otherwise indexing fails with "No readable text found".
- **Quote verification checks the quote, not the value.** A verified quote means the text exists in the
  paper, not that the extracted value is correct. Always spot-check important numbers.
- Only the chunks retrieved for each field are sent to Gemini, so information that is hard to retrieve
  (for example, details buried in large tables) can be missed and reported as "not reported".