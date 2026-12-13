# Paper data extractor

Upload scientific papers (PDF), choose the fields you want, and get a table where **every value points back to its source**: the page number, the section and the exact supporting quote.

The app finds the relevant passages in each paper, sends only those excerpts to a language model, and then checks each returned quote against the paper's text. Quotes that can't be found word for word are flagged as `(unverified)`, so you know what to double-check.

> Can access through - https://paperextracter-agnosticllm.streamlit.app/

## Features

- **Bulk extraction.** Process many PDFs in one run, in parallel.
- **Your own fields.** Type field names and optional hints, or import them from a CSV, TSV or Excel file. The app detects automatically whether names run across the first row or down the first column.
- **Page references and evidence.** Each cell shows `value [p.N]`. A References tab lists the section and the verbatim quote for every value.
- **Quote verification.** Quotes are matched against the paper text, ignoring case, markdown marks, dashes and whitespace.
- **Multiple model providers.** Gemini, OpenAI, Anthropic, or any OpenAI-compatible local server (Ollama, LM Studio, vLLM, llama.cpp).
- **Hybrid retrieval.** Dense search (FAISS) plus keyword search (BM25), merged with reciprocal rank fusion, plus an optional cross-encoder reranker.
- **Optional web search.** Fill in fields the paper doesn't report. These values are marked `(web)` and link to their source page.
- **Export.** Download a CSV (with references) or an Excel workbook with a `Table` and a `References` sheet.
- **Command-line interface.** Run the same pipeline without the web UI.
- **Light and dark themes.**

## How it works

```
PDF ──► parse into section-aware chunks (with page numbers)
    ──► embed chunks, build a FAISS index per paper
    ──► for each field: dense + BM25 search ──► rank fusion ──► rerank
    ──► send the selected excerpts to the model (schema-constrained JSON)
    ──► verify every quote against the source text
    ──► table with values, pages, sections and quotes
```

1. **Read.** `pymupdf4llm` converts each PDF to markdown. Text is split into chunks of about 1,400 characters, tagged with section and page. Reference lists are skipped.
2. **Retrieve.** For each field, the field name plus its hint is the query. The top passages are collected per paper and put back in reading order.
3. **Extract.** The model returns, for each field, a value, a short verbatim quote and a page. It is told to answer `not reported` rather than guess.
4. **Verify.** Each quote is searched for in the retrieved text. On a match, the page and section are taken from the matching chunk itself, not from the model. Quotes the model shortened with "..." are accepted only if every fragment appears verbatim.

## Requirements

- Python 3.10 or newer
- An API key for your chosen provider, or a local OpenAI-compatible server
- Enough disk space and RAM for two small models, which are downloaded from Hugging Face on first use:
  - `BAAI/bge-small-en-v1.5` (embeddings)
  - `BAAI/bge-reranker-base` (reranker, optional)

## Installation

```bash
# 1. Get the project and enter its folder
cd Paper_Extracter

# 2. (Recommended) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```
### Recomendation
For large number of files clone the repository and either use CLI or App with local host.
Using Local Host app easily fetches the local models that are running.

### API keys

Enter your key in the app's sidebar, or leave it empty and set an environment variable. The app reads a `.env` file in the project folder (or any parent folder).

```env
GEMINI_API_KEY=your-key-here        # or GOOGLE_API_KEY
OPENAI_API_KEY=your-key-here
ANTHROPIC_API_KEY=your-key-here
```

Optional defaults for the command line and for the app's starting model:

```env
LLM_PROVIDER=gemini                  # gemini | openai | anthropic
LLM_MODEL=gemini-3.5-flash
LLM_BASE_URL=http://localhost:11434/v1   # for local servers
```

> Never commit your `.env` file or paste API keys into the code.

## Usage: web app

```bash
streamlit run streamlit_app.py
```

Then:

1. **Upload** one or more PDFs.
2. **Choose fields.** Edit the list, or import a file. Imported fields replace the current list.
3. **Run.** Pick a provider and model in the sidebar, then click **Extract data**.
4. **Check the results.** Use the **Table** tab for the overview and the **References** tab for sections and quotes. Download as CSV or Excel.

### Importing fields from a file

Field names can be across the first row or down the first column, with optional hints next to them. A header cell such as `Field` or `Name` is ignored.

| Field            | Hint                                   |
| ---------------- | -------------------------------------- |
| Study design     | RCT, cohort, simulation                |
| Sample size      | Number of participants or samples      |
| Primary outcome  |                                        |

### Using a local model

Choose **Local** as the provider and enter the server URL:

| Server    | URL                        |
| --------- | -------------------------- |
| Ollama    | `http://localhost:11434/v1` |
| LM Studio | `http://localhost:1234/v1`  |
| vLLM      | `http://localhost:8000/v1`  |

Available models are listed automatically. You can also type a model name. If a small model struggles with structured output, turn off **Ask for JSON-schema output** under *Advanced options*; the app then asks for JSON in the prompt instead. Web search is not available with local servers.

### Sidebar settings

| Setting | What it does |
| --- | --- |
| Provider / Model name | Which model reads the excerpts. Choose *Custom...* to enter any model ID. |
| API key | Leave empty to use the environment variable. |
| Use reranker | Slower, but picks better passages. |
| Chunks retrieved per field | How many passages are kept for each field (2–10). |
| Papers processed in parallel | Lower this if you hit rate limits (1–6). |

## Usage: command line

The command line uses the provider and model from your environment or `.env` (see above), and stores its index in `./data` by default.

```bash
# Index a folder of PDFs
python cli.py ingest ./papers

# Extract fields (from a JSON file, or you will be prompted)
python cli.py extract --fields-file fields.example.json
# -> results.csv and results.xlsx

# Ask a free-form question across the indexed papers
python cli.py ask "What dose was used?"
```

Useful flags: `--data-dir DIR`, `--no-rerank`, and for `extract`, `--paper PAPER_ID` (repeatable) to limit which papers are processed.

A fields file is a JSON object mapping each field name to a hint:

```json
{
  "Study design": "RCT, cohort, case-control, simulation...",
  "Sample size": "Number of participants or samples",
  "Primary outcome": "",
  "Key results": "Main quantitative findings with effect sizes and p-values"
}
```

## Output

**Table** (one row per paper): each cell reads `value [p.N]`, followed by `(unverified)` if the quote could not be matched, or `(web)` if the value came from a web search.

**References** (one row per paper and field):

| Column | Meaning |
| --- | --- |
| Paper | Source file name |
| Field | Field name |
| Value | Extracted value, or `not reported` |
| Source | `Paper` or `Web` |
| Page | Page number of the evidence |
| Section | Section the quote was found in |
| Evidence (quote) | Verbatim supporting quote |
| Source URL | Link for web-sourced values |
| Quote verified | `True`, `False`, or `n/a (web)` |

## Project structure

```
streamlit_app/
├── streamlit_app.py        # Streamlit web app (UI and theme)
├── cli.py                  # Command-line interface
├── requirements.txt
├── fields.example.json     # Example fields file
├── favicon.png
├── .streamlit/config.toml  # Streamlit theme and server settings
├── rag/
│   ├── config.py           # Settings and model choices
│   ├── pipeline.py         # Ingest, index and extract orchestration
│   ├── parsing.py          # PDF -> section-aware chunks with page numbers
│   ├── embeddings.py       # Sentence-transformer embeddings
│   ├── vector_store.py     # One FAISS index per paper
│   ├── keyword_search.py   # BM25 keyword search
│   ├── retriever.py        # Hybrid search, rank fusion, reranking
│   ├── reranker.py         # Cross-encoder reranker
│   ├── extractor.py        # Prompting, extraction and quote verification
│   ├── schemas.py          # Per-run schema built from your fields
│   ├── llm.py              # Gemini, OpenAI-compatible and Anthropic clients
│   └── tables.py           # Result tables and Excel export
└── tests/
    └── smoke_test.py       # Offline self-test
```

## Tests

The smoke test runs real PDF parsing, FAISS, BM25, rank fusion, quote verification and table building. It uses fake embedding, reranking and language models, so it needs no API key and downloads no models.

```bash
python tests/smoke_test.py
```

## Privacy

- PDFs are saved on the machine running the app, in a temporary folder created for your session.
- Only the excerpts relevant to your fields are sent to the model provider, not whole papers.
- With web search on, the paper's opening text and your field names may be used in search queries.
- With a local model, nothing leaves your machine, except the model downloads from Hugging Face on first run.

## Limitations

- **Scanned PDFs** without a text layer are not supported. Run OCR first. The app reports "No readable text found".
- **Quote verification** confirms that a quote appears in the paper. It does not confirm that the value is correct, so spot-check important values.
- **Web values** come from search results, not the paper, so verify them independently.
- Large batches can take several minutes, and free-tier API limits may require fewer parallel papers.

## Troubleshooting

| Problem | What to try |
| --- | --- |
| "Enter an API key" | Type a key in the sidebar or set the matching environment variable. |
| Rate-limit or 429 errors | Lower **Papers processed in parallel**. Transient errors are retried automatically. |
| "No readable text found" | The PDF is probably scanned. Run OCR and upload it again. |
| Local server shows no models | Check that the server is running and the URL ends in `/v1`. You can still type a model name. |
| Slow first run | The embedding and reranker models are being downloaded. Later runs are faster. |
| Many `(unverified)` values | Try a stronger model, raise **Chunks retrieved per field**, or enable the reranker. |
