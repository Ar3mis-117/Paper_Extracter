# Paper data extractor

Upload scientific PDFs, name the fields you want, and get one table. Every value comes with its page,
section and an evidence quote. Quotes are checked against the source text, and any that can't be
matched are flagged `(unverified)`.



## Two versions

| | Web app (`public/` + `api/`) | Streamlit app (`streamlit_app/`) |
|---|---|---|
| Hosting | Vercel (static page + FastAPI function) | Streamlit Community Cloud or local |
| PDF parsing and retrieval | In the browser (pdf.js + BM25) | On the server (pymupdf4llm, FAISS, BM25, reranker) |
| PDFs uploaded to a server | No | Yes |
| LLM providers | Gemini, OpenAI, Anthropic, local, or a hosted option | Gemini, OpenAI-compatible, Anthropic |

## Web app

**Privacy:** PDFs are read in your browser and never uploaded. Only short, relevant excerpts are sent to
the model. With your own API key they go straight to the provider. The hosted option (no key needed)
relays them through a small FastAPI proxy that stores nothing. Keys stay in the browser tab.

**How it works**

1. pdf.js extracts text per page and splits it into overlapping chunks.
2. BM25 picks the most relevant chunks for each field.
3. The model returns JSON with value, page, section and a verbatim quote.
4. The quote is searched for in the retrieved text to mark each value verified or not.
5. Results export to CSV or Excel (with a References sheet).

**Hosted option protections** (`api/index.py`): model allowlist, prompt size cap, per-IP hourly limit,
global daily limit, optional origin check, and no upstream error bodies returned to the client.

## Streamlit app

```
cd streamlit_app
pip install -r requirements.txt
export GEMINI_API_KEY=your_key      # PowerShell: $env:GEMINI_API_KEY="your_key"
streamlit run streamlit_app.py
```

The first run downloads two Hugging Face models (`BAAI/bge-small-en-v1.5`, `BAAI/bge-reranker-base`).
Pipeline: section-aware parsing, FAISS dense search plus BM25, reciprocal rank fusion, cross-encoder
reranking, schema-constrained extraction, quote verification. Tunable settings live in
`streamlit_app/rag/config.py`. A command-line interface is available via `python cli.py --help`.

## Project structure

```
.
├── public/index.html        # web app
├── api/index.py             # FastAPI hosted-LLM proxy
├── vercel.json
├── requirements.txt         # Vercel deps only (fastapi, httpx)
├── .env.example
└── streamlit_app/           # server-side RAG version
    ├── streamlit_app.py
    ├── cli.py
    ├── rag/
    ├── tests/
    └── requirements.txt
```

## Limitations

- Scanned PDFs are not supported. Run OCR first.
- Extracted values can be wrong. Check anything marked `(unverified)` by hand.
- The hosted option is rate limited to protect the shared key.