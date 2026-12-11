# Paper Data Extractor

Upload scientific PDFs, name the fields you want, and get one table. Each value comes with its page, section and an evidence quote. Quotes that can't be matched to the source text are flagged `(unverified)`.

**Live demo:** https://ar3mis-117.github.io/Paper_Extracter/

## Using the web app

1. Open the live demo.
2. Choose a provider: Gemini, OpenAI, Anthropic or a local server.
3. Enter your API key (not needed for local) and pick a model.
4. Upload your PDFs and list the fields to extract.
5. Run the extraction, then export to CSV or Excel.

For a local server (Ollama, LM Studio, vLLM), allow CORS from `https://ar3mis-117.github.io`.

## How it works

1. pdf.js extracts text page by page and splits it into overlapping chunks.
2. BM25 picks the most relevant chunks for each field.
3. The model returns the value, page, section and a verbatim quote.
4. The quote is checked against the retrieved text.

## Privacy

PDFs are read in your browser and are not uploaded. Only relevant excerpts are sent to the model provider you choose, using your own key.

## Streamlit app

A server-side version with FAISS and BM25 retrieval, rank fusion and cross-encoder reranking.

```bash
cd streamlit_app
pip install -r requirements.txt
export GEMINI_API_KEY=your_key      # PowerShell: $env:GEMINI_API_KEY="your_key"
streamlit run streamlit_app.py
```

The first run downloads two Hugging Face models (`BAAI/bge-small-en-v1.5`, `BAAI/bge-reranker-base`). Settings are in `streamlit_app/rag/config.py`. For the command line, run `python cli.py --help`.

## Project structure

```
.
├── index.html           # web app (served by GitHub Pages)
├── api/index.py         # optional FastAPI proxy (does not run on GitHub Pages)
├── vercel.json          # Vercel config for the proxy
├── requirements.txt     # proxy dependencies
└── streamlit_app/       # server-side RAG version
```

## Deployment

In **Settings → Pages**, select **Deploy from a branch**, then **main** and **/ (root)**.

## Limitations

- Scanned PDFs are not supported. Run OCR first.
- Extracted values can be wrong. Check anything marked `(unverified)` by hand.
