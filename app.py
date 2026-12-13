"""
Streamlit app: upload papers -> choose fields -> table with page references and evidence quotes.
Run:  streamlit run streamlit_app.py
"""
import html
import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from rag import PaperPipeline, Settings, build_tables, normalize_fields, to_excel_bytes
from rag.config import MODEL_CHOICES

ICON = Path(__file__).with_name("favicon.png")
st.set_page_config(page_title="Paper data extractor", page_icon=str(ICON), layout="wide")


@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedder(name: str):
    from rag.embeddings import Embedder
    return Embedder(name)


@st.cache_resource(show_spinner="Loading reranker model...")
def load_reranker(name: str):
    from rag.reranker import Reranker
    return Reranker(name)


@st.cache_data(ttl=30, show_spinner=False)
def list_local_models(base_url: str) -> list[str]:
    import requests
    try:
        r = requests.get(base_url.rstrip("/") + "/models", timeout=3)
        return sorted(m["id"] for m in r.json()["data"])
    except Exception:
        return []


# ------------------------------------------------------------------ theme
LIGHT = dict(bg="#FAFAFA", card="#FFFFFF", side="#F5D061", ink="#111111", line="#111111",
             accent="#2B59C3", red="#D93829", s2="#6E8C76", s3="#FF9ACB")
DARK = dict(bg="#10131A", card="#1A202B", side="#2A2412", ink="#F4F4F5", line="#8A93A6",
            accent="#4C7BEA", red="#FF7A6B", s2="#3F5C48", s3="#8E3D66")

FONTS = "@import url('https://fonts.googleapis.com/css2?family=Bowlby+One&family=Space+Grotesk:wght@400;500;700&display=swap');"
CSS = """
.stApp p,.stApp li,.stApp label,.stApp input,.stApp button,.stApp td,.stApp th{font-family:'Space Grotesk',sans-serif}
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.big{font-family:'Bowlby One',Impact,sans-serif!important;text-transform:uppercase;font-weight:400}
.stApp button p,.stApp [role="tab"] p,[data-testid="stRadio"] label p{font-family:'Bowlby One',Impact,sans-serif;text-transform:uppercase}
.stApp button{border-radius:99px!important;box-shadow:4px 4px 0 var(--line);transition:transform .12s}
.stApp button:hover:not(:disabled){transform:translate(-2px,-2px)}
[data-testid="stSidebar"]{border-right:4px solid var(--line)!important}
[data-testid="stRadio"] [role="radiogroup"]{justify-content:flex-end;gap:.7rem;flex-wrap:wrap}
[data-testid="stRadio"] [role="radiogroup"] label{border:3px solid var(--line);border-radius:99px;padding:.3rem 1.1rem;background:var(--card)}
[data-testid="stRadio"] [role="radiogroup"] label>div:first-child{display:none}
[data-testid="stRadio"] label:has(input:checked){background:var(--accent);box-shadow:4px 4px 0 var(--line)}
[data-testid="stRadio"] label:has(input:checked) p{color:#fff!important}
.stApp [role="tab"]{border:3px solid var(--line);border-radius:99px;padding:.2rem 1.1rem;background:var(--card);margin-right:.5rem}
.stApp [role="tab"][aria-selected="true"]{background:var(--accent)}
.stApp [role="tab"][aria-selected="true"] *{color:#fff!important}
.big{font-size:clamp(2.2rem,6vw,5rem);line-height:1;margin:.5rem 0}
.hero{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:20px;animation:up .7s ease both}
.mascot{width:min(240px,60vw);margin:auto;animation:floaty 5s ease-in-out infinite;filter:drop-shadow(6px 6px 0 #0004)}
.pup{animation:look 4s ease-in-out infinite}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:1.2rem;margin:1rem 0 1.5rem}
.pastel{border:3px solid var(--line);border-radius:18px;box-shadow:6px 6px 0 var(--line);padding:1rem 1.2rem;animation:up .6s ease both}
.stApp .pastel,.stApp .pastel *{color:#111!important}
.pastel b{display:block;font-family:'Bowlby One',Impact,sans-serif;font-weight:400;font-size:1.3rem;text-transform:uppercase}
.pastel:nth-child(1){background:#F5D061}.pastel:nth-child(2){background:#9DBBA5}.pastel:nth-child(3){background:#B9A2FF}.pastel:nth-child(4){background:#FF9ACB}
.shim{height:16px;border:3px solid var(--line);border-radius:10px;overflow:hidden;background:var(--card)}
.shim i{display:block;height:100%;width:40%;background:var(--accent);animation:slide 1.3s ease-in-out infinite}
@keyframes up{from{opacity:0;transform:translateY(16px)}}
@keyframes floaty{50%{transform:translateY(-14px) rotate(4deg)}}
@keyframes look{30%{transform:translate(4px,3px)}65%{transform:translate(-4px,3px)}}
@keyframes slide{from{transform:translateX(-100%)}to{transform:translateX(250%)}}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
.stApp,[data-testid="stHeader"]{background:var(--bg);color:var(--ink)}
[data-testid="stSidebar"]{background:var(--side);border-right:3px solid var(--line)}
.stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp li,.stApp label,.stApp summary,.stApp small,
[data-testid="stSidebar"] *,[data-testid="stWidgetLabel"] *,[data-testid="stHeader"] *{color:var(--ink)}
.stApp input,.stApp [data-baseweb="select"]>div,.stApp [data-baseweb="input"],.stApp [data-baseweb="base-input"],
[data-testid="stFileUploaderDropzone"],[data-baseweb="popover"] ul,[role="listbox"],[role="option"]
{background:var(--card)!important;color:var(--ink)!important}
[data-testid="stFileUploaderFile"] *,[data-testid="stFileUploaderDropzone"] *,[role="option"] *{color:var(--ink)!important}
[data-testid="stVerticalBlockBorderWrapper"],[class*="st-key-card"]{background:var(--card);border:2px solid var(--line)!important;border-radius:18px;box-shadow:4px 4px 0 var(--line)}
[data-testid="stExpander"] details{background:var(--card);border:2px solid var(--line);border-radius:12px}
.stApp button[kind^="secondary"]{background:var(--card);border:2px solid var(--line);border-radius:99px}
.stApp button[kind^="primary"]{background:var(--accent);border:2px solid var(--line);border-radius:99px}
.stApp button[kind^="primary"] *{color:#fff!important}
.stApp button:disabled{opacity:.5}
.step{display:inline-grid;place-items:center;width:40px;height:40px;margin-right:10px;border:2px solid var(--line);border-radius:50%}
.tbl{overflow-x:auto;border:2px solid var(--line);border-radius:var(--r);background:var(--card)}
.tbl table{width:100%;border-collapse:separate;border-spacing:0;background:var(--card)}
.tbl th,.tbl td{border-right:1px solid var(--line);border-bottom:1px solid var(--line);padding:10px 12px;text-align:left;vertical-align:top;color:var(--ink)}
.tbl th:last-child,.tbl td:last-child{border-right:0}
.tbl tr:last-child td{border-bottom:0}
.tbl th{background:var(--side)}
.tbl a{color:var(--ink);text-decoration:underline;overflow-wrap:anywhere}
.bad{color:var(--red);font-weight:700}
/* ---- polish: one radius everywhere, inputs + dropdowns that match the cards ---- */
:root{--r:16px}
[class*="st-key-card"]{padding:1.25rem 1.5rem}
.stApp hr{border:0;border-top:2px dashed var(--line);opacity:.3;margin:.8rem 0}
.stApp [data-baseweb="input"],.stApp [data-baseweb="textarea"],.stApp [data-baseweb="select"]>div{border:2px solid var(--line)!important;border-radius:var(--r)!important;overflow:hidden;transition:box-shadow .12s,border-color .12s}
.stApp [data-baseweb="base-input"],.stApp input,.stApp textarea{border:0!important;border-radius:var(--r)!important}
.stApp [data-baseweb="input"]:hover,.stApp [data-baseweb="select"]>div:hover{box-shadow:3px 3px 0 var(--line)}
.stApp [data-baseweb="input"]:focus-within,.stApp [data-baseweb="select"]>div:focus-within{border-color:var(--accent)!important;box-shadow:3px 3px 0 var(--accent)}
.stApp [data-baseweb="input"] button{box-shadow:none!important;border:0!important;background:transparent!important;transform:none!important}
.stApp [data-baseweb="select"] *{font-family:'Space Grotesk',sans-serif;font-weight:500;cursor:pointer}
.stApp [data-baseweb="select"] svg{fill:var(--ink);color:var(--ink)}
[data-baseweb="popover"]>div{border-radius:var(--r)!important;overflow:hidden}
[data-baseweb="popover"]:has([role="listbox"])>div{background:var(--card)!important;border:2px solid var(--line)!important;box-shadow:4px 4px 0 var(--line)!important}
[data-baseweb="popover"] ul{padding:6px!important;border-radius:var(--r)!important}
[data-baseweb="popover"] li[role="option"]{border-radius:10px;margin:2px 0;font-family:'Space Grotesk',sans-serif;font-weight:500}
[data-baseweb="popover"] li[role="option"]:hover{background:var(--side)!important}
[data-baseweb="popover"] li[role="option"][aria-selected="true"]{background:var(--accent)!important}
[data-baseweb="popover"] li[role="option"][aria-selected="true"] *{color:#fff!important}
[data-testid="stFileUploaderDropzone"]{border:2px dashed var(--line)!important;border-radius:var(--r)!important;padding:1.1rem 1.3rem;transition:border-style .12s}
[data-testid="stFileUploaderDropzone"]:hover{border-style:solid!important}
[data-testid="stFileUploaderDropzone"] button{box-shadow:3px 3px 0 var(--line)}
[data-testid="stFileUploaderFile"]{border-radius:12px;padding:.2rem .4rem}
[data-testid="stFileUploaderFile"] button{box-shadow:none!important}
[data-testid="stAlert"],[data-testid="stAlert"]>div{border-radius:var(--r)!important}
[data-testid="stAlert"]{border:2px solid var(--line)}
[data-testid="stExpander"] details,[data-testid="stExpander"] summary{border-radius:var(--r)!important}
[data-testid="stExpander"] details{overflow:hidden}
[data-testid="stCheckbox"]:not(:has(input[role="switch"])) label>span:first-child{border-radius:7px!important;border:2px solid var(--line)!important}
[data-testid="stProgress"] [data-baseweb="progress-bar"] *{border-radius:99px!important}
[data-baseweb="tab-highlight"],[data-baseweb="tab-border"]{display:none}
.stApp [role="tablist"]{gap:.4rem;padding:.2rem 0 .8rem}
.stApp [role="tab"]{margin-right:0}
[data-testid="stCaptionContainer"]{margin-top:.25rem}

:root{--r:16px}

/* arrow, clear (x), "?" help and chip buttons: strip the pill + shadow so they blend in */
.stApp button[aria-label="Open"],.stApp button[aria-label="Clear value"],
.stApp [data-testid="stTooltipIcon"] button,.stApp [data-testid="stFileChipDeleteBtn"] button,
.stApp [data-testid="stTextInputRootElement"] button{
  box-shadow:none!important;border:0!important;background:transparent!important;
  transform:none!important;border-radius:50%!important;min-height:0!important;padding:.2rem!important}
.stApp button[aria-label="Open"] svg,.stApp button[aria-label="Clear value"] svg{
  color:var(--ink)!important;fill:var(--ink)!important;width:18px;height:18px}
.stApp [data-testid="stTooltipIcon"] svg{color:var(--ink)!important;fill:var(--ink)!important;opacity:.7}

/* dropdown box + menu */
.stApp [data-testid="stSelectbox"] div:has(>button[aria-label="Open"]){
  background:var(--card)!important;border:2px solid var(--line)!important;
  border-radius:var(--r)!important;box-shadow:3px 3px 0 var(--line)}
.stApp [data-testid="stSelectbox"] div:has(>button[aria-label="Open"]):focus-within{
  border-color:var(--accent)!important;box-shadow:3px 3px 0 var(--accent)}
[data-testid="stSelectboxVirtualDropdown"]{
  background:var(--card)!important;border:2px solid var(--line)!important;border-radius:var(--r)!important;
  box-shadow:4px 4px 0 var(--line)!important;overflow:hidden;padding:6px;margin-top:6px}
[data-testid="stSelectboxVirtualDropdown"] [role="option"]{border-radius:10px;margin:2px 0}
[data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover{background:var(--side)!important}

/* text inputs: rounded, bordered; field + hint boxes in step 2 pop out */
.stApp [data-testid="stTextInputRootElement"]{
  background:var(--card)!important;border:2px solid var(--line)!important;border-radius:var(--r)!important;
  transition:transform .12s,box-shadow .12s}
.stApp [data-testid="stTextInputRootElement"] input{background:transparent!important;border:0!important}
.stApp [data-testid="stTextInputRootElement"]:focus-within{border-color:var(--accent)!important}
.stApp .st-key-card_fields [data-testid="stTextInputRootElement"]{box-shadow:4px 4px 0 var(--line)}
.stApp .st-key-card_fields [data-testid="stTextInputRootElement"]:focus-within{
  transform:translate(-1px,-1px);box-shadow:5px 5px 0 var(--accent)}

/* uploaded paper / CSV chips: rounded, icon in a small tile */
[data-testid="stFileChip"]{border-radius:12px!important}
[data-testid="stFileChip"]>div:first-child{
  flex:none;width:36px;height:36px;display:grid;place-items:center;
  background:var(--side);border:2px solid var(--line);border-radius:12px}
[data-testid="stFileChip"]>div:first-child svg{color:var(--ink)!important;fill:var(--ink)!important}
"""

# ------------------------------------------------------------------ state
ss = st.session_state
if "data_dir" not in ss:  # private temp folder per browser session
    ss.data_dir = tempfile.mkdtemp(prefix="paper_extractor_")
    ss.rows, ss.next_id, ss.upload_n, ss.imported = [], 0, 0, None


def set_fields(pairs):
    ss.rows = []
    for name, hint in pairs:
        add_field(name, hint)


def add_field(name="", hint=""):
    i = ss.next_id
    ss.next_id += 1
    ss[f"f{i}"], ss[f"h{i}"] = name, hint
    ss.rows.append(i)


if ss.next_id == 0:
    set_fields([("Study design", "e.g. RCT, cohort, simulation"),
                ("Sample size", "Number of participants or samples"),
                ("Primary outcome", ""),
                ("Key results", "Main quantitative findings with effect sizes, p-values")])


def pairs_from_grid(grid):
    """Field names go across the first row or down the first column; which one is detected automatically."""
    grid = [[str(c).strip() for c in r] for r in grid]
    grid = [r for r in grid if any(r)]
    if not grid:
        return []
    n, cols = len(grid), max(len(r) for r in grid)
    row = (n <= 2 and cols > n) or (cols > 2 and n <= cols)
    if row:
        hints = grid[1] if n > 1 else []
        pairs = [(v, hints[i] if i < len(hints) else "") for i, v in enumerate(grid[0])]
    else:
        pairs = [(r[0], r[1] if len(r) > 1 else "") for r in grid]
    heads = {"field", "fields", "name", "names", "field name", "field names", "variable", "variables", "column", "columns"}
    if pairs and pairs[0][0].lower() in heads:
        pairs = pairs[1:]
    seen, out = set(), []
    for name, hint in pairs:
        if name and name.lower() not in seen:
            seen.add(name.lower())
            out.append((name, hint))
    return out


def read_grid(file):
    if file.name.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(file, header=None, dtype=str)
    else:
        import csv
        import io
        text = file.getvalue().decode("utf-8-sig")
        sep = "\t" if file.name.lower().endswith(".tsv") or "\t" in text else ","
        return list(csv.reader(io.StringIO(text), delimiter=sep))
    return df.fillna("").values.tolist()


def step(n, title, colour):
    st.markdown(f'<h3><span class="step" style="background:var({colour})">{n}</span>{title}</h3>',
                unsafe_allow_html=True)


def html_table(df):
    def cell(col, v):
        if col == "Quote verified" and isinstance(v, bool):
            return "✓" if v else '<span class="bad">✗</span>'
        text = "" if pd.isna(v) else html.escape(str(v))
        text = " ".join(text.split()).replace("$", "&#36;")  # keep Markdown from reading cells
        if col == "Source URL" and text.lower().startswith(("http://", "https://")):
            return f'<a href="{text}" target="_blank" rel="noopener noreferrer">{text}</a>'
        return text
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{cell(c, v)}</td>" for c, v in zip(df.columns, row)) + "</tr>"
                   for row in df.itertuples(index=False, name=None))
    st.markdown(f'<div class="tbl"><table><tr>{head}</tr>{body}</table></div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ sidebar
base = Settings()
with st.sidebar:
    st.header("Settings")
    dark = st.toggle("Dark mode", key="dark")

    st.subheader("Model")
    PROVIDER_LABELS = {"openai": "OpenAI", "anthropic": "Anthropic", "gemini": "Gemini", "local": "Local"}
    provider = st.selectbox("Provider", list(MODEL_CHOICES),
                            format_func=lambda p: PROVIDER_LABELS.get(p, p.capitalize()))
    local = provider == "Local"
    api_key = "" if local else st.text_input("API key", type="password",
                                             help="Empty = use the environment variable.")
    base_url = None
    if local:
        base_url = st.text_input("Server URL", value=base.llm_base_url or "http://localhost:11434/v1",
                                 help="Ollama: :11434/v1 · LM Studio: :1234/v1 · vLLM: :8000/v1")
        options = list_local_models(base_url)
        if not options:
            st.caption("No models found at this URL. Is the server running? You can still type a name.")
    else:
        options = MODEL_CHOICES[provider]
    CUSTOM = "Custom..."
    default = options.index(base.llm_model) if base.llm_model in options else 0
    choice = st.selectbox("Model name", options + [CUSTOM], index=default)
    llm_model = st.text_input("Custom model ID") if choice == CUSTOM else choice

    with st.expander("Advanced options"):
        native = st.checkbox("Ask for JSON-schema output (OpenAI/Gemini/local)", value=not local,
                             key=f"native_{local}")
        use_reranker = st.checkbox("Use reranker (slower, more accurate)", value=True)
        top_k = st.slider("Chunks retrieved per field", 2, 10, base.top_k_per_field)
        workers = st.slider("Papers processed in parallel", 1, 6, base.max_workers,
                            help="Lower this if you hit rate limits.")
    with st.expander("Privacy"):
        st.write("PDFs are uploaded to the machine running this app and stored in a temporary folder for your "
                 "session. Only relevant excerpts are sent to the model provider. With web search on, the paper’s "
                 "opening text and your field names may be used in search queries.")
    with st.expander("How references work"):
        st.write("Each cell shows the value and its page. The References tab lists the exact quote and section. "
                 "(unverified) means the quote was not found verbatim, so check it by hand. "
                 "(web) means the value came from a web search.")

palette = DARK if dark else LIGHT
st.markdown("<style>" + FONTS + ":root{" + ";".join(f"--{k}:{v}" for k, v in palette.items()) +
            f";color-scheme:{'dark' if dark else 'light'}}}" + CSS + "</style>", unsafe_allow_html=True)

# ------------------------------------------------------------------ pages
MASCOT = ('<svg class="mascot" viewBox="0 0 220 240" aria-hidden="true" stroke="#111" stroke-width="5" '
          'stroke-linejoin="round" stroke-linecap="round"><path d="M80 190L74 224M130 190L138 224M45 125L18 150M165 125L192 100" fill="none"/>'
          '<path d="M45 20H130L165 55V195H45Z" fill="#fff"/><path d="M130 20V55H165Z" fill="#C9C1F3"/>'
          '<circle cx="82" cy="88" r="18" fill="#fff"/><circle cx="127" cy="88" r="18" fill="#fff"/>'
          '<g class="pup" fill="#111" stroke="none"><circle cx="84" cy="91" r="8"/><circle cx="129" cy="91" r="8"/></g>'
          '<path d="M82 118Q105 142 128 118Z" fill="#F2A07B"/><path d="M70 154H140M70 175H120" fill="none"/>'
          '<path d="M182 108L198 60L216 66L200 114Z" fill="#F5D061"/></svg>')


def cards(items):
    st.markdown('<div class="grid">' + "".join(f'<div class="pastel"><b>{h}</b>{s}</div>' for h, s in items) +
                "</div>", unsafe_allow_html=True)


def go_extract():
    ss.page = "Extract"


logo, nav = st.columns([1, 2], vertical_alignment="center")
logo.markdown("### Paper extractor")
page = nav.radio("Page", ["Home", "Extract"], horizontal=True, key="page",
                 label_visibility="collapsed")

if page == "Home":
    st.markdown('<div class="hero"><div><div class="big">Scientific <span style="color:var(--accent)">paper</span>'
                '<br>data <span style="color:var(--red)">extractor</span></div>'
                '<p>Upload papers, choose what to extract, get a table where every value points back to its source.</p>'
                '</div>' + MASCOT + "</div>", unsafe_allow_html=True)
    st.button("Drop a paper", type="primary", on_click=go_extract, key="cta_home")
    cards([("1. Upload", "Add one or more PDFs."), ("2. Choose fields", "Type them or import a file."),
           ("3. Extract", "The model reads the relevant passages."), ("4. Check", "Every value has a page and quote.")])
#elif page == "How it works":
#    st.markdown('<div class="big">Every value,<br><span style="color:var(--accent)">traced back</span></div>',
#                unsafe_allow_html=True)
#    cards([("Read", "Each PDF is split into passages with section and page numbers."),
#           ("Retrieve", "Keyword and meaning-based search pick passages for each field."),
#          ("Extract", "Your chosen model returns a value and a quote."),
#           ("Verify", "Quotes are matched against the text. Misses are marked unverified.")])
#    st.button("Drop a paper", type="primary", on_click=go_extract, key="cta_how")
else:
    st.markdown('<div class="big">Drop your <span style="color:var(--accent)">papers</span></div>',
                unsafe_allow_html=True)

if page != "Extract":
    st.markdown("<style>.st-key-extract{display:none}</style>", unsafe_allow_html=True)

with st.container(key="extract"):
    # ------------------------------------------------------------------ 1. upload
    with st.container(key="card_upload"):
        step(1, "Upload scientific papers (PDF)", "--side")
        files = st.file_uploader("PDF files", type="pdf", accept_multiple_files=True, key=f"files_{ss.upload_n}")
        if files:
            st.caption(f"📎 {len(files)} paper(s) attached")
            if len(files) > 1 and st.button("Remove all"):
                ss.upload_n += 1
                st.rerun()

    # ------------------------------------------------------------------ 2. fields
    with st.container(key="card_fields"):
        step(2, "Fields to extract", "--s2")
        a, b, _ = st.columns([5, 6, 1])
        a.markdown("**Field**")
        b.markdown("**Hint (optional)**")
        for i in list(ss.rows):
            a, b, c = st.columns([5, 6, 1])
            a.text_input("Field name", key=f"f{i}", label_visibility="collapsed")
            b.text_input("Hint", key=f"h{i}", label_visibility="collapsed")
            c.button("✕", key=f"x{i}", help="Remove field", on_click=ss.rows.remove, args=(i,))
        st.button("+ Add field", on_click=add_field)

        st.divider()
        st.markdown("**Import fields from a file**")
        ffile = st.file_uploader("CSV, TSV or Excel", type=["csv", "tsv", "txt", "xlsx", "xls"])
        st.caption("Field names go across the first row or down the first column, with optional hints next to them. "
                   "Imported fields replace the list above.")
        if ffile and ss.imported != ffile.file_id:
            ss.imported = ffile.file_id
            try:
                pairs = pairs_from_grid(read_grid(ffile))
                if not pairs:
                    raise ValueError("No field names found in the first row or column.")
                set_fields(pairs)
                ss.import_msg = (True, f"Imported {len(pairs)} field(s) from {ffile.name}.")
            except Exception as e:
                ss.import_msg = (False, f"Couldn’t import {ffile.name}: {e}")
            st.rerun()
        if ffile and "import_msg" in ss:
            ok, msg = ss.import_msg
            (st.success if ok else st.error)(msg)

    # ------------------------------------------------------------------ 3. run
    with st.container(key="card_run"):
        step(3, "Run the extraction", "--s3")
        st.write("The passages most relevant to your fields are selected from each PDF. Only those excerpts go to the "
                 "model, which returns every value with its page, section and a source quote. Large batches can take "
                 "a few minutes.")
        web = st.checkbox("Search the web for fields the paper doesn’t report", disabled=local) and not local
        st.caption("Web search isn’t available for local servers." if local else
                   "Values found online are marked “web” and linked to their page.")
        run = st.button("Extract data", type="primary", disabled=not files, width="stretch")
        st.caption(f"Ready: {len(files)} paper(s) will be processed." if files
                   else "Upload at least one PDF in step 1 to enable this button.")

    # --------------------------------------------------------------- extraction
    if run:
        ss.pop("out", None)
        raw = {ss[f"f{i}"].strip(): ss[f"h{i}"].strip() for i in ss.rows if ss[f"f{i}"].strip()}
        fields = normalize_fields(raw)
        env = {"gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"), "openai": ("OPENAI_API_KEY",),
               "anthropic": ("ANTHROPIC_API_KEY",)}
        if not fields:
            st.error("Add at least one field.")
            st.stop()
        if not llm_model.strip():
            st.error("Choose or enter a model.")
            st.stop()
        if not local and not api_key and not any(os.getenv(v) for v in env[provider]):
            st.error("Enter an API key.")
            st.stop()
        settings = Settings(
            data_dir=ss.data_dir, llm_provider="openai" if local else provider,
            llm_model=llm_model.strip(), llm_base_url=base_url, llm_native_schema=native,
            use_reranker=use_reranker, top_k_per_field=top_k, max_workers=workers, web_search=web,
        )
        try:
            pipe = PaperPipeline(settings, api_key=api_key or None, embedder=load_embedder(settings.embed_model),
                                 reranker=load_reranker(settings.rerank_model) if use_reranker else None)
            _ = pipe.llm
        except Exception as e:
            st.error(str(e))
            st.stop()

        names, errors = {}, {}
        with st.spinner("Reading and indexing papers..."):
            for f in files:
                try:
                    names[pipe.add_pdf(f.name, f.getvalue())] = f.name.rsplit(".", 1)[0]
                except Exception as e:
                    errors[f.name] = str(e)
        loader = st.empty()
        loader.markdown('<div class="shim"><i></i></div>', unsafe_allow_html=True)
        bar = st.progress(0.0, text="Extracting...")
        results, ex_errors = pipe.extract(
            list(names), fields,
            on_progress=lambda done, total, pid: bar.progress(done / total, text=f"Extracted {done}/{total} papers"))
        errors.update({names[p]: m for p, m in ex_errors.items()})
        bar.progress(1.0, text="Done")
        loader.empty()
        wide, long = build_tables(results, names, fields)
        ss.out = {"wide": wide, "long": long, "errors": errors}

    # ------------------------------------------------------------------ 4. results
    out = ss.get("out")
    if out:
        for paper, msg in out["errors"].items():
            st.warning(f"{paper}: {msg}")
        if not out["wide"].empty:
            with st.container(key="card_results"):
                step(4, "Results", "--side")
                wide, long = out["wide"], out["long"]
                found = long["Value"].str.strip().str.lower() != "not reported"
                cards([(len(wide), "papers processed"), (len(long) // len(wide), "fields per paper"),
                       (f"{found.sum()}/{len(long)}", "values found"),
                       (sum(v is True for v in long["Quote verified"]), "quotes verified")])
                tab_table, tab_refs = st.tabs(["Table", "References"])
                with tab_table:
                    html_table(wide)
                with tab_refs:
                    html_table(long)
                    bad = sum(v is False for v in long["Quote verified"])
                    if bad:
                        st.warning(f"{bad} value(s) have quotes that could not be matched verbatim. Please check them.")
                c1, c2 = st.columns(2)
                c1.download_button("Download CSV (with references)", long.to_csv(index=False).encode("utf-8-sig"),
                                   "extraction_references.csv", "text/csv", width="stretch")
                c2.download_button("Download Excel (table + references)", to_excel_bytes(wide, long), "extraction.xlsx",
                                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
