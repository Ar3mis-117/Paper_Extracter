"""Per-paper structured extraction with evidence verification."""
import re
import unicodedata

from pydantic import BaseModel

from .config import Settings
from .retriever import HybridRetriever

SYSTEM = (
    "You extract data from scientific papers. Use ONLY the provided excerpts. "
    "If a field is not stated, set value to 'not reported', evidence to '' and page to null. "
    "Copy numbers and units exactly. Evidence must be a short verbatim quote from the excerpts."
)

WEB_SYSTEM = (
    "You extract data from scientific papers. Use the excerpts first and set source to 'paper'. "
    "Search the web only for fields the excerpts do not report, and only about this specific paper; "
    "set source to 'web', page to null and give the page url. Evidence must be a short verbatim quote. "
    "If a field is found nowhere, set value to 'not reported'."
)


def _norm(s: str) -> str:
    """Normalise text so quote matching ignores case, markdown marks, dashes and whitespace."""
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"[*_#`|]", " ", s)  # markdown marks and table pipes
    s = re.sub(r"[\u2010-\u2015\u2212]", "-", s)
    return re.sub(r"\s+", " ", s).strip()


def format_context(chunks) -> str:
    return "\n\n".join(f"[p.{c.page} | {c.section}]\n{c.text}" for c in chunks)


class PaperExtractor:
    def __init__(self, retriever: HybridRetriever, llm, settings: Settings):
        self.retriever, self.llm, self.s = retriever, llm, settings

    def extract(self, paper_id: str, model: type[BaseModel], fields: dict[str, str]) -> dict:
        # 1. retrieve per field (name + hint is the query), union the results in reading order
        seen, ctx = set(), []
        for name, hint in fields.items():
            for c in self.retriever.search(f"{name.replace('_', ' ')}: {hint}", paper_id):
                if c.id not in seen:
                    seen.add(c.id)
                    ctx.append(c)
        ctx.sort(key=lambda c: c.idx)

        # 2. ask Gemini for schema-constrained JSON
        prompt = f"Paper: {paper_id}\n\n{format_context(ctx)}"
        if self.s.web_search:
            chunks = self.retriever.store.get(paper_id).chunks
            head = chunks[0].text[:800] if chunks else ""
            wanted = "\n".join(f"- {n}: {h}" for n, h in fields.items())
            text = self.llm.generate_web(WEB_SYSTEM, f"{prompt}\n\nSTART OF PAPER:\n{head}\n\nFIELDS:\n{wanted}", model)
        else:
            text = self.llm.generate(SYSTEM, prompt, schema=model)
        result = model.model_validate_json(text).model_dump()

        # 3. verify every quote against the source; on a match, take page/section from the chunk itself
        joined = _norm(" ".join(c.text for c in ctx))
        for item in result.values():
            q = _norm(item["evidence"])
            item["quote_verified"], item["section"] = False, ""
            if item.get("source", "").lower() == "web" and item["value"].strip().lower() != "not reported":
                item.update(source="Web", page=None, quote_verified=None)
                continue
            item.update(source="Paper", url="")
            if not q:
                continue
            hit = next((c for c in ctx if q in _norm(c.text)), None)
            if hit:
                item.update(quote_verified=True, page=hit.page, section=hit.section)
            elif q in joined:  # quote spans two adjacent chunks
                item["quote_verified"] = True
            else:  # models often elide with "..."; every fragment must still appear verbatim
                parts = [p.strip() for p in re.split(r"\.\.\.|\u2026", q) if len(p.strip()) > 8]
                if len(parts) > 1 and all(p in joined for p in parts):
                    first = next((c for c in ctx if parts[0] in _norm(c.text)), None)
                    item["quote_verified"] = True
                    if first:
                        item.update(page=first.page, section=first.section)
        return result
