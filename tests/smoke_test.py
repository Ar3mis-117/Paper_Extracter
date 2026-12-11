"""Offline self-test: real PDF parsing, FAISS, BM25, fusion, verification, tables. No API key or model downloads."""
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag import PaperPipeline, Settings, build_tables, to_excel_bytes  # noqa: E402


def make_pdf(path: Path, n: int):
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    c = canvas.Canvas(str(path), pagesize=A4)
    def page(title, lines):
        c.setFont("Helvetica-Bold", 16); c.drawString(60, 780, title)
        c.setFont("Helvetica", 11); y = 750
        for l in lines:
            c.drawString(60, y, l); y -= 18
        c.showPage()
    page("Introduction", [f"This is study number {n} about widget durability.", "Background text goes here for context and length."] * 3)
    page("Methods", [f"We conducted a randomized controlled trial with {100 * n} participants.",
                     "Participants were randomly assigned to two groups.", "Outcomes were measured at 12 weeks."] * 2)
    page("Results", [f"The primary outcome improved by {n}.5 points (p < 0.01).", "Secondary outcomes were similar between groups."] * 3)
    c.save()


class FakeEmbedder:
    dim = 64
    def _v(self, t):
        v = np.zeros(self.dim, "float32")
        for w in re.findall(r"\w+", t.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1
        return v / (np.linalg.norm(v) or 1)
    def embed_documents(self, texts, batch_size=32):
        return np.stack([self._v(t) for t in texts])
    def embed_query(self, text):
        return self._v(text)[None, :]


class FakeReranker:
    def rerank(self, query, chunks, top_k):
        q = set(re.findall(r"\w+", query.lower()))
        return sorted(chunks, key=lambda c: -len(q & set(re.findall(r"\w+", c.text.lower()))))[:top_k]


class FakeLLM:
    """Reads the excerpts and answers like a model would, including one fabricated quote."""
    def generate(self, system, prompt, schema=None):
        if schema is None:
            return "answer (paper, p.1)"
        m = re.search(r"randomized controlled trial with (\d+) participants", prompt)
        out = {}
        for name in schema.model_fields:
            if name == "sample_size" and m:
                out[name] = {"value": m.group(1), "evidence": f"randomized controlled trial with {m.group(1)} participants", "page": 99}
            elif name == "primary_outcome":
                out[name] = {"value": "improved", "evidence": "this quote was invented by the model", "page": 1}
            else:
                out[name] = {"value": "not reported", "evidence": "", "page": None}
        return json.dumps(out)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for n in (1, 2, 3):
            make_pdf(tmp / f"paper{n}.pdf", n)
        s = Settings(data_dir=str(tmp / "data"), max_workers=2)
        pipe = PaperPipeline(s, embedder=FakeEmbedder(), reranker=FakeReranker(), llm=FakeLLM())
        papers = pipe.add_directory(str(tmp))
        assert len(papers) == 3, papers
        assert pipe.add_pdf("paper1.pdf", (tmp / "paper1.pdf").read_bytes()) in papers  # idempotent re-ingest

        fields = {"Sample size": "participants", "Primary outcome": "", "Funding": ""}
        results, errors = pipe.extract(list(papers), fields)
        assert not errors, errors
        assert len(results) == 3
        wide, long = build_tables(results, papers, {"sample_size": "", "primary_outcome": "", "funding": ""})
        print(wide.to_string()); print(long[["Paper", "Field", "Value", "Page", "Section", "Quote verified"]].to_string())
        ss = long[long.Field == "Sample Size"].reset_index(drop=True)
        assert ss["Quote verified"].all(), "real quotes must verify"
        assert (ss["Page"] == 2).all(), f"page must come from the chunk, not the model: {ss['Page'].tolist()}"
        po = long[long.Field == "Primary Outcome"]
        assert not po["Quote verified"].any(), "fabricated quote must be flagged"
        assert len(to_excel_bytes(wide, long)) > 1000

        # reload from disk (fresh store) and ask
        pipe2 = PaperPipeline(s, embedder=FakeEmbedder(), reranker=None, llm=FakeLLM())
        assert len(pipe2.store.paper_ids()) == 3
        assert pipe2.ask("What was the sample size?")
    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
