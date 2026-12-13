"""Local document search: chunk project documents, embed with an Ollama embedding model, cosine search."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from openscan2bim.config import get_settings
from openscan2bim.workspace import Project

CHUNK = 900
OVERLAP = 150


def _read_text(path: Path) -> list[tuple[str, str]]:
    """[(location, text)] for a document."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader

        return [(f"p.{i + 1}", page.extract_text() or "") for i, page in enumerate(PdfReader(str(path)).pages)]
    if ext == ".docx":
        import docx

        doc = docx.Document(str(path))
        text = "\n".join(p.text for p in doc.paragraphs)
        for table in doc.tables:
            for row in table.rows:
                text += "\n" + " | ".join(c.text for c in row.cells)
        return [("", text)]
    return [("", path.read_text(encoding="utf-8", errors="ignore"))]


def _chunks(text: str) -> list[str]:
    text = " ".join(text.split())
    out, i = [], 0
    while i < len(text):
        end = min(len(text), i + CHUNK)
        if end < len(text):  # break at a sentence end when possible
            cut = text.rfind(". ", i + CHUNK // 2, end)
            end = cut + 1 if cut > 0 else end
        out.append(text[i:end].strip())
        i = max(end - OVERLAP, i + 1) if end < len(text) else end
    return [c for c in out if len(c) > 40]


def _embed(texts: list[str]) -> np.ndarray:
    import ollama

    s = get_settings()
    client = ollama.Client(host=s.llm.host)
    vecs = []
    for i in range(0, len(texts), 32):
        vecs.extend(client.embed(model=s.embedding_model, input=texts[i:i + 32]).embeddings)
    v = np.asarray(vecs, dtype=np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def index_documents(project: Project) -> dict:
    docs = [i for i in project.inputs if i["kind"] == "document"]
    chunks, meta = [], []
    for d in docs:
        for loc, text in _read_text(Path(d["path"])):
            for c in _chunks(text):
                chunks.append(c)
                meta.append({"doc": d["name"], "loc": loc})
    if not chunks:
        return {"chunks": 0}
    vecs = _embed(chunks)
    np.save(project.dir / "rag_vectors.npy", vecs)
    (project.dir / "rag_chunks.json").write_text(json.dumps({"chunks": chunks, "meta": meta,
                                                             "docs": [d["path"] for d in docs]}), encoding="utf-8")
    return {"chunks": len(chunks), "documents": len(docs)}


def search(project: Project, query: str, k: int = 5) -> list[dict]:
    store = project.dir / "rag_chunks.json"
    current = [i["path"] for i in project.inputs if i["kind"] == "document"]
    if not current:
        return []
    if not store.exists() or json.loads(store.read_text(encoding="utf-8")).get("docs") != current:
        index_documents(project)
    data = json.loads(store.read_text(encoding="utf-8"))
    vecs = np.load(project.dir / "rag_vectors.npy")
    q = _embed([query])[0]
    scores = vecs @ q
    top = np.argsort(-scores)[:k]
    return [{"source": data["meta"][i]["doc"] + (f" {data['meta'][i]['loc']}" if data["meta"][i]["loc"] else ""),
             "score": round(float(scores[i]), 3), "text": data["chunks"][i]} for i in top]
