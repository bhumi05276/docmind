"""Core RAG pipeline: load -> chunk -> embed -> retrieve -> answer."""
import os
from pathlib import Path

import faiss
import numpy as np
from transformers import pipeline
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "all-MiniLM-L6-v2"
# Small model that runs locally on CPU. For better answers (slower, ~3 GB) set LLM_MODEL=Qwen/Qwen2.5-1.5B-Instruct
LLM_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")

_embedder = None
_generator = None


def generator():
    global _generator
    if _generator is None:
        _generator = pipeline("text-generation", model=LLM_MODEL)
    return _generator


def embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def load_documents(folder):
    """Return a list of (filename, text) for .txt, .md and .pdf files."""
    docs = []
    for path in sorted(Path(folder).glob("*")):
        if path.suffix.lower() in {".txt", ".md"}:
            docs.append((path.name, path.read_text(encoding="utf-8", errors="ignore")))
        elif path.suffix.lower() == ".pdf":
            pages = [p.extract_text() or "" for p in PdfReader(path).pages]
            docs.append((path.name, "\n".join(pages)))
    return docs


def chunk_text(text, size=250, overlap=50):
    """Split text into overlapping word-based chunks."""
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words), 1), step) if words[i:i + size]]


class RagIndex:
    def __init__(self, folder, chunk_size=250, overlap=50):
        self.chunks = []  # list of {"source": str, "text": str}
        for name, text in load_documents(folder):
            for c in chunk_text(text, chunk_size, overlap):
                self.chunks.append({"source": name, "text": c})
        if not self.chunks:
            raise ValueError(f"No documents found in {folder}")
        vectors = embedder().encode([c["text"] for c in self.chunks], normalize_embeddings=True)
        self.index = faiss.IndexFlatIP(vectors.shape[1])  # cosine similarity
        self.index.add(np.asarray(vectors, dtype="float32"))

    def retrieve(self, question, k=4):
        q = embedder().encode([question], normalize_embeddings=True)
        scores, ids = self.index.search(np.asarray(q, dtype="float32"), k)
        return [{**self.chunks[i], "score": float(s)} for s, i in zip(scores[0], ids[0]) if i != -1]

    def answer(self, question, k=4):
        hits = self.retrieve(question, k)
        context = "\n\n".join(f"[{n+1}] ({h['source']})\n{h['text']}" for n, h in enumerate(hits))
        prompt = (
            "Answer the question using ONLY the context below. Cite sources like [1], [2]. "
            "If the answer is not in the context, say you don't know.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}"
        )
        messages = [{"role": "user", "content": prompt}]
        out = generator()(messages, max_new_tokens=300, do_sample=False, return_full_text=False)
        text = out[0]["generated_text"]
        if isinstance(text, list):  # some versions return the chat message list
            text = text[-1]["content"]
        return text.strip(), hits
