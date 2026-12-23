"""LangChain RAG retriever powered by scikit-learn TF-IDF cosine similarity.

Supports:
- Structured FAQ entries from data/knowledge_base.json
- Custom uploaded documents (.txt, .md, .csv, .pdf)
- Zero native vector-DB binary dependencies (runs instantly offline on Windows)
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import ConfigDict, Field

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    SKLEARN_RAG_AVAILABLE = True
except (ImportError, OSError):
    SKLEARN_RAG_AVAILABLE = False

from src.config import KNOWLEDGE_BASE_PATH


def load_knowledge_base(path: Path = KNOWLEDGE_BASE_PATH) -> list[dict[str, Any]]:
    """Load structured FAQ knowledge base entries from JSON."""
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_knowledge_base(entries: list[dict[str, Any]], path: Path = KNOWLEDGE_BASE_PATH) -> None:
    """Persist structured FAQ entries to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2, ensure_ascii=False)


def entries_to_documents(entries: list[dict[str, Any]]) -> list[Document]:
    """Convert FAQ JSON entries into LangChain Document objects."""
    docs: list[Document] = []
    for entry in entries:
        content = (
            f"Title: {entry.get('title', '')}\n"
            f"Question: {entry.get('question', '')}\n"
            f"Answer: {entry.get('answer', '')}\n"
            f"Tags: {', '.join(entry.get('tags', []))}"
        )
        metadata = {
            "id": entry.get("id", ""),
            "intent": entry.get("intent", "general"),
            "title": entry.get("title", "Knowledge Entry"),
            "question": entry.get("question", ""),
            "answer": entry.get("answer", ""),
            "source": f"KB:{entry.get('id', 'faq')}",
            "source_type": "faq",
        }
        docs.append(Document(page_content=content, metadata=metadata))
    return docs


def parse_uploaded_file(filename: str, content_bytes: bytes) -> list[Document]:
    """Parse uploaded .txt, .md, .csv, or .pdf files into chunked LangChain Documents."""
    suffix = Path(filename).suffix.lower()
    raw_text = ""

    if suffix in {".txt", ".md"}:
        raw_text = content_bytes.decode("utf-8", errors="replace")
    elif suffix == ".csv":
        decoded = content_bytes.decode("utf-8", errors="replace")
        reader = csv.DictReader(io.StringIO(decoded))
        rows = []
        for row in reader:
            row_text = " | ".join(f"{k}: {v}" for k, v in row.items() if v)
            if row_text:
                rows.append(row_text)
        raw_text = "\n\n".join(rows)
    elif suffix == ".pdf":
        from pypdf import PdfReader

        pdf = PdfReader(io.BytesIO(content_bytes))
        pages = [page.extract_text() or "" for page in pdf.pages]
        raw_text = "\n\n".join(p.strip() for p in pages if p.strip())
    else:
        raise ValueError(f"Unsupported file format: {suffix}. Use .txt, .md, .csv, or .pdf.")

    if not raw_text.strip():
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(raw_text)
    return [
        Document(
            page_content=chunk,
            metadata={
                "id": f"upload-{filename}-{idx}",
                "intent": "custom_doc",
                "title": f"{filename} (section {idx + 1})",
                "source": filename,
                "source_type": "upload",
            },
        )
        for idx, chunk in enumerate(chunks)
    ]


_RAG_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "and",
        "in", "that", "have", "i", "it", "for", "not", "on", "with", "as",
        "you", "do", "at", "this", "but", "by", "from", "or", "my", "me",
    }
)


def _rag_tokens(text: str) -> list[str]:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    words = [w for w in cleaned.split() if len(w) > 1 and w not in _RAG_STOPWORDS]
    bigrams = [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
    return words + bigrams


class TFIDFKnowledgeRetriever(BaseRetriever):
    """LangChain BaseRetriever using TF-IDF vectors and cosine similarity.

    Uses scikit-learn when available, and automatically falls back to an exact
    pure-Python TF-IDF cosine engine if native Cython DLLs are unavailable.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    documents: list[Document] = Field(default_factory=list)
    k: int = 3
    vectorizer: Any = None
    doc_matrix: Any = None
    pure_idf: dict[str, float] = Field(default_factory=dict)
    pure_vectors: list[dict[str, float]] = Field(default_factory=list)

    def _to_pure_vec(self, text: str) -> dict[str, float]:
        counts = Counter(_rag_tokens(text))
        vec: dict[str, float] = {}
        for term, cnt in counts.items():
            if term in self.pure_idf:
                vec[term] = (1.0 + math.log(cnt)) * self.pure_idf[term]
        norm = math.sqrt(sum(v * v for v in vec.values()))
        return {k: v / norm for k, v in vec.items()} if norm > 0 else {}

    def build_index(self, documents: list[Document]) -> None:
        """Fit TF-IDF index over the given LangChain Documents."""
        self.documents = list(documents)
        if not self.documents:
            self.vectorizer = None
            self.doc_matrix = None
            self.pure_idf = {}
            self.pure_vectors = []
            return

        corpus = [doc.page_content for doc in self.documents]
        if SKLEARN_RAG_AVAILABLE:
            self.vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                sublinear_tf=True,
                min_df=1,
                lowercase=True,
                strip_accents="unicode",
                stop_words="english",
            )
            self.doc_matrix = self.vectorizer.fit_transform(corpus)
        else:
            n_docs = len(corpus)
            tokenized = [_rag_tokens(c) for c in corpus]
            df: Counter[str] = Counter()
            for toks in tokenized:
                df.update(set(toks))
            self.pure_idf = {
                term: math.log((1 + n_docs) / (1 + count)) + 1.0
                for term, count in df.items()
            }
            self.pure_vectors = [self._to_pure_vec(c) for c in corpus]

    def retrieve_with_scores(
        self,
        query: str,
        k: int | None = None,
        preferred_intent: str | None = None,
    ) -> list[tuple[Document, float]]:
        """Return top-k (Document, similarity_score) pairs with optional intent boosting."""
        if not self.documents:
            return []

        top_k = k or self.k
        if SKLEARN_RAG_AVAILABLE and self.vectorizer is not None and self.doc_matrix is not None:
            q_vec = self.vectorizer.transform([query])
            sims = [float(s) for s in cosine_similarity(q_vec, self.doc_matrix)[0]]
        elif self.pure_vectors:
            q_vec = self._to_pure_vec(query)
            sims = [
                float(sum(v * d_vec.get(t, 0.0) for t, v in q_vec.items()))
                for d_vec in self.pure_vectors
            ]
        else:
            return []

        scored: list[tuple[int, float]] = []
        for idx, raw_score in enumerate(sims):
            score = raw_score
            if preferred_intent and self.documents[idx].metadata.get("intent") == preferred_intent:
                score += 0.22
            scored.append((idx, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        results: list[tuple[Document, float]] = []
        for idx, score in scored[:top_k]:
            doc = self.documents[idx]
            results.append((doc, float(np.clip(score, 0.0, 1.0))))
        return results

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        return [doc for doc, _ in self.retrieve_with_scores(query, k=self.k)]


def create_retriever(
    entries: list[dict[str, Any]],
    extra_docs: list[Document] | None = None,
    k: int = 3,
) -> TFIDFKnowledgeRetriever:
    """Create and index a TFIDFKnowledgeRetriever from FAQ entries + custom docs."""
    docs = entries_to_documents(entries)
    if extra_docs:
        docs.extend(extra_docs)
    retriever = TFIDFKnowledgeRetriever(k=k)
    retriever.build_index(docs)
    return retriever
