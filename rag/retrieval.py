import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class DocChunk:
    chunk_id: str
    source: str
    content: str
    score: Optional[float] = None


def _read_chunks(path: Path) -> List[DocChunk]:
    text = path.read_text(encoding="utf-8")
    # Split on blank lines to keep headings with their section details.
    raw_parts = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    chunks: List[DocChunk] = []
    for idx, part in enumerate(raw_parts):
        chunks.append(
            DocChunk(
                chunk_id=f"{path.stem}::chunk{idx}",
                source=path.name,
                content=part,
                score=None,
            )
        )
    return chunks


class LocalRetriever:
    """Lightweight TF-IDF retriever over local markdown docs."""

    def __init__(self, docs_dir: Path, k: int = 4):
        self.docs_dir = docs_dir
        self.k = k
        self.chunks: List[DocChunk] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.matrix = None
        self._load()

    def _load(self) -> None:
        all_chunks: List[DocChunk] = []
        for path in sorted(self.docs_dir.glob("*.md")):
            all_chunks.extend(_read_chunks(path))
        self.chunks = all_chunks
        corpus = [c.content for c in self.chunks]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.matrix = self.vectorizer.fit_transform(corpus) if corpus else None

    def search(self, query: str, k: Optional[int] = None) -> List[DocChunk]:
        if not self.chunks or self.matrix is None or self.vectorizer is None:
            return []
        k = k or self.k
        query_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(query_vec, self.matrix)[0]
        top_indices = np.argsort(sims)[::-1][:k]
        results: List[DocChunk] = []
        for idx in top_indices:
            chunk = self.chunks[int(idx)]
            results.append(
                DocChunk(
                    chunk_id=chunk.chunk_id,
                    source=chunk.source,
                    content=chunk.content,
                    score=float(sims[int(idx)]),
                )
            )
        return results
