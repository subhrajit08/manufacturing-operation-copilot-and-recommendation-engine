"""In-memory BM25Okapi lexical retriever hydrated from MySQL SOP chunks."""

import math
import re
from collections import Counter
from typing import Any

from rank_bm25 import BM25Okapi
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from copilot.db.models import SopChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize_technical_text(text: str) -> list[str]:
    """Tokenize manufacturing text while preserving hyphenated OEM codes and part numbers."""
    lowered = text.lower().replace("_", " ")
    tokens = _TOKEN_RE.findall(lowered)
    expanded: list[str] = []
    for tok in tokens:
        expanded.append(tok)
        if "-" in tok:
            expanded.extend(part for part in tok.split("-") if len(part) >= 2)
    return expanded


class BM25ChunkIndex:
    """Thread-safe read-only BM25 index over SOP chunks with non-negative Lucene IDF."""

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self._chunks = chunks
        tokenized_corpus = [tokenize_technical_text(self._doc_text(c)) for c in chunks]
        if chunks:
            bm25 = BM25Okapi(tokenized_corpus)
            n_docs = len(chunks)
            doc_freqs: Counter[str] = Counter()
            for doc_tokens in tokenized_corpus:
                doc_freqs.update(set(doc_tokens))
            # Replace Robertson-Sparck Jones IDF with strictly positive Lucene BM25 IDF
            # so terms appearing in >=50% of chunks never collapse to 0 or negative weight.
            bm25.idf = {
                word: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
                for word, freq in doc_freqs.items()
            }
            self._bm25: BM25Okapi | None = bm25
        else:
            self._bm25 = None

    @staticmethod
    def _doc_text(chunk: dict[str, Any]) -> str:
        return f"{chunk.get('title', '')} {chunk.get('fault_code', '')} {chunk.get('text', '')}"

    @classmethod
    def from_chunks(cls, chunks: list[dict[str, Any]]) -> "BM25ChunkIndex":
        return cls(chunks)

    @classmethod
    async def hydrate_from_mysql(
        cls,
        session_factory: async_sessionmaker[AsyncSession],
    ) -> "BM25ChunkIndex":
        """Load all SOP chunks from MySQL and build the BM25 index."""
        async with session_factory() as session:
            rows = (await session.execute(select(SopChunk))).scalars().all()
        chunks = [
            {
                "chunk_id": r.chunk_id,
                "sop_id": r.sop_id,
                "title": r.title,
                "machine_type": r.machine_type,
                "fault_code": r.fault_code,
                "text": r.text,
            }
            for r in rows
        ]
        return cls(chunks)

    @property
    def size(self) -> int:
        return len(self._chunks)

    def search(
        self,
        query: str,
        top_k: int = 20,
        machine_type: str | None = None,
        fault_code: str | None = None,
    ) -> list[tuple[dict[str, Any], float]]:
        """Score corpus with BM25Okapi and return top_k matching chunks."""
        if not self._chunks or self._bm25 is None:
            return []
        q_tokens = tokenize_technical_text(query)
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)
        scored: list[tuple[dict[str, Any], float]] = []
        for idx, chunk in enumerate(self._chunks):
            if machine_type and chunk.get("machine_type") != machine_type:
                continue
            if fault_code and chunk.get("fault_code") != fault_code:
                continue
            s = float(scores[idx])
            if s > 0.0:
                scored.append((chunk, s))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]
