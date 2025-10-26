"""Retrieval utilities using the FAISS index."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import faiss

from abx.retrieval.embed import RetrievalIndex, encode_query


@dataclass
class RetrievedChunk:
    """Chunk scored by retrieval."""

    chunk_id: str
    text: str
    score: float


def retrieve_top_k(
    query: str,
    retrieval_index: RetrievalIndex,
    top_k: int = 3,
) -> List[RetrievedChunk]:
    """Return top-k chunks for the query."""
    if top_k <= 0:
        return []
    query_vec = encode_query(retrieval_index, query)
    scores, indices = retrieval_index.index.search(query_vec, top_k)
    ranked: List[RetrievedChunk] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        ranked.append(
            RetrievedChunk(
                chunk_id=retrieval_index.chunk_ids[idx],
                text=retrieval_index.texts[idx],
                score=float(score),
            )
        )
    return ranked
