"""Lightweight TF-IDF + FAISS indexing for corpus chunks."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Sequence

import faiss
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from abx.io.datasets import ChunkMetadata


LOG = logging.getLogger(__name__)


@dataclass
class RetrievalIndex:
    """In-memory FAISS index over chunk embeddings."""

    vectorizer: TfidfVectorizer
    index: faiss.IndexFlatIP
    chunk_ids: Sequence[str]
    texts: Sequence[str]


def build_index(chunks: Sequence[ChunkMetadata], max_features: int = 4096) -> RetrievalIndex:
    """Construct a TF-IDF + FAISS index for chunk retrieval."""
    if not chunks:
        raise ValueError("No chunks provided for index construction.")
    texts = [chunk.text for chunk in chunks]
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        lowercase=True,
        norm=None,
    )
    LOG.info("Fitting TF-IDF vectorizer on %d chunks", len(chunks))
    tfidf = vectorizer.fit_transform(texts)
    embeddings = tfidf.astype(np.float32).toarray()
    faiss.normalize_L2(embeddings)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    chunk_ids = [chunk.chunk_id for chunk in chunks]
    return RetrievalIndex(
        vectorizer=vectorizer,
        index=index,
        chunk_ids=chunk_ids,
        texts=texts,
    )


def encode_query(retrieval_index: RetrievalIndex, query: str) -> np.ndarray:
    """Encode a query string to the FAISS embedding space."""
    vec = retrieval_index.vectorizer.transform([query]).astype(np.float32).toarray()
    faiss.normalize_L2(vec)
    return vec
