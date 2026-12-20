"""BM25, dense and hybrid (reciprocal rank fusion) retrieval over one chunking strategy."""
import hashlib
import re
from functools import lru_cache
from itertools import zip_longest

import numpy as np
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi

from raglab.chunking import Chunk, build_chunks, load_acts, whole_section
from raglab.config import EMBED_MODEL, INDEX_DIR

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # from the BGE model card
RRF_K = 60
CANDIDATES = 50


@lru_cache(maxsize=1)
def embedder() -> TextEmbedding:
    return TextEmbedding(EMBED_MODEL)


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class Retriever:
    def __init__(self, strategy: str = "section"):
        self.chunks = build_chunks(strategy)
        self.sections = {
            (act["doc_id"], section["section"]): whole_section(act, section)
            for act in load_acts() for section in act["sections"]
        }
        self.bm25 = BM25Okapi([tokenize(chunk.text) for chunk in self.chunks])
        self.vectors = self._load_vectors(strategy)

    def _load_vectors(self, strategy: str) -> np.ndarray:
        texts = [chunk.text for chunk in self.chunks]
        # The file name depends on the content, so a changed corpus never reuses old vectors.
        key = hashlib.sha256("\x00".join([EMBED_MODEL, *texts]).encode()).hexdigest()[:16]
        path = INDEX_DIR / f"{strategy}-{key}.npy"
        if path.exists():
            return np.load(path)
        print(f"Embedding {len(texts)} '{strategy}' chunks (first run only, a few minutes)...")
        vectors = np.array(list(embedder().embed(texts, batch_size=16)), dtype=np.float32)
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        np.save(path, vectors)
        return vectors

    def _in_act(self, act: str | None) -> np.ndarray:
        return np.array([act is None or chunk.doc_id == act for chunk in self.chunks])

    def _rank_bm25(self, query: str, act: str | None = None) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query)) * self._in_act(act)
        return [int(i) for i in np.argsort(-scores, kind="stable")[:CANDIDATES] if scores[i] > 0]

    def _rank_dense(self, query: str, act: str | None = None) -> list[int]:
        vector = next(iter(embedder().embed([QUERY_PREFIX + query])))
        scores = np.where(self._in_act(act), self.vectors @ vector, -np.inf)
        return [int(i) for i in np.argsort(-scores, kind="stable")[:CANDIDATES] if np.isfinite(scores[i])]

    def search(self, query: str, method: str = "hybrid", k: int = 5) -> list[Chunk]:
        if method == "bm25":
            ranked = self._rank_bm25(query)
        elif method == "dense":
            ranked = self._rank_dense(query)
        elif method == "hybrid":
            scores: dict[int, float] = {}
            for ranking in (self._rank_bm25(query), self._rank_dense(query)):
                for rank, i in enumerate(ranking, start=1):
                    scores[i] = scores.get(i, 0.0) + 1 / (RRF_K + rank)
            ranked = sorted(scores, key=scores.get, reverse=True)
        else:
            raise ValueError(f"Unknown retrieval method: {method}")
        return [self.chunks[i] for i in ranked[:k]]

    def search_sections(self, query: str, method: str = "hybrid", k: int = 5) -> list[Chunk]:
        """Search small chunks, but return the k best whole sections, without repeats.

        Small chunks match a question better; whole sections keep every condition and exception.
        """
        found = dict.fromkeys(
            (chunk.doc_id, number) for chunk in self.search(query, method, CANDIDATES) for number in chunk.sections
        )
        return [self.sections[key] for key in list(found)[:k]]

    def _rank_sections(self, rankings: list[list[int]]) -> list[tuple[str, str]]:
        """Fuse chunk rankings section by section, so a long section cannot win by having many chunks."""
        scores: dict[tuple[str, str], float] = {}
        for ranking in rankings:
            sections = dict.fromkeys((self.chunks[i].doc_id, n) for i in ranking for n in self.chunks[i].sections)
            for rank, key in enumerate(sections, start=1):
                scores[key] = scores.get(key, 0.0) + 1 / (RRF_K + rank)
        return sorted(scores, key=scores.get, reverse=True)

    def search_many(self, question: str, queries: list[tuple[str, str | None]], k: int) -> list[Chunk]:
        """Let each (query, act) contribute its best sections in turn, then the question as written, first
        inside each named Act and then in the whole library, in case the Act was the wrong one.

        Searching inside the named Act keeps the Act's name out of the query, where it would pull in
        sections that repeat the name. Fusing all queries into one ranking would favour sections that
        are mediocre for every query over the one that answers a single part of the question.
        """
        rankings = [self._rank_sections([self._rank_dense(q, act), self._rank_bm25(q, act)]) for q, act in queries]
        named = dict.fromkeys(act for _, act in queries if act)
        rankings += [self._rank_sections([self._rank_dense(question, act)]) for act in [*named, None]]
        merged = dict.fromkeys(key for turn in zip_longest(*rankings) for key in turn if key)
        return [self.sections[key] for key in list(merged)[:k]]
