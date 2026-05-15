"""
retriever.py
------------
Ortak retrieval katmanı — chatbot.py ve app.py tarafından paylaşılır.
Hız optimizasyonları:
  - INITIAL_K 20 → 12
  - MAX_CONTEXT_LEN 3500 → 2000
  - MAX_K 7 → 5
  - In-memory LRU cache (300 slot)
"""

import re
import hashlib
import math
import numpy as np

# ── Ayarlar ──────────────────────────────────────────────────────────────────
SEMANTIC_WEIGHT = 0.6
BM25_WEIGHT     = 0.4
INITIAL_K       = 12
DYNAMIC_THRESH  = 0.20
MAX_K           = 5
MIN_K           = 2
MAX_CONTEXT_LEN = 2000
# ─────────────────────────────────────────────────────────────────────────────

# ── Cache ─────────────────────────────────────────────────────────────────────
_cache: dict[str, dict] = {}
CACHE_MAX = 300


def _key(q: str) -> str:
    return hashlib.md5(q.strip().lower().encode()).hexdigest()


def cache_get(q: str):
    return _cache.get(_key(q))


def cache_set(q: str, val: dict):
    if len(_cache) >= CACHE_MAX:
        del _cache[next(iter(_cache))]
    _cache[_key(q)] = val


def cache_clear():
    _cache.clear()
# ─────────────────────────────────────────────────────────────────────────────


def tokenize(text: str) -> list[str]:
    return re.findall(r'\b\w+\b', text.lower())


def hybrid_retrieve(question: str, index, chunks_meta, embed_model, bm25) -> list[tuple]:
    """BM25 + Semantic hibrit retrieval. [(chunk_idx, hybrid_score), ...] döner."""
    n = len(chunks_meta)
    k = min(INITIAL_K, n)

    q_vec = embed_model.encode(
        [question], normalize_embeddings=True, convert_to_numpy=True
    ).astype("float32")
    sem_scores, sem_idxs = index.search(q_vec, k)
    sem_scores, sem_idxs = sem_scores[0], sem_idxs[0]

    s_min, s_max = sem_scores.min(), sem_scores.max()
    sem_norm = (sem_scores - s_min) / (s_max - s_min + 1e-9)

    q_tokens    = tokenize(question)
    bm25_all    = bm25.get_scores(q_tokens)
    b_min, b_max = bm25_all.min(), bm25_all.max()
    bm25_norm   = (bm25_all - b_min) / (b_max - b_min + 1e-9)

    candidates: dict[int, float] = {}
    for rank, idx in enumerate(sem_idxs):
        if 0 <= idx < n:
            candidates[int(idx)] = (
                SEMANTIC_WEIGHT * sem_norm[rank] + BM25_WEIGHT * bm25_norm[idx]
            )

    return sorted(candidates.items(), key=lambda x: x[1], reverse=True)


def rerank(
    question: str, candidates: list[tuple], chunks_meta: list, reranker
) -> list[tuple]:
    """Cross-encoder reranker + dynamic threshold. [(chunk_idx, score), ...] döner."""
    if not candidates:
        return []

    pairs  = [(question, chunks_meta[idx]["text"]) for idx, _ in candidates]
    raw    = reranker.predict(pairs)
    # Sigmoid → raw logit'i [0,1]'e dönüştür
    scores = [1 / (1 + math.exp(-float(s))) for s in raw]

    ranked = sorted(
        zip([i for i, _ in candidates], scores),
        key=lambda x: x[1], reverse=True
    )
    filtered = [(i, sc) for i, sc in ranked if sc > DYNAMIC_THRESH]

    if len(filtered) < MIN_K:
        filtered = ranked[:MIN_K]
    return filtered[:MAX_K]


def build_context(selected: list[tuple], chunks_meta: list) -> str:
    """Seçili chunk'lardan LLM context'i oluşturur."""
    ordered = sorted(
        selected,
        key=lambda x: (
            chunks_meta[x[0]]["source"],
            chunks_meta[x[0]]["page"],
            chunks_meta[x[0]]["chunk_idx"],
        )
    )
    parts = []
    for idx, _ in ordered:
        cm = chunks_meta[idx]
        parts.append(f"[{cm['source']} | Sayfa {cm['page']}]\n{cm['text']}")
    return "\n\n---\n\n".join(parts)[:MAX_CONTEXT_LEN]


def retrieve(
    question: str, index, chunks_meta: list, embed_model, reranker, bm25
) -> tuple[str, list[dict]]:
    """
    Tam pipeline: hybrid retrieve → rerank → context build.
    (context_str, sources_list) döner.
    sources_list elemanı: {source, page, score, preview}
    """
    cands    = hybrid_retrieve(question, index, chunks_meta, embed_model, bm25)
    selected = rerank(question, cands, chunks_meta, reranker)
    context  = build_context(selected, chunks_meta)
    sources  = [
        {
            "source":  chunks_meta[i]["source"],
            "page":    chunks_meta[i]["page"],
            "score":   round(float(sc), 3),
            "preview": chunks_meta[i]["text"][:200],
        }
        for i, sc in selected
    ]
    return context, sources
