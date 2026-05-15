"""
chatbot.py  v2
--------------
Yenilikler:
  - Hibrit retrieval: BM25 (0.4) + Semantic (0.6)
  - Cross-encoder reranker
  - Dynamic top-k (skora göre)
  - Normalize edilmiş cosine similarity
  - Metadata gösterimi (kaynak, sayfa)

Kullanım:
    python chatbot.py
"""

import os
import pickle
import time
import json
import urllib.request
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
import re


# ── Ayarlar ──────────────────────────────────────────────────────────────────
INDEX_FILE      = "faiss_index.bin"
CHUNKS_FILE     = "chunks.pkl"
BM25_FILE       = "bm25_index.pkl"
EMBED_MODEL     = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RERANKER_MODEL  = "cross-encoder/ms-marco-MiniLM-L-6-v2"
OLLAMA_URL      = "http://localhost:11434/api/generate"
OLLAMA_MODEL    = "mistral"

# Retrieval
SEMANTIC_WEIGHT = 0.6
BM25_WEIGHT     = 0.4
INITIAL_K       = 20      # Hibrit için kaç aday alınsın
DYNAMIC_THRESH  = 0.25    # Reranker skoru bu değerin altındakiler elenir
MAX_K           = 7       # En fazla kaç chunk LLM'e gönderilsin
MIN_K           = 2       # En az kaç chunk (eşik altında bile)
MAX_CONTEXT_LEN = 3500
# ─────────────────────────────────────────────────────────────────────────────


def check_ollama():
    try:
        urllib.request.urlopen("http://localhost:11434", timeout=3)
        return True
    except Exception:
        return False


def list_ollama_models():
    try:
        req = urllib.request.urlopen("http://localhost:11434/api/tags", timeout=5)
        data = json.loads(req.read())
        return [m["name"] for m in data.get("models", [])]
    except Exception:
        return []


def tokenize(text: str) -> list[str]:
    return re.findall(r'\b\w+\b', text.lower())


def load_resources():
    global OLLAMA_MODEL

    for f in [INDEX_FILE, CHUNKS_FILE, BM25_FILE]:
        if not os.path.exists(f):
            print(f"\nHata: '{f}' bulunamadı! Önce python indexer.py çalıştırın.")
            exit(1)

    print("FAISS index yükleniyor...", end=" ", flush=True)
    index = faiss.read_index(INDEX_FILE)
    print("✓")

    print("Chunk'lar yükleniyor...", end=" ", flush=True)
    with open(CHUNKS_FILE, "rb") as f:
        chunks_meta = pickle.load(f)
    print(f"✓  ({len(chunks_meta)} chunk)")

    print("BM25 index yükleniyor...", end=" ", flush=True)
    with open(BM25_FILE, "rb") as f:
        bm25 = pickle.load(f)
    print("✓")

    print("Embedding modeli yükleniyor...", end=" ", flush=True)
    embed_model = SentenceTransformer(EMBED_MODEL)
    print("✓")

    print("Reranker modeli yükleniyor...", end=" ", flush=True)
    reranker = CrossEncoder(RERANKER_MODEL, max_length=512)
    print("✓")

    print("Ollama kontrol ediliyor...", end=" ", flush=True)
    if not check_ollama():
        print("\n⚠  Ollama çalışmıyor! Ayrı terminalde: ollama serve")
        exit(1)

    models = list_ollama_models()
    model_names = [m.split(":")[0] for m in models]
    if OLLAMA_MODEL not in model_names and OLLAMA_MODEL not in models:
        OLLAMA_MODEL = models[0] if models else "mistral"
        print(f"\n  '{OLLAMA_MODEL}' modeli seçildi.")
    else:
        print(f"✓  (Model: {OLLAMA_MODEL})")

    return index, chunks_meta, embed_model, reranker, bm25


def hybrid_retrieve(question, index, chunks_meta, embed_model, bm25, initial_k):
    """BM25 + Semantic hibrit retrieval. Normalize edilmiş skorları birleştirir."""
    n = len(chunks_meta)
    k = min(initial_k, n)

    # 1. Semantic skorlar (cosine, normalize edilmiş index)
    q_vec = embed_model.encode(
        [question], normalize_embeddings=True, convert_to_numpy=True
    ).astype("float32")
    sem_scores_raw, sem_indices = index.search(q_vec, k)
    sem_scores_raw = sem_scores_raw[0]
    sem_indices = sem_indices[0]

    # Semantic skoru [0,1]'e normalize et
    s_min, s_max = sem_scores_raw.min(), sem_scores_raw.max()
    if s_max > s_min:
        sem_norm = (sem_scores_raw - s_min) / (s_max - s_min)
    else:
        sem_norm = np.ones_like(sem_scores_raw)

    # 2. BM25 skorlar
    q_tokens = tokenize(question)
    bm25_scores_all = bm25.get_scores(q_tokens)

    # BM25 skoru [0,1]'e normalize et
    b_min, b_max = bm25_scores_all.min(), bm25_scores_all.max()
    if b_max > b_min:
        bm25_norm_all = (bm25_scores_all - b_min) / (b_max - b_min)
    else:
        bm25_norm_all = np.zeros_like(bm25_scores_all)

    # 3. Hibrit skor: sadece semantic'in bulduğu adaylar üzerinden
    candidates = {}
    for rank, idx in enumerate(sem_indices):
        if idx < 0 or idx >= n:
            continue
        hybrid = SEMANTIC_WEIGHT * sem_norm[rank] + BM25_WEIGHT * bm25_norm_all[idx]
        candidates[idx] = hybrid

    # Sırala
    sorted_cands = sorted(candidates.items(), key=lambda x: x[1], reverse=True)
    return sorted_cands   # [(chunk_idx, hybrid_score), ...]


def rerank(question, candidates, chunks_meta, reranker):
    """Cross-encoder ile yeniden sırala, dynamic threshold uygula."""
    if not candidates:
        return []

    pairs = [(question, chunks_meta[idx]["text"]) for idx, _ in candidates]
    scores = reranker.predict(pairs)

    # Skor + index birleştir
    ranked = sorted(
        zip([idx for idx, _ in candidates], scores),
        key=lambda x: x[1], reverse=True
    )

    # Dynamic threshold
    filtered = [(idx, sc) for idx, sc in ranked if sc > DYNAMIC_THRESH]

    # Min/Max sınırı uygula
    if len(filtered) < MIN_K:
        filtered = ranked[:MIN_K]
    if len(filtered) > MAX_K:
        filtered = filtered[:MAX_K]

    return filtered   # [(chunk_idx, reranker_score), ...]


def build_context(selected, chunks_meta, max_len):
    """Seçili chunk'ları sayfa sırasına göre dizip context oluştur."""
    # Sayfa sırasına göre sırala
    ordered = sorted(selected, key=lambda x: (
        chunks_meta[x[0]]["source"],
        chunks_meta[x[0]]["page"],
        chunks_meta[x[0]]["chunk_idx"]
    ))

    parts = []
    for idx, score in ordered:
        cm = chunks_meta[idx]
        header = f"[{cm['source']} | Sayfa {cm['page']}]"
        parts.append(f"{header}\n{cm['text']}")

    context = "\n\n---\n\n".join(parts)
    return context[:max_len]


def ask_ollama(question, context):
    prompt = f"""Aşağıdaki belge parçalarına dayanarak soruyu yanıtla.
Yanıtı Türkçe ver. Eğer cevap belgelerde yoksa "Bu bilgi belgelerde bulunamadı." de.
Kısa, net ve doğrudan cevap ver.

=== BELGELER ===
{context}

=== SORU ===
{question}

=== CEVAP ==="""

    payload = json.dumps({
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.05, "num_predict": 600}
    }).encode("utf-8")

    req = urllib.request.Request(
        OLLAMA_URL, data=payload,
        headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read())
        return data.get("response", "").strip()


def chat_loop(index, chunks_meta, embed_model, reranker, bm25):
    print("\n" + "=" * 60)
    print(f"  RAG Chatbot v2  |  Model: {OLLAMA_MODEL}")
    print("  Çıkmak için 'q' yazın")
    print("=" * 60)

    while True:
        print()
        question = input("Soru: ").strip()
        if not question:
            continue
        if question.lower() in ("q", "quit", "exit", "çıkış"):
            print("Görüşmek üzere!")
            break

        t0 = time.time()

        # Adım 1: Hibrit retrieval
        candidates = hybrid_retrieve(
            question, index, chunks_meta, embed_model, bm25, INITIAL_K
        )

        # Adım 2: Reranker
        selected = rerank(question, candidates, chunks_meta, reranker)

        # Adım 3: Context
        context = build_context(selected, chunks_meta, MAX_CONTEXT_LEN)

        # Adım 4: LLM
        print("Düşünüyor...", end=" ", flush=True)
        try:
            answer = ask_ollama(question, context)
        except Exception as e:
            answer = f"Hata: {e}"
        print()

        elapsed = time.time() - t0

        print(f"\nCevap : {answer}")
        print(f"\nSüre  : {elapsed:.1f}s  |  Kullanılan chunk: {len(selected)}")

        show_src = input("\nKaynak bölümleri göster? (e/h): ").strip().lower()
        if show_src == "e":
            print("\n── Kullanılan Kaynaklar ──────────────────────────────")
            for idx, score in selected:
                cm = chunks_meta[idx]
                preview = cm["text"][:220].replace("\n", " ")
                print(f"\n  [{cm['source']} | Sayfa {cm['page']}]  (skor: {score:.2f})")
                print(f"  {preview}...")
            print("\n" + "─" * 54)


def main():
    print("=" * 60)
    print("  RAG Chatbot v2 Başlatılıyor")
    print("=" * 60)
    resources = load_resources()
    chat_loop(*resources)


if __name__ == "__main__":
    main()
