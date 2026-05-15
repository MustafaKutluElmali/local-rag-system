"""
chatbot.py  v3
--------------
Yenilikler:
  - retriever.py'dan ortak pipeline import
  - Cache desteği (aynı sorular ânında yanıtlanır)
  - Hız optimize edilmiş parametreler

Kullanım:
    python chatbot.py
"""

import os
import pickle
import time
import json
import urllib.request
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder

from retriever import retrieve, cache_get, cache_set

# ── Ayarlar ────────────────────────────────────────────────────────────────────────────────
INDEX_FILE      = "faiss_index.bin"
CHUNKS_FILE     = "chunks.pkl"
BM25_FILE       = "bm25_index.pkl"
EMBED_MODEL     = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RERANKER_MODEL  = "cross-encoder/ms-marco-MiniLM-L-6-v2"
OLLAMA_URL      = "http://localhost:11434/api/generate"
OLLAMA_MODEL    = os.environ.get("OLLAMA_MODEL", "mistral")
# ────────────────────────────────────────────────────────────────────────────────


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
    print(f"  RAG Chatbot v3  |  Model: {OLLAMA_MODEL}")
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

        # Cache kontrol
        cached = cache_get(question)
        if cached:
            print(f"\nCevap : {cached['answer']}")
            print(f"\nSüre  : <0.1s  |  (cache)")
            continue

        # Retrieval pipeline (retriever.py)
        context, sources = retrieve(
            question, index, chunks_meta, embed_model, reranker, bm25
        )

        # LLM
        print("Düşünüyor...", end=" ", flush=True)
        try:
            answer = ask_ollama(question, context)
        except Exception as e:
            answer = f"Hata: {e}"
        print()

        elapsed = time.time() - t0
        cache_set(question, {"answer": answer, "sources": sources})

        print(f"\nCevap : {answer}")
        print(f"\nSüre  : {elapsed:.1f}s  |  Kullanılan chunk: {len(sources)}")

        show_src = input("\nKaynak bölümleri göster? (e/h): ").strip().lower()
        if show_src == "e":
            print("\n── Kullanılan Kaynaklar ────────────────────────")
            for src in sources:
                preview = src["preview"].replace("\n", " ")
                print(f"\n  [{src['source']} | Sayfa {src['page']}]  (skor: {src['score']:.2f})")
                print(f"  {preview}...")
            print("\n" + "─" * 54)


def main():
    print("=" * 60)
    print("  RAG Chatbot v3 Başlatılıyor")
    print("=" * 60)
    resources = load_resources()
    chat_loop(*resources)


if __name__ == "__main__":
    main()
