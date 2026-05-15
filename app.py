"""
app.py
------
FastAPI Web Arayüzü — Araştırma Önerisi Faz 2

Özellikler:
  - SSE (Server-Sent Events) ile streaming cevap → ilk token ~1s'de
  - /chat    : streaming soru-cevap
  - /scrape  : web scraping tetikler (arka plan)
  - /reindex : indexlemeyi tetikler (arka plan)
  - /status  : sistem durumu

Hız için önerilen Ollama modelleri (CPU'da 3-5s):
  ollama pull qwen2:1.5b      (~1 GB, ~3-4s)
  ollama pull llama3.2:1b     (~0.6 GB, ~2-3s)
  ollama pull phi3:mini       (~2.3 GB, ~4-5s)

Başlatma:
    python app.py
    → http://localhost:8000
"""

import os
import json
import time
import pickle
import threading
import urllib.request
from contextlib import asynccontextmanager

import faiss
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer, CrossEncoder

from retriever import retrieve, cache_get, cache_set, cache_clear

# ── Ayarlar ──────────────────────────────────────────────────────────────────
INDEX_FILE     = "faiss_index.bin"
CHUNKS_FILE    = "chunks.pkl"
BM25_FILE      = "bm25_index.pkl"
EMBED_MODEL    = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
OLLAMA_URL     = "http://localhost:11434/api/generate"
OLLAMA_MODEL   = os.environ.get("OLLAMA_MODEL", "mistral")
PORT           = int(os.environ.get("PORT", 8000))
# ─────────────────────────────────────────────────────────────────────────────

_res: dict = {}
_tasks: dict = {}   # arka plan görev durumları


def _check_ollama() -> bool:
    try:
        urllib.request.urlopen("http://localhost:11434", timeout=3)
        return True
    except Exception:
        return False


def _list_models() -> list[str]:
    try:
        req  = urllib.request.urlopen("http://localhost:11434/api/tags", timeout=5)
        data = json.loads(req.read())
        return [m["name"] for m in data.get("models", [])]
    except Exception:
        return []


def _load_index():
    """FAISS + chunks + BM25 yeniden yükler (reindex sonrası da kullanılır)."""
    _res["index"]  = faiss.read_index(INDEX_FILE)
    with open(CHUNKS_FILE, "rb") as f:
        _res["chunks"] = pickle.load(f)
    with open(BM25_FILE, "rb") as f:
        _res["bm25"] = pickle.load(f)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global OLLAMA_MODEL
    print("=" * 60)
    print("  EBÜ RAG Asistan — Başlatılıyor")
    print("=" * 60)

    for fpath in [INDEX_FILE, CHUNKS_FILE, BM25_FILE]:
        if not os.path.exists(fpath):
            print(f"\n✗ '{fpath}' bulunamadı! Önce: python indexer.py")
            raise SystemExit(1)

    print("FAISS + chunks + BM25 yükleniyor...", end=" ", flush=True)
    _load_index()
    print(f"✓  ({len(_res['chunks'])} chunk)")

    print("Embedding modeli yükleniyor...", end=" ", flush=True)
    _res["embed"] = SentenceTransformer(EMBED_MODEL)
    print("✓")

    print("Reranker yükleniyor...", end=" ", flush=True)
    _res["reranker"] = CrossEncoder(RERANKER_MODEL, max_length=512)
    print("✓")

    print("Ollama kontrol ediliyor...", end=" ", flush=True)
    if _check_ollama():
        models = _list_models()
        names  = [m.split(":")[0] for m in models]
        if OLLAMA_MODEL not in names and OLLAMA_MODEL not in models:
            if models:
                OLLAMA_MODEL = models[0]
        print(f"✓  (Model: {OLLAMA_MODEL})")
    else:
        print("\n⚠  Ollama bulunamadı. 'ollama serve' çalıştırın.")

    print(f"\n✅ Hazır → http://localhost:{PORT}")
    print("=" * 60)

    yield   # uygulama çalışıyor


app = FastAPI(title="EBÜ RAG Asistan", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


# ── Pydantic modeller ─────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    question: str


# ── Streaming cevap üreteci ───────────────────────────────────────────────────
def _stream_response(question: str, context: str, sources: list):
    """Ollama SSE akışını generator olarak üretir."""
    # 1. Cache kontrolü
    cached = cache_get(question)
    if cached:
        yield f"data: {json.dumps({'token': cached['answer'], 'done': False})}\n\n"
        yield f"data: {json.dumps({'sources': cached['sources'], 'done': True, 'cached': True})}\n\n"
        return

    prompt = (
        "Aşağıdaki belge parçalarına dayanarak soruyu yanıtla.\n"
        "Yanıtı Türkçe ver. Eğer cevap belgelerde yoksa "
        '"Bu bilgi belgelerde bulunamadı." de.\n'
        "Kısa, net ve doğrudan cevap ver.\n\n"
        f"=== BELGELER ===\n{context}\n\n"
        f"=== SORU ===\n{question}\n\n"
        "=== CEVAP ==="
    )

    payload = json.dumps({
        "model":   OLLAMA_MODEL,
        "prompt":  prompt,
        "stream":  True,
        "options": {"temperature": 0.05, "num_predict": 350},
    }).encode("utf-8")

    req = urllib.request.Request(
        OLLAMA_URL, data=payload,
        headers={"Content-Type": "application/json"}, method="POST"
    )

    full_answer = ""
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            for line in resp:
                line = line.strip()
                if not line:
                    continue
                data  = json.loads(line)
                token = data.get("response", "")
                done  = data.get("done", False)
                full_answer += token
                yield f"data: {json.dumps({'token': token, 'done': done})}\n\n"
                if done:
                    break
    except Exception as e:
        yield f"data: {json.dumps({'token': f'\\nHata: {e}', 'done': True})}\n\n"
        return

    # 2. Kaynakları gönder
    yield f"data: {json.dumps({'sources': sources, 'done': True})}\n\n"

    # 3. Cache'e kaydet
    if full_answer.strip():
        cache_set(question, {"answer": full_answer, "sources": sources})


# ── API endpoint'leri ─────────────────────────────────────────────────────────
@app.post("/chat")
async def chat(req: ChatRequest):
    q = req.question.strip()
    if not q:
        raise HTTPException(400, "Soru boş olamaz")

    t0 = time.time()
    context, sources = retrieve(
        q,
        _res["index"], _res["chunks"], _res["embed"],
        _res["reranker"], _res["bm25"]
    )
    retrieval_ms = round((time.time() - t0) * 1000)
    print(f"[Retrieval {retrieval_ms}ms] {q[:60]}")

    return StreamingResponse(
        _stream_response(q, context, sources),
        media_type="text/event-stream",
        headers={
            "Cache-Control":    "no-cache",
            "X-Accel-Buffering": "no",
            "X-Retrieval-Ms":   str(retrieval_ms),
        }
    )


@app.post("/scrape")
async def scrape():
    """Web scraping'i arka planda başlatır."""
    if _tasks.get("scrape") == "running":
        return JSONResponse({"status": "already_running", "message": "Scraping zaten devam ediyor."})

    def _run():
        _tasks["scrape"] = "running"
        try:
            from scraper import run_scraper
            result = run_scraper(verbose=True)
            _tasks["scrape"] = f"done:{result['new_files']} yeni dosya"
        except Exception as e:
            _tasks["scrape"] = f"error:{e}"

    threading.Thread(target=_run, daemon=True).start()
    return {"status": "started", "message": "Scraping arka planda başlatıldı."}


@app.post("/reindex")
async def reindex():
    """İndexlemeyi arka planda başlatır. Bittikten sonra yeni indexi yükler."""
    if _tasks.get("reindex") == "running":
        return JSONResponse({"status": "already_running", "message": "İndexleme zaten devam ediyor."})

    def _run():
        _tasks["reindex"] = "running"
        try:
            import subprocess, sys
            subprocess.run([sys.executable, "indexer.py"], check=True)
            _load_index()   # Yeni indexi belleğe al
            cache_clear()   # Eski cache'i temizle
            _tasks["reindex"] = f"done:{len(_res['chunks'])} chunk"
        except Exception as e:
            _tasks["reindex"] = f"error:{e}"

    threading.Thread(target=_run, daemon=True).start()
    return {"status": "started", "message": "İndexleme arka planda başlatıldı."}


@app.get("/status")
async def status():
    return {
        "chunks":       len(_res.get("chunks", [])),
        "model":        OLLAMA_MODEL,
        "ollama":       _check_ollama(),
        "tasks":        _tasks,
        "cache_size":   len(getattr(retrieve, "__cache__", {})),   # bilgi amaçlı
    }


@app.get("/tasks")
async def tasks():
    return _tasks


# ── Statik dosyalar ───────────────────────────────────────────────────────────
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def root():
    return FileResponse("static/index.html")


# ── Başlatma ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=PORT, reload=False)
