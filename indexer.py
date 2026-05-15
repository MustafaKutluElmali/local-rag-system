"""
indexer.py  v2
--------------
Yenilikler:
  - Paragraf korumalı chunking
  - Normalize edilmiş embedding (cosine similarity için)
  - Chunk metadata (kaynak dosya, sayfa no, chunk sırası)
  - Duplicate chunk temizleme
  - BM25 index kaydı

Kullanım:
    python indexer.py
"""

import os
import re
import pickle
import hashlib
import numpy as np
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer
import pymupdf4llm
import fitz  # pymupdf4llm bunu zaten kuruyor


# ── Ayarlar ──────────────────────────────────────────────────────────────────
RAW_DATA_DIR  = "raw_data"
INDEX_FILE    = "faiss_index.bin"
CHUNKS_FILE   = "chunks.pkl"          # chunk metinleri + metadata
BM25_FILE     = "bm25_index.pkl"      # BM25 index
MODEL_NAME    = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Chunking
CHUNK_SIZE    = 600    # karakter
CHUNK_OVERLAP = 100
MIN_CHUNK_LEN = 80     # bundan kısa chunk'ları at
# ─────────────────────────────────────────────────────────────────────────────


def extract_pages(pdf_path: str) -> list[dict]:
    """Her sayfadan metin + sayfa numarası döndürür."""
    doc = fitz.open(pdf_path)
    pages = []
    for i, page in enumerate(doc, start=1):
        text = page.get_text("text")
        if text.strip():
            pages.append({"page": i, "text": text})
    doc.close()
    return pages


def extract_txt(txt_path: str) -> list[dict]:
    """Düz metin dosyasını tek sayfa olarak döndürür."""
    with open(txt_path, encoding="utf-8", errors="ignore") as f:
        text = f.read()
    if text.strip():
        return [{"page": 1, "text": text}]
    return []


def clean(text: str) -> str:
    text = re.sub(r'\n{3,}', '\n\n', text)   # 3+ boş satırı 2'ye indir
    text = re.sub(r'[ \t]+', ' ', text)       # yatay boşlukları temizle
    return text.strip()


def paragraph_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Önce paragraf sınırlarına böler.
    Paragraf chunk_size'dan küçükse bir sonrakiyle birleştirir.
    Büyükse cümle sınırlarında keser.
    """
    paragraphs = [p.strip() for p in re.split(r'\n\n+', text) if p.strip()]
    chunks = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) <= chunk_size:
            current = (current + "\n\n" + para).strip()
        else:
            if current:
                chunks.append(current)
            # Paragraf tek başına chunk_size'dan büyükse cümlelere böl
            if len(para) > chunk_size:
                sentences = re.split(r'(?<=[.!?])\s+', para)
                sub = ""
                for sent in sentences:
                    if len(sub) + len(sent) <= chunk_size:
                        sub = (sub + " " + sent).strip()
                    else:
                        if sub:
                            chunks.append(sub)
                        sub = sent
                if sub:
                    current = sub
                else:
                    current = ""
            else:
                current = para

    if current:
        chunks.append(current)

    # Overlap: her chunk'ın sonuna bir sonrakinin başını ekle
    overlapped = []
    for i, chunk in enumerate(chunks):
        if i < len(chunks) - 1:
            tail = chunks[i + 1][:overlap]
            overlapped.append((chunk + " " + tail).strip())
        else:
            overlapped.append(chunk)

    return overlapped


def deduplicate(chunks_meta: list[dict]) -> list[dict]:
    """Hash bazlı duplicate temizleme."""
    seen = set()
    result = []
    for cm in chunks_meta:
        h = hashlib.md5(cm["text"].lower().strip().encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            result.append(cm)
    return result


def tokenize_for_bm25(text: str) -> list[str]:
    """BM25 için basit tokenizer (Türkçe + İngilizce)."""
    text = text.lower()
    tokens = re.findall(r'\b\w+\b', text)
    return tokens


def build_index():
    print("=" * 60)
    print("  RAG İndexleyici v2 Başlatıldı")
    print("=" * 60)

    if not os.path.exists(RAW_DATA_DIR):
        os.makedirs(RAW_DATA_DIR)
        print(f"'{RAW_DATA_DIR}' oluşturuldu. PDF ekleyip tekrar çalıştırın.")
        return

    pdf_files = list(Path(RAW_DATA_DIR).glob("*.pdf"))
    txt_files = list(Path(RAW_DATA_DIR).glob("*.txt"))
    all_files = pdf_files + txt_files

    if not all_files:
        print(f"Hata: '{RAW_DATA_DIR}' içinde PDF/TXT bulunamadı!")
        return

    print(f"\nBulunan dosyalar ({len(pdf_files)} PDF, {len(txt_files)} TXT):")
    for f in all_files:
        print(f"  - {f.name}")

    # Model yükle
    print(f"\nModel yükleniyor...")
    model = SentenceTransformer(MODEL_NAME)
    print("✓")

    # Dosyalar → chunk + metadata
    all_chunks_meta = []
    for file_path in all_files:
        print(f"\n  İşleniyor: {file_path.name}")
        try:
            is_pdf = file_path.suffix.lower() == ".pdf"
            pages  = extract_pages(str(file_path)) if is_pdf else extract_txt(str(file_path))
            file_chunk_idx = 0
            for page_data in pages:
                cleaned = clean(page_data["text"])
                chunks = paragraph_chunks(cleaned, CHUNK_SIZE, CHUNK_OVERLAP)
                for chunk in chunks:
                    if len(chunk) < MIN_CHUNK_LEN:
                        continue
                    all_chunks_meta.append({
                        "text": chunk,
                        "source": file_path.name,
                        "page": page_data["page"],
                        "chunk_idx": file_chunk_idx,
                    })
                    file_chunk_idx += 1
            print(f"    {file_chunk_idx} chunk oluşturuldu ✓")
        except Exception as e:
            print(f"    HATA: {e}")

    if not all_chunks_meta:
        print("\nHiç chunk oluşturulamadı!")
        return

    # Duplicate temizle
    before = len(all_chunks_meta)
    all_chunks_meta = deduplicate(all_chunks_meta)
    removed = before - len(all_chunks_meta)
    print(f"\nDuplicate temizlendi: {removed} adet silindi")
    print(f"Net chunk sayısı: {len(all_chunks_meta)}")

    # Embedding (normalize = cosine similarity için)
    print("\nEmbedding oluşturuluyor...")
    texts = [cm["text"] for cm in all_chunks_meta]
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        batch_size=32,
        normalize_embeddings=True   # ← cosine için kritik
    )
    embeddings = np.array(embeddings, dtype="float32")

    # FAISS IndexFlatIP (inner product = cosine, normalize edilmişse)
    print("\nFAISS index oluşturuluyor...")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)   # Inner Product, normalize sonrası = cosine
    index.add(embeddings)

    # BM25 index
    print("BM25 index oluşturuluyor...")
    from rank_bm25 import BM25Okapi
    tokenized = [tokenize_for_bm25(cm["text"]) for cm in all_chunks_meta]
    bm25 = BM25Okapi(tokenized)

    # Kaydet
    faiss.write_index(index, INDEX_FILE)
    with open(CHUNKS_FILE, "wb") as f:
        pickle.dump(all_chunks_meta, f)
    with open(BM25_FILE, "wb") as f:
        pickle.dump(bm25, f)

    print(f"\nKaydedildi:")
    print(f"  {INDEX_FILE}  ({len(all_chunks_meta)} vektör)")
    print(f"  {CHUNKS_FILE}")
    print(f"  {BM25_FILE}")
    print("\n✅ İndexleme tamamlandı!")


if __name__ == "__main__":
    build_index()
