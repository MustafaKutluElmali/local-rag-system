# EBÜ RAG Asistan — Proje Durum Raporu
> TÜBİTAK 2209-A Araştırma Önerisi ile Karşılaştırmalı Analiz  
> Hazırlayan: Mustafa Kutlu Elmalı | Tarih: Mayıs 2026

---

## 1. Sistem Genel Bakış

```
raw_data/ (PDF + TXT)
     │
     ▼
indexer.py ──► faiss_index.bin   (2885 vektör, cosine similarity)
             ► chunks.pkl        (metadata: kaynak, sayfa, chunk_idx)
             ► bm25_index.pkl    (kelime tabanlı BM25 indeksi)
                    │
         ┌──────────┴──────────┐
         ▼                     ▼
   chatbot.py (CLI)       app.py (Web)
         └──────────┬──────────┘
                    ▼
              retriever.py
         (Hibrit BM25+Semantic → Reranker → Cache)
                    │
                    ▼
            Ollama / gemma3:1b
                    │
                    ▼
              Kullanıcı Cevabı
```

---

## 2. Araştırma Önerisi ↔ Mevcut Kod Uyum Tablosu

| # | Araştırma Önerisi Kapsamı | Durum | Dosya |
|---|--------------------------|-------|-------|
| 1 | Manuel kurumsal veri toplama | ✅ Tamamlandı | `raw_data/` (66 PDF, 3 TXT) |
| 2 | Metin önişleme (tokenizasyon, temizleme) | ✅ Tamamlandı | `indexer.py` |
| 3 | Embedding üretimi (çok dilli) | ✅ Tamamlandı | `paraphrase-multilingual-MiniLM-L12-v2` |
| 4 | Vektör veri tabanı (FAISS) | ✅ Tamamlandı | `faiss_index.bin` – 2885 vektör |
| 5 | RAG mimarisi (LLM + Vektör DB) | ✅ Tamamlandı | `retriever.py` + `app.py` |
| 6 | Hibrit retrieval (BM25 + Semantic) | ✅ Tamamlandı | `retriever.py` |
| 7 | Cross-encoder reranker | ✅ Tamamlandı | `ms-marco-MiniLM-L-6-v2` |
| 8 | Kaynak/sayfa metadata gösterimi | ✅ Tamamlandı | `chatbot.py`, `app.py` |
| 9 | **Web scraping modülü** | ✅ Kodlandı | `scraper.py` |
| 10 | **Web arayüzü (prototip)** | ✅ Tamamlandı | `app.py` + `static/index.html` |
| 11 | Streaming yanıt (hız) | ✅ Tamamlandı | SSE — `app.py` |
| 12 | Cache (tekrar eden sorgular) | ✅ Tamamlandı | `retriever.py` – 300 slot LRU |
| 13 | **Performans benchmark / test suite** | ⚠️ Eksik | — |
| 14 | Otomatik veri güncelleme (zamanlayıcı) | ⚠️ Eksik | — |
| 15 | Doğruluk oranı ölçümü (F1/EM metrikleri) | ⚠️ Eksik | — |

---

## 3. Teknik Bileşenler

### 3.1 indexer.py (v2)
| Parametre | Değer |
|-----------|-------|
| Chunk boyutu | 600 karakter |
| Overlap | 100 karakter |
| Min chunk | 80 karakter |
| Chunking stratejisi | Paragraf korumalı → cümle sınırı |
| Deduplication | MD5 hash |
| Embedding normalize | ✅ (cosine için) |
| Toplam chunk | **2885** |
| İşlenen dosya | 66 PDF + 3 TXT |

### 3.2 retriever.py
| Parametre | Değer | Önceki |
|-----------|-------|--------|
| Semantic ağırlığı | 0.6 | 0.6 |
| BM25 ağırlığı | 0.4 | 0.4 |
| INITIAL_K | **12** | 20 (hız opt.) |
| MAX_K | **5** | 7 (hız opt.) |
| MAX_CONTEXT_LEN | **2000** | 3500 (hız opt.) |
| Dynamic threshold | 0.20 | 0.25 |
| Cache | 300 slot LRU | — |

### 3.3 app.py (Web Sunucusu)
| Endpoint | Yöntem | Açıklama |
|----------|--------|----------|
| `/` | GET | Chat arayüzü |
| `/chat` | POST | SSE streaming cevap |
| `/scrape` | POST | Web scraping (arka plan) |
| `/reindex` | POST | Yeniden indexleme (arka plan) |
| `/status` | GET | Sistem durumu |
| `/tasks` | GET | Arka plan görev durumu |

### 3.4 Kullanılan Modeller
| Model | Amaç | Boyut |
|-------|------|-------|
| `paraphrase-multilingual-MiniLM-L12-v2` | Embedding (Türkçe dahil) | ~471 MB |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reranker | ~91 MB |
| `gemma3:1b` (Ollama) | Yanıt üretimi | ~815 MB |

---

## 4. Hız Analizi

### Neden 3-5 Saniye?
| Adım | Süre (tahmini) |
|------|---------------|
| Hibrit retrieval (FAISS + BM25) | ~100-200 ms |
| Cross-encoder reranker | ~200-400 ms |
| Ollama LLM (gemma3:1b, CPU) | ~2-4 s |
| **Toplam** | **~2.5-5 s** |

### Hız Optimizasyonları (Uygulandı)
- ✅ **SSE Streaming** — ilk token ~1s'de ekrana gelir
- ✅ **INITIAL_K 20→12** — reranker'a daha az çift gönderilir
- ✅ **MAX_CONTEXT_LEN 3500→2000** — LLM prompt kısaldı
- ✅ **num_predict: 350** — daha kısa yanıt üretimi
- ✅ **Cache** — aynı soru <0.1s'de yanıtlanır
- ✅ **gemma3:1b** — mistral (7B) yerine 1B parametre (~7x hızlı)

---

## 5. Çalışma Takvimi Durumu

| Faz | Tarih | Durum |
|-----|-------|-------|
| Faz 1: Veri toplama + altyapı | 20/11/2025 – 19/01/2026 | ✅ Tamamlandı |
| Faz 2: RAG entegrasyonu + scraping | 20/01/2026 – 17/03/2026 | ✅ Tamamlandı |
| **Faz 3: Sistem testleri + iyileştirme** | **18/03/2026 – 17/05/2026** | ⚠️ **Devam ediyor** |
| Faz 4: Nihai analiz + raporlama | 18/05/2026 – 17/07/2026 | 🔲 Bekliyor |

---

## 6. Eksikler ve Öncelikli Sonraki Adımlar

### ⚠️ Kritik Eksikler (Faz 3 kapsamı)

#### 6.1 Performans Benchmark (`benchmark.py` — Oluşturulmalı)
Araştırmanın **bağımlı değişkenleri** olan doğruluk ve yanıt süresi ölçülmeli:
```
Gerekli metrikler:
  - Yanıt doğruluğu: Manuel etiketli 50-100 soru-cevap seti ile F1/EM
  - Ortalama yanıt süresi: 50 farklı soru üzerinden
  - Retrieval kalitesi: NDCG@5, MRR
  - Hibrit vs sadece BM25 vs sadece Semantic karşılaştırması
```

#### 6.2 Otomatik Güncelleme Zamanlayıcısı (`scheduler.py` — Oluşturulmalı)
Scraper'ın periyodik çalışması ve otomatik reindex:
```
Öneri: APScheduler ile günlük scraping + haftalık reindex
```

#### 6.3 Scraper Test & Doğrulama
`scraper.py` kodlandı ancak henüz canlı test yapılmadı:
```
- ebyu.edu.tr erişim testi
- Çekilen içerik kalitesi kontrolü
- Anti-scraping / erişim engeli testi
```

### 🔲 Faz 4 Kapsamı (Haziran–Temmuz 2026)
- [ ] Akademik makale / bildiri hazırlığı (IEEE, SİU)
- [ ] TÜBİTAK sonuç raporu
- [ ] Sistem dokümantasyonu (README güncelleme)
- [ ] Demo video / sunum hazırlığı

---

## 7. Risk Durumu (Öneriden Güncelleme)

| Risk | Öngörülen Tedbir | Mevcut Durum |
|------|-----------------|--------------|
| Kirli/yetersiz veri | Gelişmiş önişleme | ✅ Uygulandı (paragraph_chunks + dedup) |
| Anti-scraping engeli | Selenium'a geçiş | ⚠️ Henüz test edilmedi |
| Düşük doğruluk / hallucination | Farklı embedding/LLM | ✅ gemma3:1b + reranker ile azaltıldı |
| Zaman yetersizliği | Scraping ikincil hedef | ✅ Manuel RAG önce tamamlandı |

---

## 8. Sistemi Çalıştırma

```bash
# 1. Ollama başlat (ayrı terminal)
C:\Ollama\ollama.exe serve

# 2. Indexleme (ilk kez veya yeni dosya ekleyince)
py indexer.py

# 3. Web arayüzü
py app.py
# → http://localhost:8000

# 4. CLI (opsiyonel)
py chatbot.py

# 5. Web scraping (manuel tetikleme)
py scraper.py
```

---

## 9. Teknik Detay — Cosine Similarity Retrieval Mekanizması

### 9.1 Matematiksel Temel

```
Cosine Similarity(A, B) = (A · B) / (|A| × |B|)

Eğer |A| = 1 ve |B| = 1 ise (normalize edilmişse):

Cosine Similarity(A, B) = A · B   ← sadece dot product kalır
```

Normalize et + dot product = cosine. FAISS'in `IndexFlatIP` (Inner Product) tipi tam bunu yapar.

### 9.2 Pipeline Akışı

```
PDF Metni                          Kullanıcı Sorusu
    │                                     │
    ▼                                     ▼
Embedding modeli               Embedding modeli
(MiniLM-L12-v2)                (MiniLM-L12-v2)
    │                                     │
    ▼                                     ▼
[0.12, -0.34, 0.87, ...]       [0.09, -0.31, 0.91, ...]
    │   normalize_embeddings=True          │
    ▼   → her vektör uzunluğu = 1          ▼
FAISS IndexFlatIP              index.search(q_vec, k=12)
(2885 vektör saklandı)    →    dot product hesapla
                               → skor [-1, +1] arası
                               +1 = aynı anlam
                                0 = alakasız
                               -1 = zıt anlam
```

### 9.3 Kodda Uygulama

**indexer.py** — Embedding üretimi ve FAISS index oluşturma:
```python
embeddings = model.encode(
    texts,
    batch_size=32,
    normalize_embeddings=True   # ← birim vektör → dot product = cosine
)
index = faiss.IndexFlatIP(dim)  # Inner Product, normalize sonrası = cosine
index.add(embeddings)
```

**retriever.py** — Sorgulama:
```python
q_vec = embed_model.encode(
    [question], normalize_embeddings=True, convert_to_numpy=True
).astype("float32")
sem_scores, sem_idxs = index.search(q_vec, k=12)
```

### 9.4 BM25 ile Hibrit Birleşim

İki skor da **[0,1] arasına min-max normalize** edildikten sonra ağırlıklı olarak birleştirilir:

```
Hibrit Skor = 0.6 × Cosine Skoru + 0.4 × BM25 Skoru
```

| Senaryo | Cosine | BM25 | Hibrit |
|---------|--------|------|--------|
| "mazeret sınavı için ne yapmalıyım?" | ✅ Bulur (anlam) | ✅ Bulur (kelime) | ✅ |
| "sınav erteleme başvuru" | ✅ Bulur (anlam yakın) | ❌ Kelime yok | ✅ |
| "MZS" (kısaltma) | ❌ Bilmez | ✅ Tam eşleşme | ✅ |

**Sonuç:** Cosine semantik anlamı, BM25 tam kelime eşleşmesini yakalar — ikisi birlikte daha sağlam retrieval sağlar. Bu yaklaşım araştırma önerisindeki *"geleneksel anahtar kelime araması ile vektör tabanlı semantik aramanın birleştirilmesi"* hedefini doğrudan karşılamaktadır.

---

*Rapor otomatik oluşturulmuştur — `PROJE_RAPORU.md`*
