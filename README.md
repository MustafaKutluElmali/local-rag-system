# RAG Chatbot — Kurulum ve Kullanım Rehberi

---

## Bu Sistem Nasıl Çalışır?

```
PDF'ler  →  Metin çıkar  →  Parçalara böl  →  Vektöre çevir  →  FAISS'e kaydet
                                                                        ↓
Kullanıcı sorusu  →  Vektöre çevir  →  FAISS'te ara  →  En yakın 5 parçayı bul
                                                                        ↓
                                             MiniLM QA modeli cevabı üretir
```

Kısaca:
- **indexer.py** → PDF'leri hazırlar, bir kere çalıştırırsınız
- **chatbot.py** → Sorularınızı cevaplar, her seferinde kullanırsınız

---

## ADIM 1 — Python Kurulumu

Python 3.10 veya 3.11 kullanmanız gerekiyor.

1. [https://www.python.org/downloads/](https://www.python.org/downloads/) adresine gidin
2. **Python 3.11.x** indirin ve kurun
3. Kurulum sırasında **"Add Python to PATH"** seçeneğini mutlaka işaretleyin

Kurulumu doğrulamak için komut satırını (CMD) açıp yazın:
```
python --version
```
`Python 3.11.x` gibi bir çıktı görmelisiniz.

---

## ADIM 2 — Proje Klasörünü Hazırlayın

Masaüstünde veya istediğiniz bir yerde `rag_chatbot` adında bir klasör oluşturun.
İçine şu dosyaları koyun (size verildi):

```
rag_chatbot/
├── indexer.py
├── chatbot.py
├── requirements.txt
└── raw_data/          ← Bu klasörü siz oluşturun, PDF'leri buraya koyun
```

`raw_data` klasörünü oluşturmak için:
- Windows: `rag_chatbot` klasörünün içinde sağ tık → Yeni Klasör → `raw_data`
- Veya CMD'de: `mkdir raw_data`

---

## ADIM 3 — Sanal Ortam Oluşturun (Önerilen)

Bu adım zorunlu değil ama kütüphanelerin sisteminize karışmaması için tavsiye edilir.

CMD'yi açın, proje klasörüne gidin:
```
cd C:\Users\KULLANICI_ADINIZ\Desktop\rag_chatbot
```

Sanal ortam oluşturun:
```
python -m venv venv
```

Sanal ortamı aktif edin:
```
venv\Scripts\activate
```

Aktif olunca komut satırınızın başında `(venv)` görünür.

---

## ADIM 4 — Kütüphaneleri Kurun

Sanal ortam aktifken şu komutu çalıştırın:
```
pip install -r requirements.txt
```

Bu işlem **5–15 dakika** sürebilir (modeller de indirilecek, toplam ~2 GB).
İnternet bağlantınızın açık olduğundan emin olun.

> **Not:** "ERROR" içeren bir satır görürseniz şunu deneyin:
> ```
> pip install --upgrade pip
> pip install -r requirements.txt
> ```

---

## ADIM 5 — PDF'lerinizi Ekleyin

Cevap almak istediğiniz PDF dosyalarını `raw_data/` klasörüne kopyalayın.

Örnek:
```
raw_data/
├── kitap.pdf
├── rapor.pdf
└── belge.pdf
```

---

## ADIM 6 — İndexlemeyi Çalıştırın

```
python indexer.py
```

Çıktı şuna benzeyecek:
```
==============================================================
  RAG İndexleyici Başlatıldı
==============================================================

Bulunan PDF dosyaları (2 adet):
  - kitap.pdf
  - rapor.pdf

Model yükleniyor...  ✓
  İşleniyor: kitap.pdf ...  143 chunk ✓
  İşleniyor: rapor.pdf ...   87 chunk ✓

Toplam chunk sayısı: 230
Chunk'lar vektöre çevriliyor...
FAISS index oluşturuluyor...

Index kaydedildi  → faiss_index.bin
Chunk'lar kaydedildi → chunks.pkl

✅ İndexleme tamamlandı!
```

Bu adımı **sadece yeni PDF ekleyince** tekrar çalıştırmanız gerekir.

---

## ADIM 7 — Chatbot'u Başlatın

```
python chatbot.py
```

Çıktı:
```
==============================================================
  RAG Chatbot Hazır  |  Çıkmak için 'q' yazın
==============================================================

Soru:
```

Artık PDF'lerinizle ilgili sorular sorabilirsiniz!

Örnek:
```
Soru: Projenin toplam bütçesi nedir?

Cevap : 2.5 milyon TL
Güven : 87%  |  Süre: 3.2s
```

---

## Günlük Kullanım (Kısaca)

Her gün chatbot kullanmak için sadece şunları yapın:

```
cd C:\...\rag_chatbot
venv\Scripts\activate
python chatbot.py
```

Yeni PDF ekleyince:
```
python indexer.py   ← Bir kere çalıştır
python chatbot.py   ← Sonra normal kullan
```

---

## Sık Karşılaşılan Sorunlar

### "pip install" sırasında hata
```
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

### "faiss_index.bin bulunamadı" hatası
→ `python indexer.py` çalıştırmayı unuttunuz.

### "raw_data içinde PDF yok" hatası
→ PDF'lerin `raw_data/` klasörünün **içinde** olduğundan emin olun.

### Cevaplar Türkçe değil
→ Model Türkçeyi destekliyor ancak PDF içeriği ne dildeyse cevaplar o dilde gelir.
   Sorunuzu PDF'teki dilde sormayı deneyin.

### Güven skoru sürekli düşük (< 20%)
→ Soruyu farklı kelimelerle sormayı deneyin.
→ PDF'lerin okunabilir (taranmış/görsel değil, gerçek metin) olduğunu kontrol edin.

---

## Sistem Gereksinimleri

| Özellik | Minimum | Önerilen |
|---------|---------|---------|
| RAM | 4 GB | 8 GB |
| Disk | 5 GB (model dosyaları) | 10 GB |
| Python | 3.10 | 3.11 |
| İşletim Sistemi | Windows 10+ / Ubuntu 20.04+ / macOS 12+ |

---

## Kullanılan Modeller

| Model | Amaç | Boyut |
|-------|------|-------|
| `paraphrase-multilingual-MiniLM-L12-v2` | Metni vektöre çevirmek (Türkçe dahil) | ~120 MB |
| `deepset/xlm-roberta-large-squad2` | Soru-cevap (çok dilli) | ~1.1 GB |
| FAISS (CPU) | Vektör arama | — |
