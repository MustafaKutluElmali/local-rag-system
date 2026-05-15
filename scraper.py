"""
scraper.py
----------
Web Scraping Modülü — Araştırma Önerisi Faz 2

Erzincan Binali Yıldırım Üniversitesi web sitesinden duyuru ve haberler çeker.
Sadece değişen/yeni içerikleri raw_data/ klasörüne kaydeder (hash karşılaştırma).

Kullanım:
    python scraper.py
"""

import requests
from bs4 import BeautifulSoup
import os
import re
import json
import time
import hashlib
from pathlib import Path
from datetime import datetime
from urllib.parse import urljoin, urlparse

# ── Ayarlar ──────────────────────────────────────────────────────────────────
OUTPUT_DIR  = "raw_data"
META_FILE   = "scraped_meta.json"   # Takip dosyası (URL → hash)
DELAY       = 1.5                   # İstekler arası bekleme (saniye)
TIMEOUT     = 12
MAX_LINKS   = 30                    # Her listeden max kaç detay link çekilsin
MIN_TEXT    = 150                   # Bu karakterden kısa metinleri atla

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "tr-TR,tr;q=0.9,en;q=0.8",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

# Hedef sayfalar — kolayca genişletilebilir
SCRAPE_TARGETS = [
    {"url": "https://www.ebyu.edu.tr/duyurular/",          "label": "duyurular"},
    {"url": "https://www.ebyu.edu.tr/haberler/",           "label": "haberler"},
    {"url": "https://www.ebyu.edu.tr/akademik/",           "label": "akademik"},
    {"url": "https://ogrenci.ebyu.edu.tr/",                "label": "ogrenci_isleri"},
    {"url": "https://www.ebyu.edu.tr/birimler/",           "label": "birimler"},
]
# ─────────────────────────────────────────────────────────────────────────────


def _load_meta() -> dict:
    if os.path.exists(META_FILE):
        with open(META_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_meta(meta: dict):
    with open(META_FILE, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def _url_id(url: str) -> str:
    return hashlib.md5(url.encode()).hexdigest()[:12]


def _content_hash(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


def _clean(text: str) -> str:
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def _fetch(url: str) -> BeautifulSoup | None:
    try:
        r = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
        r.raise_for_status()
        r.encoding = r.apparent_encoding or "utf-8"
        return BeautifulSoup(r.text, "html.parser")
    except requests.RequestException as e:
        return None


def _extract_text(soup: BeautifulSoup) -> str:
    """Sayfadan anlamlı metin çıkartır. Birden fazla selector dener."""
    for tag in soup(["script", "style", "nav", "footer", "header",
                     "aside", "iframe", "noscript", "form"]):
        tag.decompose()

    # Sıraya göre dene — ilk 150+ karakter içeren kazanır
    selectors = [
        "main", "article",
        "#content", ".content", "#icerik", ".icerik",
        ".entry-content", ".page-content", ".haber-icerik",
        ".duyuru-icerik", ".col-md-9", ".col-lg-9",
        ".main-content", "#main", ".post-content", "body",
    ]
    for sel in selectors:
        el = soup.select_one(sel)
        if el:
            txt = _clean(el.get_text(separator="\n"))
            if len(txt) >= MIN_TEXT:
                return txt
    return ""


def _get_detail_links(soup: BeautifulSoup, base_url: str) -> list[str]:
    """Listeme sayfasındaki detay linklerini toplar."""
    domain = urlparse(base_url).netloc
    links: set[str] = set()

    for a in soup.find_all("a", href=True):
        full = urljoin(base_url, a["href"])
        p    = urlparse(full)
        if p.scheme in ("http", "https") and p.netloc == domain:
            # Dosya uzantılarını ve anchor-only linkleri atla
            if not re.search(r'\.(pdf|docx?|xlsx?|pptx?|png|jpg|gif|zip|mp4|rar)$',
                             p.path, re.I):
                if p.path not in ("/", "") and full != base_url:
                    links.add(full)

    return list(links)[:MAX_LINKS]


def _save_text(text: str, url: str, label: str, meta: dict) -> bool:
    """Metni kaydet. Değişmemişse False döner."""
    uid   = _url_id(url)
    chash = _content_hash(text)

    if meta.get(uid, {}).get("hash") == chash:
        return False   # Değişmemiş

    fname = f"scraped_{label}_{uid}.txt"
    fpath = os.path.join(OUTPUT_DIR, fname)
    with open(fpath, "w", encoding="utf-8") as f:
        header = (
            f"Kaynak: {url}\n"
            f"Tarih: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
            f"Etiket: {label}\n\n"
        )
        f.write(header + text)

    meta[uid] = {"url": url, "hash": chash, "file": fname, "label": label}
    return True


def _scrape_target(target: dict, meta: dict, verbose: bool) -> int:
    url, label = target["url"], target["label"]
    saved = 0

    if verbose:
        print(f"\n  [{label}] → {url}")

    soup = _fetch(url)
    if not soup:
        if verbose:
            print("    ✗ Erişilemedi")
        return 0

    # Ana sayfa metnini kaydet
    text = _extract_text(soup)
    if text and _save_text(text, url, label, meta):
        saved += 1
        if verbose:
            print(f"    ✓ Ana sayfa")
    elif verbose:
        print(f"    → Ana sayfa değişmemiş")

    # Detay linkleri
    links = _get_detail_links(soup, url)
    if verbose and links:
        print(f"    {len(links)} detay link işleniyor...")

    for link in links:
        time.sleep(DELAY)
        dsoup = _fetch(link)
        if not dsoup:
            continue
        dtext = _extract_text(dsoup)
        if dtext and _save_text(dtext, link, label, meta):
            saved += 1
            if verbose:
                print(f"      ✓ {link[-60:]}")

    return saved


def run_scraper(verbose: bool = True) -> dict:
    """Tüm hedefleri scrape eder. Sonuç sözlüğü döner."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    meta  = _load_meta()
    total = 0
    errors = 0

    if verbose:
        print("=" * 60)
        print("  Web Scraping Modülü Başlatıldı")
        print(f"  {len(SCRAPE_TARGETS)} hedef kaynak")
        print("=" * 60)

    for target in SCRAPE_TARGETS:
        try:
            n = _scrape_target(target, meta, verbose)
            total += n
        except Exception as e:
            errors += 1
            if verbose:
                print(f"  ✗ HATA ({target['label']}): {e}")

    _save_meta(meta)

    result = {
        "new_files":     total,
        "errors":        errors,
        "total_tracked": len(meta),
    }

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"  ✅ Tamamlandı: {total} yeni/güncel dosya")
        print(f"  Toplam takip edilen URL: {len(meta)}")
        if errors:
            print(f"  ⚠  {errors} hata oluştu")
        print("=" * 60)

    return result


if __name__ == "__main__":
    run_scraper(verbose=True)
