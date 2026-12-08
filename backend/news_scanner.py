import json
import os
import re
import xml.etree.ElementTree as ET
from datetime import datetime
from urllib.parse import quote
import requests

# Haber kaynakları (Google News Türkiye - BIST & KAP odaklı)
QUERIES = [
    "KAP bildirimi yeni iş ilişkisi OR ihale OR sözleşme",
    "KAP bildirimi bedelsiz OR temettü OR pay geri alım",
    "KAP bildirimi bedelli OR brüt takas OR tedbir",
    "Borsa İstanbul hisse haberleri"
]

POSITIVE_KEYWORDS = [
    "yeni iş ilişkisi", "ihale", "sözleşme", "bedelsiz", "geri alım",
    "temettü", "yatırım teşvik", "rekor", "kapasite artışı", "anlaşma",
    "kâr artışı", "kar artışı", "ortaklık", "sipariş", "hedef fiyat",
    "onaylandı", "devreye alındı", "üretim artışı"
]

NEGATIVE_KEYWORDS = [
    "bedelli", "ceza", "tedbir", "brüt takas", "durdurma", "zarar",
    "dava", "pay satışı", "kredili işlem yasağı", "iptal", "fesih",
    "uyarı", "düşüş", "satış baskısı", "emir paketi"
]

def load_known_tickers():
    """Mevcut bist_data.json dosyasından tüm BIST hisse kodlarını okur."""
    if os.path.exists("data/bist_data.json"):
        try:
            with open("data/bist_data.json", "r", encoding="utf-8") as f:
                data = json.load(f)
                return {s["ticker"] for s in data.get("stocks", []) if s.get("ticker")}
        except Exception:
            pass
    return set()

def analyze_sentiment(text):
    lower = text.lower()
    pos_hits = [kw for kw in POSITIVE_KEYWORDS if kw in lower]
    neg_hits = [kw for kw in NEGATIVE_KEYWORDS if kw in lower]

    if len(pos_hits) > len(neg_hits):
        return "Pozitif", pos_hits[:3]
    elif len(neg_hits) > len(pos_hits):
        return "Negatif", neg_hits[:3]
    return "Nötr", (pos_hits + neg_hits)[:2]

def extract_tickers(text, known_tickers):
    if not known_tickers:
        return []
    words = re.findall(r'\b[A-Z]{4,5}\b', text.upper())
    found = [w for w in words if w in known_tickers]
    return sorted(list(set(found)))

def fetch_news():
    known_tickers = load_known_tickers()
    seen_titles = set()
    news_items = []

    headers = {"User-Agent": "Mozilla/5.0"}

    for q in QUERIES:
        url = f"https://news.google.com/rss/search?q={quote(q)}+when:3d&hl=tr&gl=TR&ceid=TR:tr"
        try:
            res = requests.get(url, headers=headers, timeout=15)
            res.raise_for_status()
            root = ET.fromstring(res.content)

            for item in root.findall(".//item")[:20]:
                title_el = item.find("title")
                link_el = item.find("link")
                pub_el = item.find("pubDate")
                source_el = item.find("source")

                if title_el is None or not title_el.text:
                    continue

                raw_title = title_el.text.strip()
                # Başlık sonundaki " - Kaynak Adı" kısmını temizle
                clean_title = raw_title.rsplit(" - ", 1)[0].strip()

                if clean_title in seen_titles:
                    continue
                seen_titles.add(clean_title)

                sentiment, matched_keywords = analyze_sentiment(clean_title)
                tickers = extract_tickers(clean_title, known_tickers)

                news_items.append({
                    "title": clean_title,
                    "link": link_el.text.strip() if link_el is not None and link_el.text else "#",
                    "source": source_el.text.strip() if source_el is not None and source_el.text else "Haber",
                    "published": pub_el.text.strip()[:22] if pub_el is not None and pub_el.text else "",
                    "sentiment": sentiment,
                    "keywords": matched_keywords,
                    "tickers": tickers
                })
        except Exception as e:
            print(f"Haber çekilirken hata ({q}): {e}")

    # Önce Pozitif ve Negatif katalizörleri, sonra Nötr haberleri sırala
    priority = {"Pozitif": 0, "Negatif": 1, "Nötr": 2}
    news_items.sort(key=lambda x: (priority.get(x["sentiment"], 2), -len(x["tickers"])))

    output = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "total_news": len(news_items),
        "news": news_items[:60]
    }

    os.makedirs("data", exist_ok=True)
    with open("data/bist_news.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"Tamamlandı! {len(output['news'])} haber data/bist_news.json dosyasına kaydedildi.")

if __name__ == "__main__":
    fetch_news()
