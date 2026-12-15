import json
import math
import os
import time
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import requests
import yfinance as yf

TR_TZ = timezone(timedelta(hours=3))
MAX_HISTORY_DAYS = 7

FALLBACK_TICKERS = [
    "THYAO", "GARAN", "AKBNK", "ISCTR", "YKBNK", "KCHOL", "SAHOL",
    "TUPRS", "ASELS", "SISE", "BIMAS", "EREGL", "FROTO", "TOASO",
    "TCELL", "TTKOM", "PGSUS", "ENKAI", "SASA", "HEKTS", "MIATK",
    "ASTOR", "KONTR", "ARDYZ", "RYSAS", "MGROS", "AEFES", "PETKM"
]

def safe_round(val, digits=2):
    if val is None:
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, digits)
    except Exception:
        return None

def fetch_bist_fundamentals():
    """Tüm BIST hisselerini sektör, F/K ve PD/DD verileriyle tek seferde çeker."""
    url = "https://scanner.tradingview.com/turkey/scan"
    payload = {
        "filter": [{"left": "type", "operation": "in_range", "right": ["stock"]}],
        "columns": ["name", "sector", "price_earnings_ttm", "price_book_ratio"],
        "range": [0, 1000]
    }
    fundamentals = {}
    try:
        res = requests.post(url, json=payload, timeout=20)
        res.raise_for_status()
        data = res.json().get("data", [])
        for item in data:
            d = item.get("d", [])
            if not d or not d[0]:
                continue
            ticker = str(d[0]).strip().upper()
            fundamentals[ticker] = {
                "sector": d[1] if d[1] else "Diğer",
                "pe": safe_round(d[2], 2),
                "pb": safe_round(d[3], 2)
            }
        if len(fundamentals) > 100:
            print(f"Otomatik olarak {len(fundamentals)} BIST hissesi ve temel verileri çekildi.")
            return fundamentals
    except Exception as e:
        print(f"Otomatik liste alınamadı, yedek liste kullanılacak: {e}")

    return {t: {"sector": "Diğer", "pe": None, "pb": None} for t in FALLBACK_TICKERS}

def get_bist100_weekly_change():
    """BIST 100 endeksinin haftalık değişimini hesaplar (Göreceli Güç için)."""
    try:
        df = yf.download("XU100.IS", period="1mo", interval="1d", progress=False, auto_adjust=True)
        close = df["Close"].dropna()
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        if len(close) >= 6:
            return float(((close.iloc[-1] - close.iloc[-6]) / close.iloc[-6]) * 100)
    except Exception as e:
        print(f"XU100 verisi alınamadı: {e}")
    return 0.0

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1/period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def calculate_momentum_score(daily_chg, weekly_chg, rs_weekly, rvol, close_pos, rsi, above_ema20, squeeze):
    """Faz 2 gelişmiş momentum ve anomali skoru (0-100)"""
    score = 50.0
    score += np.clip(daily_chg * 2.2, -18, 18)
    score += np.clip(weekly_chg * 0.6, -12, 12)
    score += np.clip(rs_weekly * 0.6, -10, 10)
    if rvol >= 1.5:
        score += min((rvol - 1.0) * 5.5, 14)
    score += (close_pos - 0.5) * 18
    if above_ema20:
        score += 4
    if 55 <= rsi <= 75:
        score += 4
    if squeeze and daily_chg > 0:
        score += 5
    return round(float(np.clip(score, 0, 100)), 1)

def save_archive(output, tr_now):
    """Günlük tarama sonucunu arşivler ve sadece son 7 iş gününü tutar."""
    history_dir = os.path.join("data", "history")
    os.makedirs(history_dir, exist_ok=True)

    today_str = tr_now.strftime("%Y-%m-%d")
    today_path = os.path.join(history_dir, f"{today_str}.json")
    with open(today_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    all_files = sorted(
        [fn for fn in os.listdir(history_dir) if fn.endswith(".json")],
        reverse=True
    )

    for old_file in all_files[MAX_HISTORY_DAYS:]:
        try:
            os.remove(os.path.join(history_dir, old_file))
        except Exception:
            pass

    kept_dates = [fn.replace(".json", "") for fn in all_files[:MAX_HISTORY_DAYS]]
    with open(os.path.join("data", "history_index.json"), "w", encoding="utf-8") as f:
        json.dump({"dates": kept_dates}, f, ensure_ascii=False, indent=2)

    print(f"Arşiv güncellendi. Kayıtlı günler: {kept_dates}")

def run_scan():
    fundamentals = fetch_bist_fundamentals()
    tickers = sorted(list(fundamentals.keys()))
    xu100_weekly = get_bist100_weekly_change()
    print(f"BIST 100 Haftalık Değişim: %{xu100_weekly:.2f}")

    results = []
    batch_size = 100

    for i in range(0, len(tickers), batch_size):
        batch = tickers[i:i + batch_size]
        yf_symbols = [f"{t}.IS" for t in batch]
        print(f"Paket {i // batch_size + 1}: {len(yf_symbols)} hisse taranıyor...")

        try:
            raw_data = yf.download(
                yf_symbols,
                period="1y",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False
            )
        except Exception as e:
            print(f"Paket indirme hatası: {e}")
            continue

        for ticker in batch:
            symbol = f"{ticker}.IS"
            try:
                if len(yf_symbols) > 1:
                    if symbol not in raw_data.columns.get_level_values(0):
                        continue
                    df = raw_data[symbol].dropna()
                else:
                    df = raw_data.dropna()

                if len(df) < 30:
                    continue

                close = df["Close"]
                high = df["High"]
                low = df["Low"]
                volume = df["Volume"]

                last_close = float(close.iloc[-1])
                prev_close = float(close.iloc[-2])
                if prev_close <= 0:
                    continue

                week_ago_close = float(close.iloc[-6]) if len(close) >= 6 else prev_close
                daily_chg = ((last_close - prev_close) / prev_close) * 100
                weekly_chg = ((last_close - week_ago_close) / week_ago_close) * 100
                rs_weekly = weekly_chg - xu100_weekly

                avg_vol_20 = float(volume.iloc[-21:-1].mean())
                last_vol = float(volume.iloc[-1])
                rvol = round(last_vol / avg_vol_20, 2) if avg_vol_20 > 0 else 0.0

                day_range = float(high.iloc[-1] - low.iloc[-1])
                close_pos = round(float((last_close - low.iloc[-1]) / day_range), 2) if day_range > 0 else 0.5

                ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
                ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
                rsi_val = float(calculate_rsi(close).iloc[-1])
                rsi_val = round(rsi_val, 1) if not np.isnan(rsi_val) else 50.0

                sma20 = close.rolling(20).mean()
                std20 = close.rolling(20).std()
                bb_width = ((4 * std20) / sma20).dropna()
                is_squeeze = False
                if len(bb_width) >= 20:
                    current_bb = float(bb_width.iloc[-1])
                    bb_percentile = float(np.percentile(bb_width.tail(60), 20))
                    is_squeeze = current_bb <= bb_percentile and current_bb < 0.14

                high_52w = float(high.max())
                dist_52w = ((last_close - high_52w) / high_52w) * 100 if high_52w > 0 else 0.0

                above_ema20 = last_close > ema20
                above_ema50 = last_close > ema50

                fund = fundamentals.get(ticker, {})
                pe = fund.get("pe")
                pb = fund.get("pb")
                sector = fund.get("sector", "Diğer")

                mom_score = calculate_momentum_score(
                    daily_chg, weekly_chg, rs_weekly, rvol, close_pos, rsi_val, above_ema20, is_squeeze
                )

                tags = []
                if daily_chg >= 4.0 and rvol >= 1.8 and close_pos >= 0.85:
                    tags.append("Tavan Adayı")
                if daily_chg <= -4.0 and rvol >= 1.8 and close_pos <= 0.15:
                    tags.append("Taban Riski")
                if rvol >= 2.5:
                    tags.append("Hacim Patlaması")
                if is_squeeze:
                    tags.append("Sıkışma")
                if rs_weekly >= 5.0 and above_ema20:
                    tags.append("Endeks Üstü")
                if pe is not None and 0 < pe <= 15 and pb is not None and 0 < pb <= 2.5 and mom_score >= 60:
                    tags.append("Ucuz & Güçlü")

                results.append({
                    "ticker": ticker,
                    "sector": sector,
                    "price": round(last_close, 2),
                    "daily_chg": round(daily_chg, 2),
                    "weekly_chg": round(weekly_chg, 2),
                    "rs_weekly": round(rs_weekly, 2),
                    "rvol": rvol,
                    "close_pos": close_pos,
                    "rsi": rsi_val,
                    "dist_52w": round(dist_52w, 1),
                    "pe": pe,
                    "pb": pb,
                    "above_ema20": above_ema20,
                    "above_ema50": above_ema50,
                    "is_squeeze": is_squeeze,
                    "momentum_score": mom_score,
                    "volume_tl_m": round((last_vol * last_close) / 1_000_000, 1),
                    "tags": tags
                })
            except Exception:
                continue

        time.sleep(1)

    results.sort(key=lambda x: x["momentum_score"], reverse=True)

    tr_now = datetime.now(TR_TZ)
    output = {
        "updated_at": tr_now.strftime("%Y-%m-%d %H:%M"),
        "xu100_weekly": round(xu100_weekly, 2),
        "total_scanned": len(results),
        "stocks": results
    }

    os.makedirs("data", exist_ok=True)
    with open("data/bist_data.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    save_archive(output, tr_now)
    print(f"Tamamlandı! {len(results)} hisse kaydedildi.")

if __name__ == "__main__":
    run_scan()
