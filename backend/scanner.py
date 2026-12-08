import json
import os
from datetime import datetime
import numpy as np
import pandas as pd
import yfinance as yf

# Test için örnek liste (tickers.txt varsa oradan okur)
DEFAULT_TICKERS = [
    "THYAO", "GARAN", "AKBNK", "ISCTR", "YKBNK", "KCHOL", "SAHOL",
    "TUPRS", "ASELS", "SISE", "BIMAS", "EREGL", "FROTO", "TOASO",
    "TCELL", "TTKOM", "PGSUS", "ENKAI", "SASA", "HEKTS", "MIATK",
    "ASTOR", "KONTR", "ARDYZ", "RYSAS", "MGROS", "AEFES", "PETKM"
]

def load_tickers(filepath="backend/tickers.txt"):
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            return [line.strip().upper() for line in f if line.strip()]
    return DEFAULT_TICKERS

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1/period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def calculate_momentum_score(daily_chg, weekly_chg, rvol, close_pos, rsi, above_ema20):
    """Faz 1 başlangıç momentum skoru (0-100 arası)"""
    score = 50.0
    score += np.clip(daily_chg * 2.5, -20, 20)      # Günlük ivme
    score += np.clip(weekly_chg * 0.8, -15, 15)     # Haftalık trend
    if rvol >= 1.5:
        score += min((rvol - 1.0) * 6, 15)          # Hacim patlaması bonusu
    score += (close_pos - 0.5) * 20                 # Kapanış gücü (-10 ile +10)
    if above_ema20:
        score += 5
    if 55 <= rsi <= 75:
        score += 5                                  # Sağlıklı güçlü bölge
    return round(float(np.clip(score, 0, 100)), 1)

def run_scan():
    tickers = load_tickers()
    yf_symbols = [f"{t}.IS" for t in tickers]

    print(f"{len(yf_symbols)} hisse için veriler çekiliyor...")
    raw_data = yf.download(
        yf_symbols,
        period="6mo",
        interval="1d",
        group_by="ticker",
        auto_adjust=True,
        threads=True,
        progress=False
    )

    results = []
    for ticker in tickers:
        symbol = f"{ticker}.IS"
        try:
            df = raw_data[symbol].dropna() if len(yf_symbols) > 1 else raw_data.dropna()
            if len(df) < 25:
                continue

            close = df["Close"]
            high = df["High"]
            low = df["Low"]
            volume = df["Volume"]

            last_close = float(close.iloc[-1])
            prev_close = float(close.iloc[-2])
            week_ago_close = float(close.iloc[-6]) if len(close) >= 6 else prev_close

            daily_chg = ((last_close - prev_close) / prev_close) * 100
            weekly_chg = ((last_close - week_ago_close) / week_ago_close) * 100

            avg_vol_20 = float(volume.iloc[-21:-1].mean())
            last_vol = float(volume.iloc[-1])
            rvol = round(last_vol / avg_vol_20, 2) if avg_vol_20 > 0 else 0.0

            day_range = float(high.iloc[-1] - low.iloc[-1])
            close_pos = round(float((last_close - low.iloc[-1]) / day_range), 2) if day_range > 0 else 0.5

            ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
            ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
            rsi_val = float(calculate_rsi(close).iloc[-1])
            rsi_val = round(rsi_val, 1) if not np.isnan(rsi_val) else 50.0

            above_ema20 = last_close > ema20
            above_ema50 = last_close > ema50

            mom_score = calculate_momentum_score(
                daily_chg, weekly_chg, rvol, close_pos, rsi_val, above_ema20
            )

            # Otomatik etiketler
            tags = []
            if daily_chg >= 4.0 and rvol >= 1.8 and close_pos >= 0.85:
                tags.append("Tavan Adayı / Güçlü Alım")
            if daily_chg <= -4.0 and rvol >= 1.8 and close_pos <= 0.15:
                tags.append("Taban Riski / Sert Satış")
            if rvol >= 2.5:
                tags.append("Hacim Patlaması")
            if above_ema20 and above_ema50 and 50 <= rsi_val <= 70:
                tags.append("Sağlıklı Trend")

            results.append({
                "ticker": ticker,
                "price": round(last_close, 2),
                "daily_chg": round(daily_chg, 2),
                "weekly_chg": round(weekly_chg, 2),
                "rvol": rvol,
                "close_pos": close_pos,
                "rsi": rsi_val,
                "above_ema20": above_ema20,
                "above_ema50": above_ema50,
                "momentum_score": mom_score,
                "volume_tl_m": round((last_vol * last_close) / 1_000_000, 1),
                "tags": tags
            })
        except Exception as e:
            print(f"{ticker} işlenirken hata: {e}")

    # Momentum skoruna göre büyükten küçüğe sırala
    results.sort(key=lambda x: x["momentum_score"], reverse=True)

    output = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "total_scanned": len(results),
        "stocks": results
    }

    os.makedirs("data", exist_ok=True)
    with open("data/bist_data.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"Tamamlandı! {len(results)} hisse data/bist_data.json dosyasına kaydedildi.")

if __name__ == "__main__":
    run_scan()
