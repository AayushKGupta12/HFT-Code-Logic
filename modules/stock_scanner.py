# =============================================================
#  stock_scanner.py  —  VOLATILE STOCK SCANNER
#  📁 Place in: stock_predictor/modules/stock_scanner.py
#  Scans Nifty200, scores each stock on volatility,
#  returns top N for next-day prediction.
# =============================================================

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import warnings
warnings.filterwarnings("ignore")

from config import (
    NIFTY200, TOP_N_STOCKS, VERBOSE,
    CAPITAL
)

# ─── Helpers ─────────────────────────────────────────────────

def nse(symbol):
    """Add .NS suffix for yfinance NSE lookup."""
    return f"{symbol}.NS"

def log(tag, msg):
    if VERBOSE:
        print(f"  [{tag}] {msg}")

def header(title):
    print("\n" + "═" * 60)
    print(f"  {title}")
    print("═" * 60)

def divider():
    print("  " + "─" * 56)


# ─── Step 1 — Bulk data fetch ─────────────────────────────────

def fetch_universe(symbols, days=20):
    """
    Bulk download last N days OHLCV for all symbols.
    Returns dict: { "RELIANCE": DataFrame, ... }
    """
    header("STEP 1 — Fetching Nifty200 universe data")

    end   = datetime.now()
    start = end - timedelta(days=days + 5)   # buffer for holidays

    tickers = [nse(s) for s in symbols]

    log("FETCH", f"Symbols     : {len(tickers)} NSE stocks")
    log("FETCH", f"Date range  : {start.strftime('%d %b')} → {end.strftime('%d %b %Y')}")
    log("FETCH", "Downloading... (bulk pull, ~10 sec)")

    raw = yf.download(
        tickers,
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        group_by="ticker",
        auto_adjust=True,
        progress=False,
        threads=True
    )

    result = {}
    failed = []

    for sym in symbols:
        try:
            tk = nse(sym)
            if isinstance(raw.columns, pd.MultiIndex):
                df = raw[tk].copy()
            else:
                df = raw.copy()

            df.dropna(inplace=True)
            if len(df) < 60:
                failed.append(sym)
                continue

            if len(df) >= 3:
                result[sym] = df
            else:
                failed.append(sym)
        except Exception:
            failed.append(sym)

        time.sleep(2)  # be gentle to Yahoo Finance

    log("FETCH", f"Loaded OK   : {len(result)} stocks ✅")
    if failed:
        log("FETCH", f"Failed      : {len(failed)} stocks skipped")

    return result


# ─── Step 2 — Volatility scoring ─────────────────────────────

def score_stock(symbol, df):
    """
    Composite volatility score (0.0 → 1.0)

    Component       Weight   Description
    ─────────────── ──────   ──────────────────────────────────
    ATR %           35%      Avg True Range as % of price
    Intraday range  30%      Avg daily High-Low as % of price
    Volume spike    20%      Today's volume vs 5-day average
    Momentum        15%      Abs % price change over 5 days

    Filters (returns None if fails):
      • Price outside ₹50 – ₹5000
      • Avg daily volume < 5 lakh shares
    """
    try:
        close  = df["Close"].squeeze()
        high   = df["High"].squeeze()
        low    = df["Low"].squeeze()
        volume = df["Volume"].squeeze()

        if len(close) < 5:
            return None, "not enough data"

        price = float(close.squeeze().iloc[-1])
        avg_volume = float(volume.tail(5).mean())

        # ── Liquidity filters ─────────────────────────────────
        if price < 50 or price > 5000:
            return None, f"price ₹{price:.0f} out of range"
        if avg_volume < 500_000:
            return None, f"low volume {avg_volume/1e5:.1f}L"

        # ── ATR % (3-day simple for speed) ───────────────────
        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low  - close.shift(1)).abs()
        ], axis=1).max(axis=1)
        atr_pct = float(tr.tail(3).mean() / price * 100)

        # ── Intraday range % (5-day avg) ─────────────────────
        intra_pct = float(((high - low) / close * 100).tail(5).mean())

        # ── Volume spike ratio ────────────────────────────────
        vol_spike = float(volume.iloc[-1] / avg_volume) if avg_volume > 0 else 1.0

        # ── 5-day absolute momentum ───────────────────────────
        mom_pct = abs(float(
            (close.iloc[-1] - close.iloc[-5]) / close.iloc[-5] * 100
        ))

        # ── Normalise to 0–1 (soft caps) ─────────────────────
        atr_norm   = min(atr_pct   / 3.0, 1.0)   # cap at 3%
        intra_norm = min(intra_pct / 4.0, 1.0)   # cap at 4%
        vol_norm   = min(vol_spike / 3.0, 1.0)   # cap at 3×
        mom_norm   = min(mom_pct   / 5.0, 1.0)   # cap at 5%

        score = (
            atr_norm   * 0.35 +
            intra_norm * 0.30 +
            vol_norm   * 0.20 +
            mom_norm   * 0.15
        )

        metrics = {
            "price":      round(price, 2),
            "atr_pct":    round(atr_pct, 3),
            "intra_pct":  round(intra_pct, 3),
            "vol_spike":  round(vol_spike, 2),
            "mom_pct":    round(mom_pct, 3),
            "avg_vol_L":  round(avg_volume / 1e5, 1),   # in lakhs
        }

        return round(score, 4), metrics

    except Exception as e:
        return None, f"error: {e}"


# ─── Step 3 — Main scanner ────────────────────────────────────

def scan(top_n=None):
    """
    Main entry point.
    Returns list of dicts sorted by score (highest first):
    [
      {
        "symbol":  "TATAMOTORS",
        "score":   0.7231,
        "metrics": { price, atr_pct, intra_pct, vol_spike, ... },
        "df":      <DataFrame>
      },
      ...
    ]
    """
    if top_n is None:
        top_n = TOP_N_STOCKS

    header("VOLATILE STOCK SCANNER — NSE")
    log("INFO", f"Date       : {datetime.now().strftime('%A, %d %b %Y  %H:%M IST')}")
    log("INFO", f"Universe   : {len(NIFTY200)} Nifty200 stocks")
    log("INFO", f"Target     : Top {top_n} most volatile for today")
    log("INFO", f"Capital    : ₹{CAPITAL:,}")

    # ── Fetch all data ────────────────────────────────────────
    universe = fetch_universe(NIFTY200, days=120)

    # ── Score every stock ─────────────────────────────────────
    header("STEP 2 — Scoring each stock")
    print(f"  {'Symbol':<14} {'Score':>6}  {'ATR%':>5}  "
          f"{'Range%':>6}  {'VolSpike':>8}  {'Mom%':>5}  "
          f"{'Price':>7}  {'AvgVol(L)':>9}")
    divider()

    scored  = []
    skipped = 0

    for sym, df in universe.items():
        score, info = score_stock(sym, df)

        if score is None:
            skipped += 1
            log("SKIP", f"{sym:<14} → {info}")
            continue

        scored.append({
            "symbol":  sym,
            "score":   score,
            "metrics": info,
            "df":      df
        })

        # ── Print each scored stock ───────────────────────────
        m = info
        bar_len  = int(score * 20)
        bar      = "█" * bar_len + "░" * (20 - bar_len)
        print(
            f"  {sym:<14} {score:>6.4f}  {m['atr_pct']:>5.2f}  "
            f"{m['intra_pct']:>6.2f}  {m['vol_spike']:>8.2f}x  "
            f"{m['mom_pct']:>5.2f}  "
            f"₹{m['price']:>6.0f}  {m['avg_vol_L']:>7.1f}L"
        )

    # ── Sort and pick top N ───────────────────────────────────
    scored.sort(key=lambda x: x["score"], reverse=True)
    top = scored[:top_n]

    # ── Print final selection ─────────────────────────────────
    header(f"STEP 3 — Top {top_n} Stocks Selected for Prediction")

    for rank, s in enumerate(top, 1):
        m = s["metrics"]
        print(f"\n  #{rank}  {s['symbol']}")
        print(f"       Score      : {s['score']:.4f}")
        print(f"       Price      : ₹{m['price']}")
        print(f"       ATR        : {m['atr_pct']:.2f}%")
        print(f"       Intraday   : {m['intra_pct']:.2f}% avg range")
        print(f"       Vol spike  : {m['vol_spike']:.2f}× today vs 5d avg")
        print(f"       Momentum   : {m['mom_pct']:.2f}% move over 5 days")
        print(f"       Avg volume : {m['avg_vol_L']:.1f}L shares/day")

    divider()
    log("DONE", f"Scored {len(scored)} stocks  |  Skipped {skipped}")
    log("NEXT", "Passing top stocks → indicator_engine.py\n")

    return top


# ─── Standalone test ──────────────────────────────────────────

if __name__ == "__main__":
    results = scan(top_n=5)
    print("\n  Final symbols selected:")
    for r in results:
        print(f"    {r['symbol']:<14}  score={r['score']:.4f}  ₹{r['metrics']['price']}")