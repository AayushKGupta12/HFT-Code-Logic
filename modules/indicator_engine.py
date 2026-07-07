# =============================================================
#  indicator_engine.py  —  TECHNICAL INDICATOR ENGINE
#  📁 Place in: stock_predictor/modules/indicator_engine.py
#
#  Computes 12 indicators on 60-day OHLCV data.
#  Prints every value + signal interpretation.
#  Returns feature vector for ML models.
# =============================================================

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

from config import (
    LOOKBACK_DAYS,
    RSI_PERIOD, MACD_FAST, MACD_SLOW, MACD_SIGNAL,
    BB_PERIOD, BB_STD, EMA_SHORT, EMA_MID, EMA_LONG,
    ATR_PERIOD, ADX_PERIOD, STOCH_PERIOD,
    OBV_SLOPE_DAYS, SR_WINDOW, VOLUME_AVG_DAYS, RS_PERIOD,
    VERBOSE
)

# ─── Print helpers ────────────────────────────────────────────

def header(title):
    print("\n" + "═" * 60)
    print(f"  {title}")
    print("═" * 60)

def section(title):
    print(f"\n  ── {title} {'─'*(48 - len(title))}")

def log(tag, msg):
    if VERBOSE:
        print(f"  [{tag}] {msg}")

def divider():
    print("  " + "─" * 56)


# ─── Data fetch (if not passed in) ───────────────────────────

def fetch_60day(symbol):
    """Fetch 60 trading days (~90 calendar days) from NSE."""
    end   = datetime.now()
    start = end - timedelta(days=95)
    df = yf.download(
        f"{symbol}.NS",
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        auto_adjust=True,
        progress=False
    )
    df.dropna(inplace=True)
    df = df.tail(LOOKBACK_DAYS)
    log("DATA", f"{symbol}: {len(df)} trading days  "
        f"({df.index[0].date()} → {df.index[-1].date()})")
    return df


# ─── Individual indicator calculations ───────────────────────

def calc_rsi(close, period=RSI_PERIOD):
    delta  = close.diff()
    gain   = delta.clip(lower=0)
    loss   = (-delta).clip(lower=0)
    avg_g  = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_l  = loss.ewm(com=period - 1, min_periods=period).mean()
    rs     = avg_g / (avg_l + 1e-9)
    return 100 - (100 / (1 + rs))


def calc_macd(close, fast=MACD_FAST, slow=MACD_SLOW, sig=MACD_SIGNAL):
    ema_f  = close.ewm(span=fast,  adjust=False).mean()
    ema_s  = close.ewm(span=slow,  adjust=False).mean()
    macd   = ema_f - ema_s
    signal = macd.ewm(span=sig,    adjust=False).mean()
    hist   = macd - signal
    return macd, signal, hist


def calc_bollinger(close, period=BB_PERIOD, std=BB_STD):
    mid    = close.rolling(period).mean()
    sigma  = close.rolling(period).std()
    upper  = mid + std * sigma
    lower  = mid - std * sigma
    pct_b  = (close - lower) / (upper - lower + 1e-9)
    bwidth = (upper - lower) / (mid + 1e-9) * 100
    return upper, mid, lower, pct_b, bwidth


def calc_ema(close, span):
    return close.ewm(span=span, adjust=False).mean()


def calc_atr(high, low, close, period=ATR_PERIOD):
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low  - close.shift(1)).abs()
    ], axis=1).max(axis=1)
    return tr.ewm(com=period - 1, min_periods=period).mean()


def calc_adx(high, low, close, period=ADX_PERIOD):
    atr    = calc_atr(high, low, close, period)
    up     = high.diff()
    dn     = -low.diff()
    pdm    = up.where((up > dn) & (up > 0), 0.0)
    ndm    = dn.where((dn > up) & (dn > 0), 0.0)
    pdi    = 100 * pdm.ewm(com=period-1, min_periods=period).mean() / (atr + 1e-9)
    ndi    = 100 * ndm.ewm(com=period-1, min_periods=period).mean() / (atr + 1e-9)
    dx     = 100 * (pdi - ndi).abs() / (pdi + ndi + 1e-9)
    adx    = dx.ewm(com=period-1, min_periods=period).mean()
    return adx, pdi, ndi


def calc_stoch_rsi(close, period=STOCH_PERIOD, smooth_k=3, smooth_d=3):
    rsi    = calc_rsi(close, period)
    min_r  = rsi.rolling(period).min()
    max_r  = rsi.rolling(period).max()
    stoch  = (rsi - min_r) / (max_r - min_r + 1e-9) * 100
    k      = stoch.rolling(smooth_k).mean()
    d      = k.rolling(smooth_d).mean()
    return k, d


def calc_obv(close, volume):
    direction = np.sign(close.diff().fillna(0))
    return (volume * direction).cumsum()


def calc_vwap(high, low, close, volume):
    tp   = (high + low + close) / 3
    return (tp * volume).cumsum() / (volume.cumsum() + 1e-9)


def calc_support_resistance(close, window=SR_WINDOW):
    return close.rolling(window).min(), close.rolling(window).max()


def calc_volume_ratio(volume, period=VOLUME_AVG_DAYS):
    return volume / (volume.rolling(period).mean() + 1e-9)


def calc_relative_strength(close, nifty_close, period=RS_PERIOD):
    """Stock return minus Nifty return over N days."""
    stock_ret = (close.iloc[-1] - close.iloc[-period]) / (close.iloc[-period] + 1e-9) * 100
    nifty_ret = (nifty_close.iloc[-1] - nifty_close.iloc[-period]) / (nifty_close.iloc[-period] + 1e-9) * 100
    return round(stock_ret - nifty_ret, 3)


def detect_candle(open_, high, low, close):
    """Detects pattern on latest candle. Returns (name, score)."""
    o  = float(open_.iloc[-1])
    h  = float(high.iloc[-1])
    l  = float(low.iloc[-1])
    c  = float(close.iloc[-1])
    body       = abs(c - o)
    rng        = h - l
    if rng < 1e-6:
        return "Doji ⚡", 0
    lower_wick = min(o, c) - l
    upper_wick = h - max(o, c)
    # Hammer — bullish
    if lower_wick >= 2 * body and upper_wick < body * 0.4 and c >= o:
        return "Hammer 🔨 (bullish)", +1
    # Shooting star — bearish
    if upper_wick >= 2 * body and lower_wick < body * 0.4 and c <= o:
        return "Shooting Star ⭐ (bearish)", -1
    # Bullish engulfing
    po = float(open_.iloc[-2]); pc = float(close.iloc[-2])
    if c > o and pc < po and c > po and o < pc:
        return "Bullish Engulfing 🟢", +1
    # Bearish engulfing
    if c < o and pc > po and c < po and o > pc:
        return "Bearish Engulfing 🔴", -1
    # Doji
    if body / rng < 0.1:
        return "Doji ⚡ (indecision)", 0
    # Plain
    return ("Green Candle 🟢", +1) if c > o else ("Red Candle 🔴", -1)


# ─── Nifty fetch (for RS calculation) ────────────────────────

def fetch_nifty(days=70):
    end   = datetime.now()
    start = end - timedelta(days=days)
    try:
        df = yf.download(
            "^NSEI",
            start=start.strftime("%Y-%m-%d"),
            end=end.strftime("%Y-%m-%d"),
            auto_adjust=True,
            progress=False
        )
        return df["Close"].squeeze().dropna()
    except Exception:
        return None


# ─── Main engine ─────────────────────────────────────────────

def compute(symbol, df=None):
    """
    Compute all 12 indicators on 60-day data.

    Parameters
    ----------
    symbol : str       NSE symbol e.g. "TATAMOTORS"
    df     : DataFrame Optional. If None, fetches from yfinance.

    Returns
    -------
    dict with keys:
        symbol, price, atr_val, atr_pct,
        direction, consensus, bull_count, bear_count,
        signals   → human-readable signal strings
        features  → float dict for ML model input
        df        → the OHLCV DataFrame used
    """
    header(f"INDICATOR ENGINE  —  {symbol}")

    if df is None:
        df = fetch_60day(symbol)

    # squeeze in case yfinance returns MultiIndex columns
    o = df["Open"].squeeze()
    h = df["High"].squeeze()
    l = df["Low"].squeeze()
    c = df["Close"].squeeze()
    v = df["Volume"].squeeze()

    price      = float(c.iloc[-1])
    prev_close = float(c.iloc[-2])
    day_chg    = (price - prev_close) / prev_close * 100

    section("Price snapshot")
    print(f"  Close      : ₹{price:.2f}")
    print(f"  Prev close : ₹{prev_close:.2f}   ({day_chg:+.2f}%)")
    print(f"  Day H / L  : ₹{float(h.iloc[-1]):.2f}  /  ₹{float(l.iloc[-1]):.2f}")

    # ── 1. RSI ────────────────────────────────────────────────
    rsi_s  = calc_rsi(c)
    rsi    = float(rsi_s.iloc[-1])
    rsi_p  = float(rsi_s.iloc[-2])
    if rsi < 35:
        rsi_sig = "OVERSOLD 🟢  → buy bias"
    elif rsi > 70:
        rsi_sig = "OVERBOUGHT 🔴 → sell bias"
    else:
        rsi_sig = "NEUTRAL"
    rsi_trend = "Rising ↑" if rsi > rsi_p else "Falling ↓"
    section(f"1. RSI ({RSI_PERIOD})")
    print(f"  Value  : {rsi:.1f}  ({rsi_trend})")
    print(f"  Signal : {rsi_sig}")

    # ── 2. MACD ───────────────────────────────────────────────
    macd_l, macd_sig_l, macd_h = calc_macd(c)
    mv    = float(macd_l.iloc[-1])
    ms    = float(macd_sig_l.iloc[-1])
    mh    = float(macd_h.iloc[-1])
    mh_p  = float(macd_h.iloc[-2])
    hist_dir  = "Rising ↑ 🟢" if mh > mh_p else "Falling ↓ 🔴"
    cross = ""
    if mv > ms and float(macd_l.iloc[-2]) <= float(macd_sig_l.iloc[-2]):
        cross = "  ⚡ BULLISH CROSSOVER"
    elif mv < ms and float(macd_l.iloc[-2]) >= float(macd_sig_l.iloc[-2]):
        cross = "  ⚡ BEARISH CROSSOVER"
    section(f"2. MACD ({MACD_FAST},{MACD_SLOW},{MACD_SIGNAL})")
    print(f"  MACD   : {mv:.3f}   Signal : {ms:.3f}")
    print(f"  Hist   : {mh:.3f}   {hist_dir}{cross}")

    # ── 3. Bollinger Bands ────────────────────────────────────
    bb_up, bb_mid, bb_lo, pct_b_s, bw_s = calc_bollinger(c)
    pct_b = float(pct_b_s.iloc[-1])
    bw    = float(bw_s.iloc[-1])
    if pct_b < 0.20:
        bb_sig = "Near LOWER band 🟢 → mean reversion likely"
    elif pct_b > 0.80:
        bb_sig = "Near UPPER band 🔴 → watch for reversal"
    else:
        bb_sig = "Mid-band zone — no edge"
    squeeze = "  ⚡ BB SQUEEZE — breakout incoming!" if bw < 3.0 else ""
    section(f"3. Bollinger Bands ({BB_PERIOD},{BB_STD})")
    print(f"  %B     : {pct_b:.2f}   BW : {bw:.2f}%")
    print(f"  Signal : {bb_sig}{squeeze}")

    # ── 4. EMA alignment ─────────────────────────────────────
    e9  = float(calc_ema(c, EMA_SHORT).iloc[-1])
    e21 = float(calc_ema(c, EMA_MID).iloc[-1])
    e50 = float(calc_ema(c, EMA_LONG).iloc[-1])
    if e9 > e21 > e50:
        ema_sig = "BULLISH alignment  9>21>50 🟢"
    elif e9 < e21 < e50:
        ema_sig = "BEARISH alignment  9<21<50 🔴"
    else:
        ema_sig = "MIXED  — no clear trend"
    p_vs_e = ("Above all EMAs ✅" if price > e9 > e21 > e50
              else "Below all EMAs ❌" if price < e9 < e21 < e50
              else "Between EMAs ⚠")
    section(f"4. EMA ({EMA_SHORT} / {EMA_MID} / {EMA_LONG})")
    print(f"  EMA{EMA_SHORT}   : ₹{e9:.2f}")
    print(f"  EMA{EMA_MID}  : ₹{e21:.2f}")
    print(f"  EMA{EMA_LONG}  : ₹{e50:.2f}")
    print(f"  Align  : {ema_sig}")
    print(f"  Price  : {p_vs_e}")

    # ── 5. ATR ────────────────────────────────────────────────
    atr_s   = calc_atr(h, l, c)
    atr_val = float(atr_s.iloc[-1])
    atr_pct = atr_val / price * 100
    section(f"5. ATR ({ATR_PERIOD})")
    print(f"  ATR    : ₹{atr_val:.2f}  ({atr_pct:.2f}% of price)")
    print(f"  Meaning: Expected daily move range")

    # ── 6. ADX ────────────────────────────────────────────────
    adx_s, pdi_s, ndi_s = calc_adx(h, l, c)
    adx = float(adx_s.iloc[-1])
    pdi = float(pdi_s.iloc[-1])
    ndi = float(ndi_s.iloc[-1])
    if adx > 25:
        adx_str = "STRONG trend ✅"
    elif adx > 18:
        adx_str = "MODERATE trend"
    else:
        adx_str = "WEAK / SIDEWAYS ❌  → skip trade"
    adx_dir = "Bullish 🟢" if pdi > ndi else "Bearish 🔴"
    section(f"6. ADX ({ADX_PERIOD})")
    print(f"  ADX    : {adx:.1f}   +DI : {pdi:.1f}   -DI : {ndi:.1f}")
    print(f"  Trend  : {adx_str}   Direction : {adx_dir}")

    # ── 7. Stochastic RSI ─────────────────────────────────────
    sk_s, sd_s = calc_stoch_rsi(c)
    sk = float(sk_s.iloc[-1])
    sd = float(sd_s.iloc[-1])
    if sk < 20:
        stoch_sig = "OVERSOLD 🟢"
    elif sk > 80:
        stoch_sig = "OVERBOUGHT 🔴"
    else:
        stoch_sig = "NEUTRAL"
    kd_cross = "K > D 🟢 bullish" if sk > sd else "K < D 🔴 bearish"
    section(f"7. Stochastic RSI ({STOCH_PERIOD})")
    print(f"  K      : {sk:.1f}   D : {sd:.1f}")
    print(f"  Signal : {stoch_sig}   {kd_cross}")

    # ── 8. OBV ────────────────────────────────────────────────
    obv      = calc_obv(c, v)
    obv_slope = float(obv.diff().tail(OBV_SLOPE_DAYS).mean())
    obv_sig  = "RISING ↑ 🟢 — accumulation" if obv_slope > 0 else "FALLING ↓ 🔴 — distribution"
    section(f"8. OBV ({OBV_SLOPE_DAYS}-day slope)")
    print(f"  Slope  : {obv_slope:+.0f}")
    print(f"  Signal : {obv_sig}")

    # ── 9. VWAP ───────────────────────────────────────────────
    vwap_s   = calc_vwap(h, l, c, v)
    vwap_val = float(vwap_s.iloc[-1])
    vwap_dev = (price - vwap_val) / vwap_val * 100
    if vwap_dev < -0.5:
        vwap_sig = "Below VWAP 🟢 — institutional buy zone"
    elif vwap_dev > 0.5:
        vwap_sig = "Above VWAP 🔴 — distribution zone"
    else:
        vwap_sig = "Near VWAP — fair value zone"
    section("9. VWAP")
    print(f"  VWAP   : ₹{vwap_val:.2f}   Deviation : {vwap_dev:+.2f}%")
    print(f"  Signal : {vwap_sig}")

    # ── 10. Volume ratio ──────────────────────────────────────
    vr_s = calc_volume_ratio(v)
    vr   = float(vr_s.iloc[-1])
    if vr > 2.0:
        vol_sig = "HIGH spike 🟢 — strong conviction"
    elif vr > 1.3:
        vol_sig = "Above average — moderate conviction"
    else:
        vol_sig = "Below average — weak move"
    vol_context = "Accumulation 🟢" if vr > 1.5 and day_chg > 0 else \
                  "Distribution 🔴" if vr > 1.5 and day_chg < 0 else "Neutral"
    section(f"10. Volume Ratio (vs {VOLUME_AVG_DAYS}d avg)")
    print(f"  Ratio  : {vr:.2f}×")
    print(f"  Signal : {vol_sig}   Context : {vol_context}")

    # ── 11. Support / Resistance ──────────────────────────────
    sup_s, res_s = calc_support_resistance(c)
    sup = float(sup_s.iloc[-1])
    res = float(res_s.iloc[-1])
    dist_sup = (price - sup) / price * 100
    dist_res = (res - price) / price * 100
    if dist_sup < 1.0:
        sr_sig = "Near SUPPORT 🟢 — bounce zone"
    elif dist_res < 1.0:
        sr_sig = "Near RESISTANCE 🔴 — ceiling zone"
    else:
        sr_sig = "In middle zone"
    section(f"11. Support / Resistance ({SR_WINDOW}d)")
    print(f"  Support    : ₹{sup:.2f}  ({dist_sup:.1f}% below price)")
    print(f"  Resistance : ₹{res:.2f}  ({dist_res:.1f}% above price)")
    print(f"  Position   : {sr_sig}")

    # ── 12. Candlestick ───────────────────────────────────────
    candle_name, candle_score = detect_candle(o, h, l, c)
    section("12. Candlestick Pattern")
    print(f"  Pattern : {candle_name}   (score {candle_score:+d})")

    # ── 13. Relative Strength vs Nifty ────────────────────────
    rs_val = 0.0
    rs_sig = "N/A"
    try:
        nifty_close = fetch_nifty(days=90)
        if nifty_close is not None and len(nifty_close) >= RS_PERIOD:
            nifty_aligned = nifty_close.reindex(c.index, method="ffill").dropna()
            if len(nifty_aligned) >= RS_PERIOD:
                rs_val = calc_relative_strength(c, nifty_aligned, RS_PERIOD)
                if rs_val > 3:
                    rs_sig = f"STRONG outperformance 🟢 (+{rs_val:.1f}% vs Nifty)"
                elif rs_val < -3:
                    rs_sig = f"UNDERPERFORMING 🔴 ({rs_val:.1f}% vs Nifty)"
                else:
                    rs_sig = f"In-line with Nifty ({rs_val:+.1f}%)"
        nifty_day_chg = float(
            (nifty_close.iloc[-1] - nifty_close.iloc[-2]) / nifty_close.iloc[-2] * 100
        ) if nifty_close is not None and len(nifty_close) >= 2 else 0.0
    except Exception:
        nifty_day_chg = 0.0

    section(f"13. Relative Strength vs Nifty ({RS_PERIOD}d)")
    print(f"  RS Score   : {rs_val:+.2f}%")
    print(f"  Signal     : {rs_sig}")

    # ── Consensus score ───────────────────────────────────────
    signals_raw = [
        1 if rsi < 45 else (-1 if rsi > 65 else 0),           # RSI
        1 if mh > mh_p else -1,                                 # MACD hist slope
        1 if pct_b < 0.35 else (-1 if pct_b > 0.70 else 0),   # BB position
        1 if e9 > e21 > e50 else (-1 if e9 < e21 < e50 else 0), # EMA align
        1 if price > e9 else -1,                                 # price vs EMA9
        (1 if pdi > ndi and adx > 18 else
         -1 if ndi > pdi and adx > 18 else 0),                  # ADX direction
        1 if sk < 25 else (-1 if sk > 75 else 0),              # Stoch RSI
        1 if obv_slope > 0 else -1,                             # OBV
        1 if vwap_dev < -0.3 else (-1 if vwap_dev > 0.3 else 0), # VWAP
        1 if vr > 1.3 and day_chg > 0 else
        (-1 if vr > 1.3 and day_chg < 0 else 0),               # Volume
        candle_score,                                            # Candle
        1 if dist_sup < 1.0 else (-1 if dist_res < 1.0 else 0), # S/R
        1 if rs_val > 2 else (-1 if rs_val < -2 else 0),       # RS
    ]

    bull   = sum(1 for s in signals_raw if s > 0)
    bear   = sum(1 for s in signals_raw if s < 0)
    consens = sum(signals_raw) / len(signals_raw)

    direction = ("UP 📈" if consens > 0.15
                 else "DOWN 📉" if consens < -0.15
                 else "SIDEWAYS ↔")

    divider()
    section("CONSENSUS SUMMARY")
    print(f"  Bullish signals : {bull} / {len(signals_raw)}")
    print(f"  Bearish signals : {bear} / {len(signals_raw)}")
    print(f"  Consensus score : {consens:+.3f}   (-1 = strong bear → +1 = strong bull)")
    print(f"  Indicator call  : {direction}")
    divider()

    # ── Feature vector for ML ─────────────────────────────────
    features = {
        "rsi":            rsi,
        "rsi_trend":      rsi - rsi_p,
        "macd_hist":      mh,
        "macd_slope":     mh - mh_p,
        "pct_b":          pct_b,
        "bb_width":       bw,
        "ema9_dist_pct":  (price - e9)  / e9  * 100,
        "ema21_dist_pct": (price - e21) / e21 * 100,
        "ema50_dist_pct": (price - e50) / e50 * 100,
        "ema_aligned":    1 if e9 > e21 > e50 else (-1 if e9 < e21 < e50 else 0),
        "atr_pct":        atr_pct,
        "adx":            adx,
        "pdi_ndi_diff":   pdi - ndi,
        "stoch_k":        sk,
        "stoch_kd_diff":  sk - sd,
        "obv_slope_norm": obv_slope / (float(v.mean()) + 1),
        "vwap_dev":       vwap_dev,
        "vol_ratio":      vr,
        "vol_context":    1 if vol_context == "Accumulation 🟢" else
                         -1 if vol_context == "Distribution 🔴" else 0,
        "candle_score":   candle_score,
        "dist_support":   dist_sup,
        "dist_resist":    dist_res,
        "day_change":     day_chg,
        "rs_vs_nifty":    rs_val,
        "nifty_day_chg":  nifty_day_chg,
        "consensus":      consens,
    }

    return {
        "symbol":     symbol,
        "price":      price,
        "atr_val":    atr_val,
        "atr_pct":    atr_pct,
        "direction":  direction,
        "consensus":  consens,
        "bull_count": bull,
        "bear_count": bear,
        "features":   features,
        "df":         df,
        "signals": {
            "rsi":     f"{rsi:.1f} — {rsi_sig}",
            "macd":    f"Hist={mh:.3f} {hist_dir}{cross}",
            "bb":      bb_sig,
            "ema":     ema_sig,
            "adx":     f"{adx:.1f} — {adx_str} {adx_dir}",
            "stoch":   f"K={sk:.1f} — {stoch_sig} {kd_cross}",
            "obv":     obv_sig,
            "vwap":    f"Dev={vwap_dev:+.2f}% — {vwap_sig}",
            "volume":  f"{vr:.1f}× — {vol_sig}",
            "candle":  candle_name,
            "sr":      sr_sig,
            "rs":      rs_sig,
        }
    }


# ─── Standalone test ──────────────────────────────────────────

if __name__ == "__main__":
    import numpy as np

    # Build mock 60-day OHLCV so test runs without internet
    print("  [TEST] Running with mock 60-day data (no internet needed)")
    np.random.seed(7)
    dates  = pd.date_range("2026-01-01", periods=60, freq="B")
    price  = 1200.0
    rows   = []
    for _ in dates:
        o = price
        h = o * (1 + np.random.uniform(0.003, 0.018))
        l = o * (1 - np.random.uniform(0.003, 0.015))
        c_p = np.random.uniform(l, h)
        vol = np.random.randint(2_000_000, 12_000_000)
        rows.append({"Open": o, "High": h, "Low": l, "Close": c_p, "Volume": vol})
        price = c_p

    mock_df = pd.DataFrame(rows, index=dates)

    result = compute("MOCK_STOCK", df=mock_df)

    print("\n  ── Feature vector ──────────────────────────────────")
    for k, val in result["features"].items():
        print(f"    {k:<22} : {val:.4f}")

    print(f"\n  Final direction : {result['direction']}")
    print(f"  Consensus score : {result['consensus']:+.3f}")
    print(f"  Bull / Bear     : {result['bull_count']} / {result['bear_count']}")