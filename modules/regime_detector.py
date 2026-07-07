# =============================================================
#  regime_detector.py  —  MARKET REGIME DETECTOR
#  📁 Place in: stock_predictor/modules/regime_detector.py
#
#  Detects market regime before any prediction fires.
#  Blocks trades on bad days automatically.
#  Returns: TRENDING / MODERATE / CHOPPY / PANIC / NO_TRADE
# =============================================================

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import yfinance as yf
import pandas as pd
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

from config import (
    REGIME_TRENDING_ADX,
    REGIME_MODERATE_ADX,
    REGIME_VIX_PANIC,
    NO_TRADE_DATES,
    NO_TRADE_WEEKDAYS,
    VERBOSE
)

# ─── Regime constants ─────────────────────────────────────────
TRENDING  = "TRENDING"    # ADX > 25  → trade confidently
MODERATE  = "MODERATE"    # ADX 18–25 → trade cautiously
CHOPPY    = "CHOPPY"      # ADX < 18  → skip trade
PANIC     = "PANIC"       # VIX spike → skip trade
NO_TRADE  = "NO_TRADE"    # expiry / override date → skip

WEEKDAY_NAMES = {
    0: "Monday", 1: "Tuesday", 2: "Wednesday",
    3: "Thursday", 4: "Friday"
}

# ─── Helpers ──────────────────────────────────────────────────

def header(title):
    print("\n" + "═" * 60)
    print(f"  {title}")
    print("═" * 60)

def log(tag, msg):
    if VERBOSE:
        print(f"  [{tag}] {msg}")

def divider():
    print("  " + "─" * 56)


# ─── VIX fetch ────────────────────────────────────────────────

def fetch_india_vix():
    """
    Fetch India VIX from NSE via yfinance.
    Returns (current_vix, pct_change_from_yesterday)
    Returns (None, None) if fetch fails.
    """
    try:
        vix = yf.download(
            "^INDIAVIX",
            period="5d",
            auto_adjust=True,
            progress=False
        )["Close"].squeeze().dropna()

        if len(vix) < 2:
            return None, None

        current  = float(vix.iloc[-1])
        prev     = float(vix.iloc[-2])
        pct_chg  = (current - prev) / prev * 100
        return current, pct_chg

    except Exception as e:
        log("VIX", f"Could not fetch India VIX: {e}")
        return None, None


# ─── Nifty trend check ────────────────────────────────────────

def fetch_nifty_trend():
    """
    Check if Nifty50 itself is in a trend.
    Returns (nifty_close, nifty_5d_change_pct)
    """
    try:
        nifty = yf.download(
            "^NSEI",
            period="10d",
            auto_adjust=True,
            progress=False
        )["Close"].squeeze().dropna()

        if len(nifty) < 5:
            return None, None

        current   = float(nifty.iloc[-1])
        five_ago  = float(nifty.iloc[-5])
        chg_5d    = (current - five_ago) / five_ago * 100
        return current, chg_5d

    except Exception as e:
        log("NIFTY", f"Could not fetch Nifty: {e}")
        return None, None


# ─── Main detector ────────────────────────────────────────────

def detect(adx_value=None):
    """
    Detect today's market regime.

    Parameters
    ----------
    adx_value : float
        ADX value from indicator_engine output.
        If None, regime is assessed from VIX + date only.

    Returns
    -------
    dict:
        regime      : str   — TRENDING / MODERATE / CHOPPY / PANIC / NO_TRADE
        can_trade   : bool  — True if pipeline should fire predictions
        reason      : str   — human-readable explanation
        adx         : float
        vix         : float or None
        vix_chg_pct : float or None
        nifty_5d    : float or None
        weekday     : str
    """
    header("REGIME DETECTOR")

    today      = datetime.now()
    weekday    = today.weekday()          # 0=Mon … 4=Fri
    date_str   = today.strftime("%Y-%m-%d")
    day_name   = WEEKDAY_NAMES.get(weekday, "Unknown")

    log("DATE", f"{today.strftime('%A, %d %b %Y  %H:%M IST')}")

    # ── Check 1: No-trade override dates ─────────────────────
    if date_str in NO_TRADE_DATES:
        reason = f"Manual override — {date_str} is in NO_TRADE_DATES (Budget / RBI / Holiday)"
        log("BLOCK", reason)
        divider()
        return _result(NO_TRADE, False, reason, adx_value, None, None, None, day_name)

    # ── Check 2: Skip weekdays (Tuesday = expiry) ─────────────
    if weekday in NO_TRADE_WEEKDAYS:
        reason = (
            f"Today is {day_name} — NSE F&O weekly expiry day. "
            f"Gamma spikes + fake breakouts. Skipping all trades."
        )
        log("BLOCK", reason)
        divider()
        return _result(NO_TRADE, False, reason, adx_value, None, None, None, day_name)

    log("DATE", f"Day check passed ✅  ({day_name} is a valid trade day)")

    # ── Check 3: India VIX (panic detector) ──────────────────
    log("VIX", "Fetching India VIX...")
    vix, vix_chg = fetch_india_vix()

    if vix is not None:
        log("VIX", f"India VIX = {vix:.2f}  ({vix_chg:+.2f}% from yesterday)")

        if vix_chg is not None and abs(vix_chg) >= REGIME_VIX_PANIC:
            reason = (
                f"India VIX spiked {vix_chg:+.1f}% today (threshold {REGIME_VIX_PANIC}%). "
                f"Panic / extreme fear in market. No trades."
            )
            log("BLOCK", f"⚠  PANIC regime detected — VIX spike {vix_chg:+.1f}%")
            divider()
            return _result(PANIC, False, reason, adx_value, vix, vix_chg, None, day_name)

        if vix > 25:
            log("VIX", f"⚠  VIX = {vix:.1f} is elevated (>25) — will require higher confidence")
        else:
            log("VIX", f"VIX = {vix:.1f} — normal range ✅")
    else:
        log("VIX", "VIX unavailable — skipping VIX check")

    # ── Check 4: Nifty 5-day trend ────────────────────────────
    log("NIFTY", "Fetching Nifty50 trend...")
    nifty_close, nifty_5d = fetch_nifty_trend()

    if nifty_close is not None:
        log("NIFTY", f"Nifty close = {nifty_close:.0f}  |  5d change = {nifty_5d:+.2f}%")
    else:
        log("NIFTY", "Nifty data unavailable — skipping")
        nifty_5d = None

    # ── Check 5: ADX regime ───────────────────────────────────
    if adx_value is not None:
        log("ADX", f"ADX value = {adx_value:.1f}")

        if adx_value >= REGIME_TRENDING_ADX:
            regime = TRENDING
            reason = (
                f"ADX = {adx_value:.1f} (≥ {REGIME_TRENDING_ADX}) — "
                f"strong trend confirmed. Full confidence signals enabled."
            )
            can_trade = True

        elif adx_value >= REGIME_MODERATE_ADX:
            regime = MODERATE
            reason = (
                f"ADX = {adx_value:.1f} ({REGIME_MODERATE_ADX}–{REGIME_TRENDING_ADX}) — "
                f"moderate trend. Trade only if confidence ≥ 75%."
            )
            can_trade = True

        else:
            regime = CHOPPY
            reason = (
                f"ADX = {adx_value:.1f} (< {REGIME_MODERATE_ADX}) — "
                f"market is choppy / sideways. Momentum signals are unreliable. "
                f"No trades today."
            )
            can_trade = False

    else:
        # ADX not passed — default to MODERATE
        regime    = MODERATE
        reason    = "ADX not provided — defaulting to MODERATE regime."
        can_trade = True
        log("ADX", "ADX not provided — using MODERATE as default")

    # ── Final verdict ─────────────────────────────────────────
    divider()
    _print_verdict(regime, can_trade, reason, adx_value, vix, vix_chg, nifty_5d)
    divider()

    return _result(regime, can_trade, reason, adx_value, vix, vix_chg, nifty_5d, day_name)


# ─── Helpers ─────────────────────────────────────────────────

def _result(regime, can_trade, reason, adx, vix, vix_chg, nifty_5d, weekday):
    return {
        "regime":      regime,
        "can_trade":   can_trade,
        "reason":      reason,
        "adx":         adx,
        "vix":         vix,
        "vix_chg_pct": vix_chg,
        "nifty_5d":    nifty_5d,
        "weekday":     weekday,
    }


def _print_verdict(regime, can_trade, reason, adx, vix, vix_chg, nifty_5d):
    icons = {
        TRENDING: "✅  TRENDING",
        MODERATE: "⚠   MODERATE",
        CHOPPY:   "❌  CHOPPY",
        PANIC:    "🚨  PANIC",
        NO_TRADE: "🚫  NO TRADE",
    }
    print(f"\n  REGIME    :  {icons.get(regime, regime)}")
    print(f"  CAN TRADE :  {'YES ✅' if can_trade else 'NO ❌'}")
    print(f"  REASON    :  {reason}")
    if adx      is not None: print(f"  ADX       :  {adx:.1f}")
    if vix      is not None: print(f"  India VIX :  {vix:.2f}  ({vix_chg:+.1f}%)")
    if nifty_5d is not None: print(f"  Nifty 5d  :  {nifty_5d:+.2f}%")


# ─── Standalone test ──────────────────────────────────────────

if __name__ == "__main__":

    print("\n  TEST 1 — Trending market (ADX=28)")
    r = detect(adx_value=28.0)
    print(f"  → regime={r['regime']}  can_trade={r['can_trade']}")

    print("\n  TEST 2 — Choppy market (ADX=14)")
    r = detect(adx_value=14.0)
    print(f"  → regime={r['regime']}  can_trade={r['can_trade']}")

    print("\n  TEST 3 — Moderate market (ADX=21)")
    r = detect(adx_value=21.0)
    print(f"  → regime={r['regime']}  can_trade={r['can_trade']}")