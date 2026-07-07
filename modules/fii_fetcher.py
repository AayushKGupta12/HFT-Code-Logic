# =============================================================
#  fii_fetcher.py  —  FII / DII / PCR / GIFT NIFTY FETCHER
#  📁 Place in: stock_predictor/modules/fii_fetcher.py
#
#  Uses nselib (pip install nselib) — handles NSE session
#  automatically. No more 404s.
#
#  Install: pip install nselib
# =============================================================

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

from config import VERBOSE

# ─── Helpers ──────────────────────────────────────────────────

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

def _normalise(val, low, high):
    mid = (low + high) / 2
    rng = (high - low) / 2
    return max(-1.0, min(1.0, (val - mid) / (rng + 1e-9)))

def _last_trade_date():
    """Returns last weekday date string dd-mm-yyyy for NSE queries."""
    d = datetime.now()
    if d.weekday() == 5: d -= timedelta(days=1)   # Saturday → Friday
    if d.weekday() == 6: d -= timedelta(days=2)   # Sunday   → Friday
    return d.strftime("%d-%m-%Y")


# ─── 1. FII Long/Short Ratio ──────────────────────────────────

def fetch_fii_long_short():
    section("1. FII Long/Short Ratio (Index Futures OI)")
    try:
        from nselib import derivatives
        date_str = _last_trade_date()
        log("FII_LS", f"Fetching participant OI for {date_str}...")

        df = derivatives.participant_wise_open_interest(trade_date=date_str)

        # Find FII row
        fii_row = None
        for _, row in df.iterrows():
            ctype = str(row.get("Client Type", "") or
                        row.get("clientType",  "") or "").upper()
            if "FII" in ctype or "FPI" in ctype:
                fii_row = row
                break

        if fii_row is None:
            raise ValueError("FII row not found in participant OI")

        # Column names vary — try multiple
        fii_long  = float(
            fii_row.get("Future Index Long",  0) or
            fii_row.get("futureIndexLong",    0) or
            fii_row.get("Long",               0) or 0
        )
        fii_short = float(
            fii_row.get("Future Index Short", 0) or
            fii_row.get("futureIndexShort",   0) or
            fii_row.get("Short",              0) or 0
        )

        ls_ratio = fii_long / (fii_short + 1e-9)
        net_oi   = fii_long - fii_short

        if   ls_ratio > 1.5: sig = "BULLISH 🟢 — FIIs heavily long"
        elif ls_ratio > 1.1: sig = "MILDLY BULLISH 🟡"
        elif ls_ratio > 0.9: sig = "NEUTRAL ↔"
        elif ls_ratio > 0.6: sig = "MILDLY BEARISH 🟠"
        else:                sig = "BEARISH 🔴 — FIIs heavily short"

        score = _normalise(ls_ratio, 0.5, 2.0)

        log("FII_LS", f"Long  = {fii_long:,.0f}  |  Short = {fii_short:,.0f}")
        log("FII_LS", f"L/S   = {ls_ratio:.3f}   Net OI = {net_oi:+,.0f}")
        log("FII_LS", f"Signal= {sig}  Score= {score:+.2f}")

        return {
            "fii_long": fii_long, "fii_short": fii_short,
            "fii_ls_ratio": ls_ratio, "fii_net_oi": net_oi,
            "fii_ls_signal": sig, "fii_ls_score": score,
        }

    except Exception as e:
        log("FII_LS", f"Failed: {e} — fallback 0.0")
        return {
            "fii_long": 0, "fii_short": 0, "fii_ls_ratio": 1.0,
            "fii_net_oi": 0, "fii_ls_signal": "UNAVAILABLE",
            "fii_ls_score": 0.0,
        }


# ─── 2. Put/Call Ratio ────────────────────────────────────────

def fetch_pcr():
    section("2. Put/Call Ratio (PCR) — Nifty Options")
    try:
        from nselib import derivatives
        log("PCR", "Fetching live Nifty option chain...")

        # Fetch nearest expiry (no expiry_date = live nearest expiry)
        df = derivatives.nse_live_option_chain(symbol="NIFTY", oi_mode="full")

        if df is None or df.empty:
            raise ValueError("Empty option chain response")

        log("PCR", f"Columns: {df.columns.tolist()[:6]}...")

        total_put_oi  = 0.0
        total_call_oi = 0.0

        # Actual nselib column names from output:
        # CALLS_OI, PUTS_OI (full mode)
        for _, row in df.iterrows():
            total_put_oi  += float(row.get("PUTS_OI",   0) or
                                   row.get("OI_Put",    0) or
                                   row.get("POID",      0) or 0)
            total_call_oi += float(row.get("CALLS_OI",  0) or
                                   row.get("OI_Call",   0) or
                                   row.get("COID",      0) or 0)

        if total_call_oi == 0:
            raise ValueError("Zero call OI")

        pcr = total_put_oi / total_call_oi

        if   pcr > 1.3: sig = "OVERSOLD 🟢 — extreme fear, contrarian buy"
        elif pcr > 1.1: sig = "MILDLY BULLISH 🟡"
        elif pcr > 0.8: sig = "NEUTRAL ↔"
        elif pcr > 0.6: sig = "MILDLY BEARISH 🟠"
        else:           sig = "OVERBOUGHT 🔴 — extreme greed, contrarian sell"

        score = _normalise(pcr, 0.6, 1.4)

        log("PCR", f"Put OI  = {total_put_oi:,.0f}")
        log("PCR", f"Call OI = {total_call_oi:,.0f}")
        log("PCR", f"PCR     = {pcr:.3f}   Signal= {sig}")
        log("PCR", f"Score   = {score:+.2f}")

        return {
            "put_oi": total_put_oi, "call_oi": total_call_oi,
            "pcr": pcr, "pcr_signal": sig, "pcr_score": score,
        }

    except Exception as e:
        log("PCR", f"Failed: {e} — fallback 0.0")
        return {
            "put_oi": 0, "call_oi": 0, "pcr": 1.0,
            "pcr_signal": "UNAVAILABLE", "pcr_score": 0.0,
        }


# ─── 3. GIFT Nifty proxy ──────────────────────────────────────

def fetch_gift_nifty():
    section("3. GIFT Nifty Pre-Market Signal")
    try:
        # Nifty spot — last 5 days, take prev close
        raw_n = yf.download("^NSEI", period="5d",
                            auto_adjust=True, progress=False)
        close_n = raw_n["Close"]
        if isinstance(close_n, pd.DataFrame):
            close_n = close_n.iloc[:, 0]
        close_n = close_n.dropna()

        if len(close_n) < 2:
            raise ValueError("Insufficient Nifty data")

        # Use second-to-last as prev close (last may be today intraday)
        nifty_prev = float(close_n.iloc[-2])
        nifty_last = float(close_n.iloc[-1])

        # NIFTYBEES × 100 ≈ Nifty level (best free pre-market proxy)
        raw_b = yf.download("NIFTYBEES.NS", period="2d",
                            auto_adjust=True, progress=False)
        close_b = raw_b["Close"]
        if isinstance(close_b, pd.DataFrame):
            close_b = close_b.iloc[:, 0]
        close_b = close_b.dropna()

        if len(close_b) == 0:
            raise ValueError("No NIFTYBEES data")

        gift_val    = float(close_b.iloc[-1]) * 100
        premium_pts = gift_val - nifty_prev
        premium_pct = premium_pts / nifty_prev * 100

        # Cap at ±3% — anything beyond is stale/weekend data
        if abs(premium_pct) > 3.0:
            log("GIFT", f"⚠  Premium {premium_pct:+.1f}% too large — "
                        f"likely stale weekend data, capping to 0")
            premium_pct = 0.0
            premium_pts = 0.0

        if   premium_pct >  0.5: sig = f"GAP UP 🟢 (+{premium_pct:.2f}%) — bullish open expected"
        elif premium_pct < -0.5: sig = f"GAP DOWN 🔴 ({premium_pct:.2f}%) — bearish open expected"
        else:                    sig = f"FLAT OPEN ↔ ({premium_pct:+.2f}%)"

        score = max(-1.0, min(1.0, premium_pct / 1.0))

        log("GIFT", f"Nifty prev close = {nifty_prev:.0f}")
        log("GIFT", f"GIFT proxy       = {gift_val:.0f}")
        log("GIFT", f"Premium          = {premium_pts:+.0f} pts ({premium_pct:+.2f}%)")
        log("GIFT", f"Signal           = {sig}")
        log("GIFT", f"Score            = {score:+.2f}")

        return {
            "nifty_prev": nifty_prev, "gift_nifty": gift_val,
            "premium_pts": premium_pts, "premium_pct": premium_pct,
            "gift_signal": sig, "gift_score": score,
        }

    except Exception as e:
        log("GIFT", f"Failed: {e} — fallback 0.0")
        return {
            "nifty_prev": 0, "gift_nifty": 0,
            "premium_pts": 0, "premium_pct": 0.0,
            "gift_signal": "UNAVAILABLE", "gift_score": 0.0,
        }


# ─── 4. FII/DII Cash Flow ─────────────────────────────────────

def fetch_fii_dii_cashflow():
    section("4. FII / DII Cash Flow (₹ Crore)")
    try:
        from nselib import derivatives
        date_str = _last_trade_date()
        log("FIIDII", f"Fetching FII derivatives stats for {date_str}...")

        df = derivatives.fii_derivatives_statistics(trade_date=date_str)

        if df is None or df.empty:
            raise ValueError("Empty FII stats response")

        # Debug — print columns and first row so we always know structure
        log("FIIDII", f"Columns: {df.columns.tolist()}")
        log("FIIDII", f"Row 0  : {df.iloc[0].to_dict()}")

        # This endpoint returns FII derivatives activity broken down by
        # instrument type (index futures, stock futures, index options,
        # stock options, etc.) — NOT separate FII/DII categories.
        # Sum buy_value_in_Cr - sell_value_in_Cr across all rows for net FII flow.
        fii_net = 0.0

        for _, row in df.iterrows():
            buy  = float(
                row.get("buy_value_in_Cr",  0) or
                row.get("Buy_Amount",       0) or
                row.get("Buy Amount",       0) or 0
            )
            sell = float(
                row.get("sell_value_in_Cr", 0) or
                row.get("Sell_Amount",      0) or
                row.get("Sell Amount",      0) or 0
            )
            fii_net += (buy - sell)

        # DII cash-market flow is not available from this endpoint
        dii_net  = None
        combined = fii_net  # FII-only, since DII is unavailable here

        if   fii_net >  1000: sig = f"FII BIG BUY 🟢  (+₹{fii_net:.0f} Cr)"
        elif fii_net >     0: sig = f"FII NET BUY 🟡  (+₹{fii_net:.0f} Cr)"
        elif fii_net > -1000: sig = f"FII NET SELL 🟠  (₹{fii_net:.0f} Cr)"
        else:                 sig = f"FII BIG SELL 🔴  (₹{fii_net:.0f} Cr)"

        dii_note = "DII net: N/A (not provided by fii_derivatives_statistics)"

        score = max(-1.0, min(1.0, fii_net / 2000.0))

        log("FIIDII", f"FII net   = ₹{fii_net:+.0f} Cr  (summed across {len(df)} instrument rows)")
        log("FIIDII", f"DII net   = N/A — {dii_note}")
        log("FIIDII", f"Combined  = ₹{combined:+.0f} Cr (FII only)")
        log("FIIDII", f"Signal    = {sig}")
        log("FIIDII", f"Score     = {score:+.2f}")

        return {
            "fii_net": fii_net, "dii_net": dii_net,
            "combined": combined, "cash_signal": sig,
            "dii_note": dii_note, "cash_score": score,
        }

    except Exception as e:
        log("FIIDII", f"Failed: {e} — fallback 0.0")
        return {
            "fii_net": 0, "dii_net": None, "combined": 0,
            "cash_signal": "UNAVAILABLE",
            "dii_note": "", "cash_score": 0.0,
        }


# ─── 5. Composite score ───────────────────────────────────────

def composite_score(ls, pcr, gift, cash):
    return round(
        ls.get("fii_ls_score",  0.0) * 0.35 +
        pcr.get("pcr_score",    0.0) * 0.25 +
        gift.get("gift_score",  0.0) * 0.25 +
        cash.get("cash_score",  0.0) * 0.15,
        4
    )


# ─── Main ─────────────────────────────────────────────────────

def fetch_all():
    header("FII / PCR / GIFT NIFTY FETCHER")
    log("INFO", f"Time       : {datetime.now().strftime('%d %b %Y  %H:%M IST')}")
    log("INFO", f"Trade date : {_last_trade_date()}")
    log("INFO", "Using nselib — no manual cookies needed ✅")

    ls   = fetch_fii_long_short()
    pcr  = fetch_pcr()
    gift = fetch_gift_nifty()
    cash = fetch_fii_dii_cashflow()

    score = composite_score(ls, pcr, gift, cash)

    if   score >  0.3: final_sig = "INSTITUTIONAL BULLISH 🟢"
    elif score >  0.1: final_sig = "MILD BULLISH 🟡"
    elif score > -0.1: final_sig = "NEUTRAL ↔"
    elif score > -0.3: final_sig = "MILD BEARISH 🟠"
    else:              final_sig = "INSTITUTIONAL BEARISH 🔴"

    unavail = [
        ls["fii_ls_signal"], pcr["pcr_signal"],
        gift["gift_signal"], cash["cash_signal"]
    ].count("UNAVAILABLE")

    divider()
    section("COMPOSITE INSTITUTIONAL SIGNAL")
    print(f"  FII L/S score  : {ls['fii_ls_score']:+.2f}  × 35%")
    print(f"  PCR score      : {pcr['pcr_score']:+.2f}  × 25%")
    print(f"  GIFT score     : {gift['gift_score']:+.2f}  × 25%")
    print(f"  Cash score     : {cash['cash_score']:+.2f}  × 15%")
    print(f"  {'─'*35}")
    print(f"  FINAL SCORE    : {score:+.4f}")
    print(f"  SIGNAL         : {final_sig}")
    if unavail > 0:
        print(f"  ⚠  {unavail}/4 sources unavailable "
              f"({'market closed' if unavail == 4 else 'partial data'})")
    divider()

    return {
        "fii_ls":    ls,
        "pcr":       pcr,
        "gift":      gift,
        "cash":      cash,
        "score":     score,
        "signal":    final_sig,
        "available": unavail < 4,
    }


if __name__ == "__main__":
    result = fetch_all()
    print(f"\n  Final score : {result['score']:+.4f}")
    print(f"  Signal      : {result['signal']}")
    print(f"  Available   : {result['available']}")