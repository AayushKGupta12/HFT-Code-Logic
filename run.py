# =============================================================
#  run.py  —  MASTER PIPELINE RUNNER
#  📁 Place in: stock_predictor/run.py
#
#  Usage:
#    python run.py              ← run immediately (test mode)
#    python run.py --auto       ← wait and run at 3:35 PM daily
#    python run.py --symbol HDFCBANK  ← force specific stock
# =============================================================

import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import argparse
import time
import traceback
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

from config import (
    PIPELINE_RUN_TIME, TOP_N_STOCKS,
    NO_TRADE_WEEKDAYS, NO_TRADE_DATES,
    LOG_DIR, VERBOSE
)

# ─── Logger (prints + saves to file) ─────────────────────────

os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "daily_run.log")

def log_write(msg):
    ts  = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")

def header(title):
    bar = "═" * 60
    log_write(bar)
    log_write(f"  {title}")
    log_write(bar)

def divider():
    log_write("  " + "─" * 56)


# ─── Import all modules ───────────────────────────────────────

def import_modules():
    """Late import so errors show clearly."""
    from modules.stock_scanner    import scan
    from modules.indicator_engine import compute
    from modules.regime_detector  import detect
    from modules.fii_fetcher      import fetch_all
    from modules.lgbm_model       import predict as lgbm_predict
    from modules.xgb_model        import predict as xgb_predict
    from modules.sentiment_engine import analyse
    from modules.ensemble         import score
    from modules.email_engine     import send_signal, send_no_trade
    return (scan, compute, detect, fetch_all,
            lgbm_predict, xgb_predict, analyse,
            score, send_signal, send_no_trade)


# ─── Single pipeline run ──────────────────────────────────────

def run_pipeline(force_symbol=None):
    """
    Full pipeline — one complete run.
    Returns list of ensemble results.
    """
    now = datetime.now()
    header(f"PIPELINE RUN  —  {now.strftime('%A, %d %b %Y  %H:%M IST')}")

    # ── Import modules ────────────────────────────────────────
    try:
        (scan, compute, detect, fetch_all,
         lgbm_predict, xgb_predict, analyse,
         score, send_signal, send_no_trade) = import_modules()
        log_write("  [INIT] All modules loaded ✅")
    except Exception as e:
        log_write(f"  [ERROR] Module import failed: {e}")
        traceback.print_exc()
        return []

    # ── Date checks ───────────────────────────────────────────
    date_str = now.strftime("%Y-%m-%d")
    weekday  = now.weekday()

    if date_str in NO_TRADE_DATES:
        reason = f"Override date {date_str} in NO_TRADE_DATES"
        log_write(f"  [SKIP] {reason}")
        send_no_trade(reason)
        return []

    if weekday in NO_TRADE_WEEKDAYS and not force_symbol:
        day_name = now.strftime("%A")
        reason   = f"Today is {day_name} — F&O expiry day. No trades."
        log_write(f"  [SKIP] {reason}")
        send_no_trade(reason)
        return []

    # ── Step 1: Scan volatile stocks ──────────────────────────
    header("STEP 1 — STOCK SCANNER")
    try:
        if force_symbol:
            import yfinance as yf
            import pandas as pd
            from datetime import timedelta
            end   = now
            start = end - timedelta(days=95)
            df = yf.download(
                f"{force_symbol}.NS",
                start=start.strftime("%Y-%m-%d"),
                end=end.strftime("%Y-%m-%d"),
                auto_adjust=True, progress=False
            )
            # yfinance sometimes returns MultiIndex columns even for a single
            # ticker — flatten so df["Close"] is a Series, not a DataFrame
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            if len(df) < 20:
                log_write(f"  [ERROR] No data for {force_symbol}")
                return []
            stocks = [{
                "symbol":  force_symbol,
                "score":   1.0,
                "metrics": {"price": float(df["Close"].iloc[-1])},
                "df":      df
            }]
            log_write(f"  [SCANNER] Forced symbol: {force_symbol}")
        else:
            stocks = scan(top_n=TOP_N_STOCKS)

        if not stocks:
            reason = "Scanner returned no stocks"
            log_write(f"  [SKIP] {reason}")
            send_no_trade(reason)
            return []

        log_write(f"  [SCANNER] Selected: {[s['symbol'] for s in stocks]}")

    except Exception as e:
        log_write(f"  [ERROR] Scanner failed: {e}")
        send_no_trade(f"Scanner error: {e}")
        return []

    # ── Step 2: FII data (fetch once for all stocks) ──────────
    header("STEP 2 — FII / PCR / GIFT NIFTY")
    try:
        fii_result = fetch_all()
        log_write(f"  [FII] Score={fii_result['score']:+.3f}  Signal={fii_result['signal']}")
    except Exception as e:
        log_write(f"  [FII] Failed: {e} — using neutral")
        fii_result = {"score": 0.0, "signal": "UNAVAILABLE", "available": False}

    # ── Process each stock ────────────────────────────────────
    results = []

    for stock in stocks:
        sym = stock["symbol"]
        df  = stock["df"]

        header(f"PROCESSING — {sym}")

        try:
            # Step 3: Indicators
            log_write(f"  [IND] Computing indicators for {sym}...")
            ind_result = compute(sym, df=df.tail(60))

            # Step 4: Regime detection
            log_write(f"  [REGIME] Detecting regime...")
            adx_val    = ind_result["features"].get("adx", .2)
            reg_result = detect(adx_value=adx_val)

            # Step 5: LSTM prediction
            log_write(f"  [LGBM] Running prediction...")
            try:
                lgbm_result = lgbm_predict(sym, df)
            except Exception as e:
                log_write(f"  [LGBM] Failed: {e} — neutral")
                lgbm_result = {
                    "prob": 0.5,
                    "direction": "DOWN 📉",
                    "confidence": 0.5
                }

            # Step 6: XGBoost prediction
            log_write(f"  [XGB] Running prediction...")
            try:
                xgb_result = xgb_predict(sym, df)
            except Exception as e:
                log_write(f"  [XGB] Failed: {e} — neutral")
                xgb_result = {
                    "prob": 0.5,
                    "direction": "DOWN 📉",
                    "confidence": 0.5
                }

            # Step 7: Sentiment
            log_write(f"  [SENT] Fetching news sentiment...")
            try:
                sent_result = analyse(sym)
            except Exception as e:
                log_write(f"  [SENT] Failed: {e} — neutral")
                sent_result = {
                    "score": 0.0,
                    "sentiment": "neutral",
                    "reason": "Unavailable",
                    "available": False
                }

            # Step 8: Ensemble
            log_write(f"  [ENSEMBLE] Scoring...")
            final = score(
                sym,
                xgb_result,
                lgbm_result,
                sent_result,
                fii_result,
                reg_result,
                ind_result,
            )

            results.append(final)

            log_write(
                f"  [RESULT] {sym} → {final['decision']} | "
                f"Confidence={final['confidence']:.1%} | "
                f"Direction={final['direction']}"
            )

        except Exception as e:
            log_write(f"  [ERROR] {sym} failed: {e}")
            traceback.print_exc()
            continue

    # ── Step 9: Send email ────────────────────────────────────
    header("STEP 9 — EMAIL")

    # Find best FIRE signal (highest confidence)
    fired = [r for r in results if r.get("fire")]

    if fired:
        best = max(fired, key=lambda x: x["confidence"])
        log_write(f"  [EMAIL] Sending FIRE signal for {best['symbol']}...")
        send_signal(best)
    else:
        # Summarise why no signal
        if results:
            reasons = []
            for r in results:
                failed = [k for k, v in r.get("checks", {}).items() if not v]
                if failed:
                    reasons.append(f"{r['symbol']}: {', '.join(failed)}")
            reason = " | ".join(reasons) if reasons else "No high-confidence signal"
        else:
            reason = "No stocks processed"

        log_write(f"  [EMAIL] Sending NO TRADE — {reason}")
        send_no_trade(reason)

    divider()
    log_write(f"  [DONE] Pipeline complete. {len(fired)} signal(s) fired.")
    log_write(f"  [LOG]  Saved to {LOG_FILE}")
    divider()

    return results


# ─── Scheduler ────────────────────────────────────────────────

def wait_until(target_time_str):
    """
    Wait until target time (HH:MM) every day.
    Prints countdown every minute.
    """
    while True:
        now    = datetime.now()
        h, m   = map(int, target_time_str.split(":"))
        target = now.replace(hour=h, minute=m, second=0, microsecond=0)

        # If already past today's time → schedule for tomorrow
        if now >= target:
            target += timedelta(days=1)

        wait_secs = (target - now).total_seconds()
        log_write(
            f"  [SCHEDULER] Next run at {target.strftime('%d %b %Y  %H:%M IST')} "
            f"({int(wait_secs/60)} min away)"
        )

        # Sleep in 60s chunks — print countdown every 10 mins
        elapsed = 0
        while elapsed < wait_secs:
            chunk   = min(600, wait_secs - elapsed)   # 10 min chunks
            time.sleep(chunk)
            elapsed += chunk
            remaining = wait_secs - elapsed
            if remaining > 60:
                log_write(
                    f"  [SCHEDULER] {int(remaining/60)} min until pipeline runs..."
                )

        # Time to run
        log_write(f"  [SCHEDULER] ⏰ It's {target_time_str} — running pipeline now!")
        yield


# ─── Entry point ──────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="NSE Stock Predictor Pipeline"
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Run automatically every day at PIPELINE_RUN_TIME (default 3:35 PM)"
    )
    parser.add_argument(
        "--symbol",
        type=str,
        default=None,
        help="Force a specific NSE symbol (e.g. --symbol HDFCBANK)"
    )
    parser.add_argument(
        "--time",
        type=str,
        default=PIPELINE_RUN_TIME,
        help=f"Override run time HH:MM (default {PIPELINE_RUN_TIME})"
    )
    args = parser.parse_args()

    if args.auto:
        # ── Scheduled mode ────────────────────────────────────
        log_write(f"  [MODE] AUTO SCHEDULER — runs daily at {args.time} IST")
        log_write(f"  [MODE] Press Ctrl+C to stop")
        try:
            for _ in wait_until(args.time):
                run_pipeline(force_symbol=args.symbol)
        except KeyboardInterrupt:
            log_write("\n  [STOP] Scheduler stopped by user.")

    else:
        # ── Immediate mode (default) ──────────────────────────
        log_write(f"  [MODE] IMMEDIATE — running pipeline now")
        if args.symbol:
            log_write(f"  [MODE] Forced symbol: {args.symbol}")
        results = run_pipeline(force_symbol=args.symbol)
        if results:
            print(f"\n  Results summary:")
            for r in results:
                print(f"    {r['symbol']:<14} {r['decision']}  "
                      f"Confidence={r['confidence']:.1%}  "
                      f"Direction={r['direction']}")