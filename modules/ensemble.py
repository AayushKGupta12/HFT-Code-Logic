# =============================================================
#  ensemble.py  —  ENSEMBLE SCORER + TRADE DECISION
#  📁 Place in: stock_predictor/modules/ensemble.py
#
#  Primary model : LightGBM (65%)
#  Supporting    : XGBoost (15%) + Sentiment (10%) + FII (10%)
#  Logs every prediction to predictions_log.csv
# =============================================================

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import csv
import numpy as np
from datetime import datetime, date
import warnings
warnings.filterwarnings("ignore")

from config import (
    WEIGHT_LGBM, WEIGHT_XGB, WEIGHT_SENTIMENT, WEIGHT_FII_PCR,
    MIN_CONFIDENCE, MIN_RR_RATIO, CAPITAL,
    BROKERAGE_PER_LEG, STT_SELL_PCT, NSE_TXN_PCT,
    GST_PCT, STAMP_BUY_PCT, SEBI_PCT,
    REGIME_TRENDING_ADX, REGIME_MODERATE_ADX,
    PREDICTIONS_LOG, VERBOSE
)

FIRE    = "FIRE ✅"
NO_FIRE = "NO FIRE ❌"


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


# ─── Zerodha fees ─────────────────────────────────────────────

def calc_zerodha_fees(position_size):
    brok  = min(BROKERAGE_PER_LEG, position_size * 0.0003) * 2
    stt   = position_size * STT_SELL_PCT
    txn   = position_size * NSE_TXN_PCT * 2
    gst   = (brok + txn) * GST_PCT
    stamp = position_size * STAMP_BUY_PCT
    sebi  = position_size * SEBI_PCT * 2
    return round(brok + stt + txn + gst + stamp + sebi, 2)


# ─── Trade level calculator ───────────────────────────────────

def calc_trade_levels(price, atr_val, direction):
    if direction == "UP 📈":
        entry_low  = round(price * 0.9998, 2)
        entry_high = round(price * 1.0002, 2)
        target     = round(price + atr_val * 1.5, 2)
        stop_loss  = round(price - atr_val * 1.0, 2)
        target_pct = (target    - price) / price * 100
        sl_pct     = (price     - stop_loss) / price * 100
    else:
        entry_low  = round(price * 0.9998, 2)
        entry_high = round(price * 1.0002, 2)
        target     = round(price - atr_val * 1.5, 2)
        stop_loss  = round(price + atr_val * 1.0, 2)
        target_pct = (price     - target) / price * 100
        sl_pct     = (stop_loss - price) / price * 100

    rr = round(target_pct / (sl_pct + 1e-9), 2)
    return {
        "entry_low":  entry_low,  "entry_high": entry_high,
        "target":     target,     "stop_loss":  stop_loss,
        "target_pct": round(target_pct, 2),
        "sl_pct":     round(sl_pct, 2),
        "rr_ratio":   rr,
    }


# ─── P&L calculator ───────────────────────────────────────────

def calc_pnl(price, target, stop_loss, direction, capital=CAPITAL):
    qty          = int(capital / price)
    fees         = calc_zerodha_fees(capital)
    if direction == "UP 📈":
        gross_profit = (target    - price) * qty
        gross_loss   = (price     - stop_loss) * qty
    else:
        gross_profit = (price     - target) * qty
        gross_loss   = (stop_loss - price) * qty
    return {
        "qty":          qty,
        "fees":         fees,
        "gross_profit": round(gross_profit, 2),
        "gross_loss":   round(gross_loss, 2),
        "net_profit":   round(gross_profit - fees, 2),
        "net_loss":     round(-(gross_loss + fees), 2),
    }


# ─── Direction resolver ───────────────────────────────────────

def resolve_direction(lgbm_dir, xgb_dir, sentiment_score, fii_score):
    """
    LGBM gets 3 votes (65% weight — primary model).
    XGB gets 1 vote (15%).
    Sentiment + FII get 1 vote each if strong signal.
    """
    votes = []
    votes += [1 if "UP" in lgbm_dir else -1] * 3    # LGBM primary
    votes += [1 if "UP" in xgb_dir  else -1] * 1    # XGB supporting
    votes.append(1 if sentiment_score >  0.1 else
                (-1 if sentiment_score < -0.1 else 0))
    votes.append(1 if fii_score >  0.1 else
                (-1 if fii_score < -0.1 else 0))
    return "UP 📈" if sum(votes) > 0 else "DOWN 📉"


# ─── CSV prediction logger ────────────────────────────────────

def log_prediction(row_dict):
    """
    Append one prediction row to predictions_log.csv.
    Creates header if file is new.
    """
    try:
        os.makedirs(os.path.dirname(PREDICTIONS_LOG), exist_ok=True)
        file_exists = os.path.exists(PREDICTIONS_LOG)
        with open(PREDICTIONS_LOG, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=row_dict.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(row_dict)
        log("LOG", f"Prediction saved → {PREDICTIONS_LOG}")
    except Exception as e:
        log("LOG", f"⚠  Could not write log: {e}")


# ─── Main ensemble scorer ─────────────────────────────────────

def score(
    symbol,
    xgb_result,
    lgbm_result,          # was lstm_result — now LightGBM
    sentiment_result,
    fii_result,
    regime_result,
    indicator_result,
):
    """
    Combine all model outputs into final trade decision.

    Parameters
    ----------
    symbol           : str
    xgb_result       : dict from xgb_model.predict()
    lgbm_result      : dict from lgbm_model.predict()   ← PRIMARY
    sentiment_result : dict from sentiment_engine.analyse()
    fii_result       : dict from fii_fetcher.fetch_all()
    regime_result    : dict from regime_detector.detect()
    indicator_result : dict from indicator_engine.compute()

    Returns
    -------
    dict with full trade decision + all scores
    """
    header(f"ENSEMBLE SCORER  —  {symbol}")
    log("INFO", f"Time : {datetime.now().strftime('%d %b %Y  %H:%M IST')}")

    # ── Extract scores ────────────────────────────────────────
    price   = float(indicator_result.get("price",   0))
    atr_val = float(indicator_result.get("atr_val", price * 0.01))
    atr_pct = float(indicator_result.get("atr_pct", 1.0))

    # LightGBM — PRIMARY (65%)
    lgbm_prob = float(lgbm_result.get("prob",       0.5) if lgbm_result else 0.5)
    lgbm_dir  = lgbm_result.get("direction", "DOWN 📉")  if lgbm_result else "DOWN 📉"
    lgbm_conf = float(lgbm_result.get("confidence", 0.5) if lgbm_result else 0.5)
    lgbm_avail= lgbm_result is not None and lgbm_prob != 0.5

    # XGBoost — supporting (15%)
    xgb_prob  = float(xgb_result.get("prob",       0.5) if xgb_result else 0.5)
    xgb_dir   = xgb_result.get("direction",  "DOWN 📉") if xgb_result else "DOWN 📉"

    # Sentiment — -1→+1 mapped to 0→1
    sent_score = float(sentiment_result.get("score", 0.0) if sentiment_result else 0.0)
    sent_prob  = (sent_score + 1.0) / 2.0

    # FII — -1→+1 mapped to 0→1
    fii_score  = float(fii_result.get("score", 0.0) if fii_result else 0.0)
    fii_prob   = (fii_score + 1.0) / 2.0

    # ── Dynamic weighting ─────────────────────────────────────
    # If a model returns exactly 0.5 it's a fallback — reduce its weight
    active_weights = {
        "lgbm": WEIGHT_LGBM if lgbm_avail else 0.0,
        "xgb":  WEIGHT_XGB,
        "sent": WEIGHT_SENTIMENT,
        "fii":  WEIGHT_FII_PCR,
    }
    total_w = sum(active_weights.values()) + 1e-9
    w = {k: v / total_w for k, v in active_weights.items()}

    # ── Weighted ensemble ─────────────────────────────────────
    ensemble_prob = (
        lgbm_prob * w["lgbm"] +
        xgb_prob  * w["xgb"]  +
        sent_prob * w["sent"] +
        fii_prob  * w["fii"]
    )
    ensemble_prob = round(float(ensemble_prob), 4)

    section("INDIVIDUAL MODEL SCORES")
    print(f"  LightGBM ({w['lgbm']:.0%}) : {lgbm_prob:.4f} ({lgbm_prob:.1%})  → {lgbm_dir}"
          f"{'  ✅ active' if lgbm_avail else '  ⚠ fallback'}")
    print(f"  XGBoost  ({w['xgb']:.0%}) : {xgb_prob:.4f} ({xgb_prob:.1%})  → {xgb_dir}")
    print(f"  Sentiment({w['sent']:.0%}) : {sent_prob:.4f} ({sent_prob:.1%})  score={sent_score:+.2f}")
    print(f"  FII/PCR  ({w['fii']:.0%}) : {fii_prob:.4f} ({fii_prob:.1%})  score={fii_score:+.2f}")

    section("ENSEMBLE SCORE")
    print(f"  LGBM {lgbm_prob:.4f} × {w['lgbm']:.2f} = {lgbm_prob*w['lgbm']:.4f}")
    print(f"  XGB  {xgb_prob:.4f} × {w['xgb']:.2f}  = {xgb_prob*w['xgb']:.4f}")
    print(f"  SENT {sent_prob:.4f} × {w['sent']:.2f}  = {sent_prob*w['sent']:.4f}")
    print(f"  FII  {fii_prob:.4f} × {w['fii']:.2f}  = {fii_prob*w['fii']:.4f}")
    print(f"  {'─'*38}")
    print(f"  FINAL PROB   : {ensemble_prob:.4f} ({ensemble_prob:.1%})")

    direction  = resolve_direction(lgbm_dir, xgb_dir, sent_score, fii_score)
    confidence = ensemble_prob if ensemble_prob >= 0.5 else 1 - ensemble_prob
    print(f"  DIRECTION    : {direction}")
    print(f"  CONFIDENCE   : {confidence:.1%}")

    # ── Regime ────────────────────────────────────────────────
    section("REGIME CHECK")
    regime     = regime_result.get("regime",    "MODERATE") if regime_result else "MODERATE"
    can_trade  = regime_result.get("can_trade", True)       if regime_result else True
    reg_reason = regime_result.get("reason",    "")         if regime_result else ""

    print(f"  Regime    : {regime}")
    print(f"  Can trade : {'YES ✅' if can_trade else 'NO ❌'}")
    print(f"  Reason    : {reg_reason}")

    if regime == "TRENDING":
        required_conf = MIN_CONFIDENCE
    elif regime == "MODERATE":
        required_conf = MIN_CONFIDENCE + 0.03
    else:
        required_conf = 1.0
    print(f"  Required  : {required_conf:.0%}")

    # ── Agreement check (LightGBM-centric) ───────────────────
    section("MODEL AGREEMENT CHECK")
    lgbm_up = "UP" in lgbm_dir
    xgb_up  = "UP" in xgb_dir

    # Trust LGBM if it has strong conviction (>65%)
    # Don't block if LGBM is decisive and XGB is near 50%
    lgbm_decisive = abs(lgbm_prob - 0.5) >= 0.15
    agree = lgbm_up == xgb_up or lgbm_decisive

    print(f"  LightGBM  : {lgbm_dir}  (prob={lgbm_prob:.2f})")
    print(f"  XGBoost   : {xgb_dir}  (prob={xgb_prob:.2f})")
    print(f"  LGBM decisive (≥0.15 from 0.5): {'YES ✅' if lgbm_decisive else 'NO'}")
    print(f"  Agreement : {'✅ YES' if agree else '❌ NO — both weak'}")

    # ── R:R check ─────────────────────────────────────────────
    section("RISK : REWARD CHECK")
    levels = calc_trade_levels(price, atr_val, direction)
    pnl    = calc_pnl(price, levels["target"], levels["stop_loss"], direction)
    rr_ok  = levels["rr_ratio"] >= MIN_RR_RATIO

    print(f"  Price      : ₹{price:.2f}")
    print(f"  ATR        : ₹{atr_val:.2f} ({atr_pct:.2f}%)")
    print(f"  Entry zone : ₹{levels['entry_low']} – ₹{levels['entry_high']}")
    print(f"  Target     : ₹{levels['target']}  (+{levels['target_pct']:.2f}%)")
    print(f"  Stop Loss  : ₹{levels['stop_loss']}  (-{levels['sl_pct']:.2f}%)")
    print(f"  R:R ratio  : 1 : {levels['rr_ratio']}")
    print(f"  Qty        : {pnl['qty']} shares  (₹{CAPITAL:,})")
    print(f"  Fees       : ₹{pnl['fees']}")
    print(f"  Net profit : ₹{pnl['net_profit']}  (if target hit)")
    print(f"  Net loss   : ₹{pnl['net_loss']}  (if SL hit)")

    # ── Final decision ────────────────────────────────────────
    section("FINAL DECISION")
    checks = {
        "Regime allows trade":         can_trade,
        f"Confidence ≥ {required_conf:.0%}": confidence >= required_conf,
        "Model agreement":             agree,
        f"R:R ≥ {MIN_RR_RATIO}":      rr_ok,
        "ATR > 0.3% (volatile)":      atr_pct > 0.3,
    }
    all_pass = all(checks.values())

    for check, passed in checks.items():
        print(f"  {'✅' if passed else '❌'}  {check}")

    print()
    decision = FIRE if all_pass else NO_FIRE
    print(f"  DECISION : {decision}")
    if not all_pass:
        failed = [k for k, v in checks.items() if not v]
        print(f"  BLOCKED  : {' | '.join(failed)}")

    divider()

    # ── CSV logging ───────────────────────────────────────────
    log_prediction({
        "date":           date.today().isoformat(),
        "time":           datetime.now().strftime("%H:%M"),
        "symbol":         symbol,
        "lgbm_prob":      round(lgbm_prob, 4),
        "xgb_prob":       round(xgb_prob, 4),
        "sent_score":     round(sent_score, 4),
        "fii_score":      round(fii_score, 4),
        "ensemble_prob":  ensemble_prob,
        "direction":      direction.replace("📈", "UP").replace("📉", "DOWN"),
        "confidence":     round(confidence, 4),
        "decision":       decision.replace("✅", "").replace("❌", "").strip(),
        "regime":         regime,
        "price":          price,
        "entry":          levels["entry_high"],
        "target":         levels["target"],
        "stop_loss":      levels["stop_loss"],
        "rr_ratio":       levels["rr_ratio"],
        "net_profit_est": pnl["net_profit"],
        "net_loss_est":   pnl["net_loss"],
        "actual_outcome": "",   # filled manually after trade
        "actual_pnl":     "",   # filled manually after trade
    })

    return {
        "symbol":        symbol,
        "decision":      decision,
        "fire":          all_pass,
        "direction":     direction,
        "confidence":    round(confidence, 4),
        "ensemble_prob": ensemble_prob,
        "regime":        regime,
        "lgbm_prob":     lgbm_prob,
        "xgb_prob":      xgb_prob,
        "lstm_prob":     lgbm_prob,   # backward compat alias
        "sent_score":    sent_score,
        "fii_score":     fii_score,
        "price":         price,
        "entry_low":     levels["entry_low"],
        "entry_high":    levels["entry_high"],
        "target":        levels["target"],
        "stop_loss":     levels["stop_loss"],
        "target_pct":    levels["target_pct"],
        "sl_pct":        levels["sl_pct"],
        "rr_ratio":      levels["rr_ratio"],
        "qty":           pnl["qty"],
        "fees":          pnl["fees"],
        "net_profit":    pnl["net_profit"],
        "net_loss":      pnl["net_loss"],
        "checks":        checks,
        "atr_val":       atr_val,
        "atr_pct":       atr_pct,
        "signals":       indicator_result.get("signals", {}),
        "sent_reason":   sentiment_result.get("reason", "") if sentiment_result else "",
        "fii_signal":    fii_result.get("signal", "") if fii_result else "",
    }


# ─── Standalone test ──────────────────────────────────────────

if __name__ == "__main__":
    print("  [TEST] Running ensemble with mock data...")

    result = score(
        "HDFCBANK",
        xgb_result       = {"prob": 0.42, "direction": "DOWN 📉", "confidence": 0.58},
        lgbm_result      = {"prob": 0.71, "direction": "UP 📈",   "confidence": 0.71},
        sentiment_result = {"score": 0.30, "reason": "Positive outlook"},
        fii_result       = {"score": 0.20, "signal": "MILD BULLISH 🟡"},
        regime_result    = {"regime": "TRENDING", "can_trade": True,
                            "reason": "ADX=26"},
        indicator_result = {"price": 744.55, "atr_val": 16.66,
                            "atr_pct": 2.24, "signals": {}},
    )
    print(f"\n  Decision   : {result['decision']}")
    print(f"  Direction  : {result['direction']}")
    print(f"  Confidence : {result['confidence']:.1%}")
    print(f"  LGBM prob  : {result['lgbm_prob']:.1%}")
    print(f"  XGB  prob  : {result['xgb_prob']:.1%}")