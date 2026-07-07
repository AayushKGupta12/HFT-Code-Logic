# =============================================================
#  email_engine.py  —  EMAIL SIGNAL SENDER (Resend)
#  📁 Place in: stock_predictor/modules/email_engine.py
#
#  Sends trade signal or NO TRADE email via Resend API.
#  Clean HTML email with all essential trade details.
# =============================================================

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import requests
import json
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

from config import (
    RESEND_API_KEY, EMAIL_SENDER,
    EMAIL_RECEIVER, EMAIL_SENDER_NAME,
    CAPITAL, VERBOSE
)

RESEND_SEND_URL = "https://api.resend.com/emails"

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


# ─── HTML email builder ───────────────────────────────────────

def build_signal_html(result):
    """Build HTML email for a FIRE signal."""

    direction    = result["direction"]
    symbol       = result["symbol"]
    confidence   = result["confidence"]
    entry_low    = result["entry_low"]
    entry_high   = result["entry_high"]
    target       = result["target"]
    stop_loss    = result["stop_loss"]
    target_pct   = result["target_pct"]
    sl_pct       = result["sl_pct"]
    rr           = result["rr_ratio"]
    net_profit   = result["net_profit"]
    net_loss     = result["net_loss"]
    regime       = result["regime"]
    sent_reason  = result.get("sent_reason", "")
    fii_signal   = result.get("fii_signal", "")
    signals      = result.get("signals", {})
    now          = datetime.now().strftime("%d %b %Y  %H:%M IST")

    is_up        = "UP" in direction
    dir_color    = "#16a34a" if is_up else "#dc2626"
    dir_arrow    = "▲ UP" if is_up else "▼ DOWN"
    conf_pct     = f"{confidence:.0%}"

    # Top 4 indicator signals
    sig_rows = ""
    for name, val in list(signals.items())[:4]:
        sig_rows += f"""
        <tr>
            <td style="padding:6px 10px;color:#6b7280;font-size:13px">{name.upper()}</td>
            <td style="padding:6px 10px;font-size:13px">{val}</td>
        </tr>"""

    html = f"""
<!DOCTYPE html>
<html>
<head><meta charset="UTF-8"></head>
<body style="margin:0;padding:0;background:#f3f4f6;font-family:Arial,sans-serif">
<div style="max-width:520px;margin:30px auto;background:#ffffff;
            border-radius:12px;overflow:hidden;box-shadow:0 2px 8px rgba(0,0,0,0.1)">

  <!-- Header -->
  <div style="background:{dir_color};padding:24px 28px">
    <div style="color:rgba(255,255,255,0.85);font-size:12px;margin-bottom:6px">
      NSE STOCK PREDICTOR — {now}
    </div>
    <div style="color:#ffffff;font-size:28px;font-weight:700;letter-spacing:1px">
      {symbol} &nbsp; {dir_arrow}
    </div>
    <div style="color:rgba(255,255,255,0.9);font-size:15px;margin-top:6px">
      Confidence : {conf_pct} &nbsp;|&nbsp; Regime : {regime}
    </div>
  </div>

  <!-- Trade levels -->
  <div style="padding:24px 28px">
    <table style="width:100%;border-collapse:collapse">
      <tr style="background:#f9fafb">
        <td style="padding:10px 12px;font-size:13px;color:#6b7280;
                   border-radius:6px 0 0 6px">Entry Zone</td>
        <td style="padding:10px 12px;font-size:15px;font-weight:600;
                   border-radius:0 6px 6px 0">
          ₹{entry_low} – ₹{entry_high}
        </td>
      </tr>
      <tr>
        <td style="padding:10px 12px;font-size:13px;color:#6b7280">Target</td>
        <td style="padding:10px 12px;font-size:15px;font-weight:600;color:#16a34a">
          ₹{target} &nbsp;(+{target_pct}%)
        </td>
      </tr>
      <tr style="background:#f9fafb">
        <td style="padding:10px 12px;font-size:13px;color:#6b7280;
                   border-radius:6px 0 0 6px">Stop Loss</td>
        <td style="padding:10px 12px;font-size:15px;font-weight:600;color:#dc2626;
                   border-radius:0 6px 6px 0">
          ₹{stop_loss} &nbsp;(-{sl_pct}%)
        </td>
      </tr>
      <tr>
        <td style="padding:10px 12px;font-size:13px;color:#6b7280">Risk : Reward</td>
        <td style="padding:10px 12px;font-size:15px;font-weight:600">
          1 : {rr}
        </td>
      </tr>
      <tr style="background:#f9fafb">
        <td style="padding:10px 12px;font-size:13px;color:#6b7280;
                   border-radius:6px 0 0 6px">Capital</td>
        <td style="padding:10px 12px;font-size:15px;font-weight:600;
                   border-radius:0 6px 6px 0">
          ₹{CAPITAL:,}
        </td>
      </tr>
      <tr>
        <td style="padding:10px 12px;font-size:13px;color:#6b7280">
          If target hit
        </td>
        <td style="padding:10px 12px;font-size:15px;font-weight:600;color:#16a34a">
          +₹{net_profit}
        </td>
      </tr>
      <tr style="background:#f9fafb">
        <td style="padding:10px 12px;font-size:13px;color:#6b7280;
                   border-radius:6px 0 0 6px">If SL hit</td>
        <td style="padding:10px 12px;font-size:15px;font-weight:600;color:#dc2626;
                   border-radius:0 6px 6px 0">
          ₹{net_loss}
        </td>
      </tr>
    </table>
  </div>

  <!-- Model scores -->
  <div style="padding:0 28px 20px">
    <div style="font-size:12px;font-weight:600;color:#9ca3af;
                letter-spacing:0.05em;margin-bottom:10px">MODEL SCORES</div>
    <table style="width:100%;border-collapse:collapse">
      <tr>
        <td style="padding:5px 0;font-size:13px;color:#6b7280">XGBoost</td>
        <td style="padding:5px 0;font-size:13px;font-weight:600">
          {result['xgb_prob']:.1%}
        </td>
        <td style="padding:5px 0;font-size:13px;color:#6b7280">LSTM</td>
        <td style="padding:5px 0;font-size:13px;font-weight:600">
          {result['lstm_prob']:.1%}
        </td>
      </tr>
      <tr>
        <td style="padding:5px 0;font-size:13px;color:#6b7280">Sentiment</td>
        <td style="padding:5px 0;font-size:13px;font-weight:600">
          {result['sent_score']:+.2f}
        </td>
        <td style="padding:5px 0;font-size:13px;color:#6b7280">FII/PCR</td>
        <td style="padding:5px 0;font-size:13px;font-weight:600">
          {result['fii_score']:+.2f}
        </td>
      </tr>
    </table>
  </div>

  <!-- Indicators -->
  {'<div style="padding:0 28px 20px"><div style="font-size:12px;font-weight:600;color:#9ca3af;letter-spacing:0.05em;margin-bottom:10px">KEY INDICATORS</div><table style="width:100%;border-collapse:collapse">' + sig_rows + '</table></div>' if sig_rows else ''}

  <!-- Sentiment reason -->
  {'<div style="padding:0 28px 16px"><div style="background:#f0fdf4;border-left:3px solid #16a34a;padding:10px 14px;border-radius:0 6px 6px 0"><div style="font-size:12px;color:#6b7280;margin-bottom:4px">NEWS SENTIMENT</div><div style="font-size:13px;color:#374151">' + sent_reason + '</div></div></div>' if sent_reason else ''}

  <!-- FII signal -->
  {'<div style="padding:0 28px 16px"><div style="background:#eff6ff;border-left:3px solid #3b82f6;padding:10px 14px;border-radius:0 6px 6px 0"><div style="font-size:12px;color:#6b7280;margin-bottom:4px">FII SIGNAL</div><div style="font-size:13px;color:#374151">' + fii_signal + '</div></div></div>' if fii_signal else ''}

  <!-- Entry timing -->
  <div style="padding:0 28px 24px">
    <div style="background:#fefce8;border:1px solid #fde047;
                border-radius:8px;padding:12px 16px;font-size:13px;color:#713f12">
      ⏰ &nbsp;<strong>Entry window: 9:45 AM – 9:50 AM IST</strong>
      &nbsp;|&nbsp; Hard exit: 10:30 AM
    </div>
  </div>

  <!-- Footer -->
  <div style="background:#f9fafb;padding:16px 28px;
              border-top:1px solid #e5e7eb;font-size:11px;color:#9ca3af">
    Generated by NSE Stock Predictor &nbsp;|&nbsp; {now}
    &nbsp;|&nbsp; Not SEBI registered advice. Trade at your own risk.
  </div>

</div>
</body>
</html>"""

    return html


def build_notrade_html(reason, date_str):
    """Build HTML email for NO TRADE today."""
    html = f"""
<!DOCTYPE html>
<html>
<head><meta charset="UTF-8"></head>
<body style="margin:0;padding:0;background:#f3f4f6;font-family:Arial,sans-serif">
<div style="max-width:520px;margin:30px auto;background:#ffffff;
            border-radius:12px;overflow:hidden;box-shadow:0 2px 8px rgba(0,0,0,0.1)">

  <div style="background:#6b7280;padding:24px 28px">
    <div style="color:rgba(255,255,255,0.85);font-size:12px;margin-bottom:6px">
      NSE STOCK PREDICTOR — {date_str}
    </div>
    <div style="color:#ffffff;font-size:24px;font-weight:700">
      NO TRADE TODAY
    </div>
  </div>

  <div style="padding:28px">
    <div style="font-size:15px;color:#374151;margin-bottom:16px">
      The pipeline did not find a high-confidence signal today.
    </div>
    <div style="background:#f9fafb;border-radius:8px;padding:16px;
                font-size:14px;color:#6b7280">
      <strong>Reason:</strong> {reason}
    </div>
    <div style="margin-top:16px;font-size:13px;color:#9ca3af">
      Cash is also a position. Wait for the next signal. ✅
    </div>
  </div>

  <div style="background:#f9fafb;padding:16px 28px;
              border-top:1px solid #e5e7eb;font-size:11px;color:#9ca3af">
    Generated by NSE Stock Predictor &nbsp;|&nbsp; {date_str}
  </div>
</div>
</body>
</html>"""
    return html


# ─── Send via Resend ──────────────────────────────────────────

def send_email(subject, html_body):
    """
    Send email via Resend API.
    Returns True if sent successfully.
    """
    if RESEND_API_KEY == "re_YOUR_RESEND_API_KEY_HERE":
        log("EMAIL", "⚠  Resend API key not set — skipping send")
        log("EMAIL", f"Subject would be: {subject}")
        return False

    payload = {
        "from":    f"{EMAIL_SENDER_NAME} <{EMAIL_SENDER}>",
        "to":      [EMAIL_RECEIVER],
        "subject": subject,
        "html":    html_body,
    }

    headers = {
        "Authorization": f"Bearer {RESEND_API_KEY}",
        "Content-Type":  "application/json",
    }

    try:
        resp = requests.post(
            RESEND_SEND_URL,
            headers=headers,
            json=payload,
            timeout=15
        )
        resp.raise_for_status()
        data = resp.json()
        email_id = data.get("id", "unknown")
        log("EMAIL", f"Sent ✅  id={email_id}")
        log("EMAIL", f"To      : {EMAIL_RECEIVER}")
        log("EMAIL", f"Subject : {subject}")
        return True

    except Exception as e:
        log("EMAIL", f"Send failed: {e}")
        return False


# ─── Main entry points ────────────────────────────────────────

def send_signal(result):
    """
    Send FIRE signal email from ensemble result dict.
    """
    header("EMAIL ENGINE — SIGNAL")

    symbol     = result["symbol"]
    direction  = result["direction"]
    confidence = result["confidence"]
    now        = datetime.now().strftime("%d %b %Y  %H:%M IST")
    dir_word   = "UP ▲" if "UP" in direction else "DOWN ▼"

    subject  = (
        f"SIGNAL — {symbol} {dir_word} | "
        f"Confidence {confidence:.0%} | {now}"
    )

    html = build_signal_html(result)
    ok   = send_email(subject, html)

    log("EMAIL", f"Signal email {'sent ✅' if ok else 'failed ❌'}")
    return ok


def send_no_trade(reason="No high-confidence signal found"):
    """
    Send NO TRADE today email.
    """
    header("EMAIL ENGINE — NO TRADE")

    now      = datetime.now().strftime("%d %b %Y  %H:%M IST")
    subject  = f"NO TRADE TODAY | {now}"
    html     = build_notrade_html(reason, now)
    ok       = send_email(subject, html)

    log("EMAIL", f"No-trade email {'sent ✅' if ok else 'failed ❌'}")
    return ok


# ─── Standalone test ──────────────────────────────────────────

if __name__ == "__main__":

    # Mock ensemble result
    mock_result = {
        "symbol":      "HDFCBANK",
        "direction":   "UP 📈",
        "confidence":  0.76,
        "entry_low":   1840.50,
        "entry_high":  1842.00,
        "target":      1875.20,
        "stop_loss":   1819.80,
        "target_pct":  1.78,
        "sl_pct":      1.21,
        "rr_ratio":    1.47,
        "net_profit":  847.50,
        "net_loss":    -603.20,
        "regime":      "TRENDING",
        "xgb_prob":    0.74,
        "lstm_prob":   0.61,
        "sent_score":  0.45,
        "fii_score":   0.30,
        "sent_reason": "Strong Q4 results expected, analyst upgrades",
        "fii_signal":  "MILD BULLISH 🟡",
        "signals": {
            "rsi":    "42.1 — NEUTRAL",
            "macd":   "Hist=0.42 Rising ↑",
            "vwap":   "Dev=-0.31% — Below VWAP 🟢",
            "volume": "2.1x — HIGH spike 🟢",
        }
    }

    print("  Testing SIGNAL email...")
    send_signal(mock_result)

    print("\n  Testing NO TRADE email...")
    send_no_trade("ADX=14 — market is choppy today")