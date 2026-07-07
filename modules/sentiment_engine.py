# =============================================================
#  sentiment_engine.py  —  NEWS SENTIMENT ENGINE
#  📁 Place in: stock_predictor/modules/sentiment_engine.py
#
#  1. Fetches latest news from NewsData.io
#  2. Sends to Mistral API in strict JSON mode
#  3. Returns structured sentiment score (-1 to +1)
# =============================================================

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import requests
import json
import time
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

from config import (
    MISTRAL_API_KEY, MISTRAL_MODEL,
    MISTRAL_API_URL, MISTRAL_MAX_TOKENS,
    MISTRAL_TEMPERATURE, MISTRAL_NEWS_LIMIT,
    NEWSDATA_API_KEY, NEWSDATAIO_URL,
    VERBOSE
)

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


# ─── NSE symbol → company name map ───────────────────────────
# NewsData.io searches by company name, not ticker

SYMBOL_TO_COMPANY = {
    "RELIANCE":    "Reliance Industries",
    "TCS":         "Tata Consultancy Services",
    "HDFCBANK":    "HDFC Bank",
    "ICICIBANK":   "ICICI Bank",
    "BHARTIARTL":  "Bharti Airtel",
    "SBIN":        "State Bank of India",
    "INFY":        "Infosys",
    "HINDUNILVR":  "Hindustan Unilever",
    "ITC":         "ITC Limited",
    "KOTAKBANK":   "Kotak Mahindra Bank",
    "LT":          "Larsen Toubro",
    "AXISBANK":    "Axis Bank",
    "ETERNAL":     "Zomato",
    "ADANIENT":    "Adani Enterprises",
    "MARUTI":      "Maruti Suzuki",
    "SUNPHARMA":   "Sun Pharmaceutical",
    "TITAN":       "Titan Company",
    "WIPRO":       "Wipro",
    "ULTRACEMCO":  "UltraTech Cement",
    "BAJFINANCE":  "Bajaj Finance",
    "TATASTEEL":   "Tata Steel",
    "JSWSTEEL":    "JSW Steel",
    "HCLTECH":     "HCL Technologies",
    "BAJAJ-AUTO":  "Bajaj Auto",
    "TVSMOTOR":    "TVS Motor",
    "HAL":         "Hindustan Aeronautics",
    "BEL":         "Bharat Electronics",
    "BHEL":        "Bharat Heavy Electricals",
    "ONGC":        "Oil and Natural Gas Corporation",
    "NTPC":        "NTPC Limited",
    "POWERGRID":   "Power Grid Corporation",
    "COALINDIA":   "Coal India",
    "DLF":         "DLF Limited",
    "IRCTC":       "IRCTC",
    "ADANIPORTS":  "Adani Ports",
    "TATACHEM":    "Tata Chemicals",
    "TATAPOWER":   "Tata Power",
    "M&M":         "Mahindra and Mahindra",
    "APOLLOHOSP":  "Apollo Hospitals",
    "DRREDDY":     "Dr Reddys Laboratories",
    "CIPLA":       "Cipla",
    "LUPIN":       "Lupin Pharmaceuticals",
    "DIVISLAB":    "Divi's Laboratories",
    "INDUSINDBK":  "IndusInd Bank",
    "BAJAJFINSV":  "Bajaj Finserv",
    "PNB":         "Punjab National Bank",
    "SBIN":        "State Bank India",
    "BANKBARODA":  "Bank of Baroda",
    "SAIL":        "Steel Authority India",
    "SUZLON":      "Suzlon Energy",
    "ZYDUSLIFE":   "Zydus Lifesciences",
    "DMART":       "Avenue Supermarts DMart",
    "NAUKRI":      "Info Edge Naukri",
    "NIFTY":       "Nifty 50 Index",
    "BSE":         "BSE Sensex Index",

}

def get_company_name(symbol):
    """Returns company name for search, falls back to symbol."""
    return SYMBOL_TO_COMPANY.get(symbol.upper(), symbol)


# ─── 1. NewsData.io fetcher ───────────────────────────────────

def fetch_news(symbol, max_articles=None):
    """
    Fetch latest news headlines for a stock from NewsData.io.

    Returns list of dicts: [{title, description, pubDate, source}]
    Free tier: 200 credits/day, ~10 articles per call.
    """
    if max_articles is None:
        max_articles = MISTRAL_NEWS_LIMIT

    section(f"NEWS FETCH — {symbol}")

    company = get_company_name(symbol)
    log("NEWS", f"Searching for : '{company}'")

    params = {
        "apikey":   NEWSDATA_API_KEY,
        "q":        f"{company} stock NSE India",
        "language": "en",
        "category": "business",
        "size":     10,
    }

    try:
        resp = requests.get(NEWSDATAIO_URL, params=params, timeout=12)
        resp.raise_for_status()
        data = resp.json()

        if data.get("status") != "success":
            raise ValueError(f"NewsData error: {data.get('message', 'unknown')}")

        articles = data.get("results", [])

        if not articles:
            log("NEWS", "No articles found — using neutral sentiment")
            return []

        # Extract clean headlines
        headlines = []
        for art in articles[:max_articles]:
            title = art.get("title", "").strip()
            desc  = (art.get("description") or "").strip()[:150]
            date  = art.get("pubDate", "")[:10]
            src   = art.get("source_id", "")

            if title:
                headlines.append({
                    "title":       title,
                    "description": desc,
                    "date":        date,
                    "source":      src,
                })
                log("NEWS", f"  [{date}] {src}: {title[:60]}...")

        log("NEWS", f"Fetched {len(headlines)} articles ✅")
        return headlines

    except Exception as e:
        log("NEWS", f"Fetch failed: {e}")
        return []


# ─── 2. Mistral sentiment analyser ───────────────────────────

MISTRAL_SYSTEM_PROMPT = """You are a financial sentiment analyst specialising in Indian stock markets (NSE/BSE).

Analyse the news headlines provided and return ONLY a JSON object — no explanation, no markdown, no extra text.

Required JSON format:
{
  "sentiment": "bullish" | "bearish" | "neutral",
  "score": <float between -1.0 and 1.0>,
  "confidence": <float between 0.0 and 1.0>,
  "reason": "<one sentence explaining the sentiment>",
  "key_events": ["<event 1>", "<event 2>"],
  "impact_duration": "intraday" | "short_term" | "long_term"
}

Scoring guide:
  +0.8 to +1.0 = very bullish (strong earnings beat, major contract win, upgrade)
  +0.4 to +0.8 = bullish (positive guidance, sector tailwind)
  +0.1 to +0.4 = mildly bullish
  -0.1 to +0.1 = neutral
  -0.4 to -0.1 = mildly bearish
  -0.8 to -0.4 = bearish (earnings miss, regulatory issue)
  -1.0 to -0.8 = very bearish (fraud, major loss, delisting risk)

Focus only on next-day intraday impact for NSE trading."""


def analyse_sentiment(symbol, headlines):
    """
    Send headlines to Mistral API and get structured JSON sentiment.

    Returns dict:
        sentiment, score, confidence, reason, key_events,
        impact_duration, raw_response
    """
    section(f"MISTRAL SENTIMENT — {symbol}")

    if not headlines:
        log("MISTRAL", "No headlines — returning neutral")
        return _neutral_sentiment(symbol, "No news available")

    if MISTRAL_API_KEY == "YOUR_MISTRAL_API_KEY_HERE":
        log("MISTRAL", "⚠  API key not set — returning neutral")
        return _neutral_sentiment(symbol, "API key not configured")

    # Build user message
    news_text = f"Stock: {symbol} ({get_company_name(symbol)})\n\n"
    news_text += "Recent headlines:\n"
    for i, h in enumerate(headlines, 1):
        news_text += f"{i}. [{h['date']}] {h['title']}\n"
        if h["description"]:
            news_text += f"   {h['description']}\n"

    news_text += "\nAnalyse sentiment for next-day NSE intraday trading."

    log("MISTRAL", f"Sending {len(headlines)} headlines to {MISTRAL_MODEL}...")

    payload = {
        "model":       MISTRAL_MODEL,
        "max_tokens":  MISTRAL_MAX_TOKENS,
        "temperature": MISTRAL_TEMPERATURE,
        "response_format": {"type": "json_object"},   # strict JSON mode
        "messages": [
            {"role": "system", "content": MISTRAL_SYSTEM_PROMPT},
            {"role": "user",   "content": news_text},
        ],
    }

    headers = {
        "Authorization": f"Bearer {MISTRAL_API_KEY}",
        "Content-Type":  "application/json",
        "Accept":        "application/json",
    }

    try:
        resp = requests.post(
            MISTRAL_API_URL,
            headers=headers,
            json=payload,
            timeout=20
        )
        resp.raise_for_status()
        data = resp.json()

        # Extract content
        raw = data["choices"][0]["message"]["content"]
        log("MISTRAL", f"Raw response: {raw[:120]}...")

        # Parse JSON
        result = json.loads(raw)

        # Validate required fields
        score      = float(result.get("score", 0.0))
        score      = max(-1.0, min(1.0, score))   # clamp
        sentiment  = result.get("sentiment", "neutral")
        confidence = float(result.get("confidence", 0.5))
        reason     = result.get("reason", "")
        key_events = result.get("key_events", [])
        impact     = result.get("impact_duration", "intraday")

        log("MISTRAL", f"Sentiment  : {sentiment}")
        log("MISTRAL", f"Score      : {score:+.2f}")
        log("MISTRAL", f"Confidence : {confidence:.0%}")
        log("MISTRAL", f"Reason     : {reason}")
        if key_events:
            for e in key_events:
                log("MISTRAL", f"  Event    : {e}")
        log("MISTRAL", f"Impact     : {impact}")

        return {
            "symbol":          symbol,
            "sentiment":       sentiment,
            "score":           score,
            "confidence":      confidence,
            "reason":          reason,
            "key_events":      key_events,
            "impact_duration": impact,
            "headlines_used":  len(headlines),
            "raw_response":    raw,
            "available":       True,
        }

    except json.JSONDecodeError as e:
        log("MISTRAL", f"JSON parse error: {e} — neutral fallback")
        return _neutral_sentiment(symbol, "JSON parse failed")

    except Exception as e:
        log("MISTRAL", f"API error: {e} — neutral fallback")
        return _neutral_sentiment(symbol, str(e))


# ─── Fallback ─────────────────────────────────────────────────

def _neutral_sentiment(symbol, reason=""):
    return {
        "symbol":          symbol,
        "sentiment":       "neutral",
        "score":           0.0,
        "confidence":      0.3,
        "reason":          reason or "No data",
        "key_events":      [],
        "impact_duration": "intraday",
        "headlines_used":  0,
        "raw_response":    "",
        "available":       False,
    }


# ─── 3. Main entry point ──────────────────────────────────────

def analyse(symbol):
    """
    Full pipeline: fetch news → analyse → return sentiment dict.

    Parameters
    ----------
    symbol : str  NSE symbol e.g. "HDFCBANK"

    Returns
    -------
    dict with keys:
        symbol, sentiment, score (-1 to +1),
        confidence, reason, key_events,
        impact_duration, available
    """
    header(f"SENTIMENT ENGINE  —  {symbol}")
    log("INFO", f"Time    : {datetime.now().strftime('%d %b %Y  %H:%M IST')}")
    log("INFO", f"Company : {get_company_name(symbol)}")

    # Step 1 — fetch news
    headlines = fetch_news(symbol)

    # Step 2 — analyse with Mistral
    result = analyse_sentiment(symbol, headlines)

    # Step 3 — print summary
    divider()
    section("SENTIMENT SUMMARY")
    sentiment_icon = (
        "🟢 BULLISH" if result["score"] > 0.1
        else "🔴 BEARISH" if result["score"] < -0.1
        else "↔ NEUTRAL"
    )
    print(f"  Symbol     : {symbol}")
    print(f"  Sentiment  : {sentiment_icon}")
    print(f"  Score      : {result['score']:+.2f}  (used as 15% of ensemble)")
    print(f"  Confidence : {result['confidence']:.0%}")
    print(f"  Reason     : {result['reason']}")
    print(f"  Available  : {result['available']}")
    divider()

    return result


# ─── Standalone test ──────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="HDFCBANK",
                        help="NSE symbol to analyse")
    args = parser.parse_args()

    result = analyse(args.symbol)

    print(f"\n  Final sentiment score : {result['score']:+.2f}")
    print(f"  Sentiment             : {result['sentiment']}")
    print(f"  Used in ensemble as   : 15% weight")