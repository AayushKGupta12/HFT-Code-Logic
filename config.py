# =============================================================
#  config.py  —  CENTRAL SETTINGS FOR STOCK PREDICTOR
#  📁 Place in: stock_predictor/config.py
#  Every other module imports from here. Edit only this file.
# =============================================================

# ─── API KEYS ────────────────────────────────────────────────
# Mistral API — sign up free at: https://console.mistral.ai
# Free experiment tier — no credit card needed to start
# Model: mistral-small-latest (fast, cheap, full JSON mode)
MISTRAL_API_KEY     = "UcNtGzSgqS8eI2CdreZM3PE5RhtdcjcE"
MISTRAL_MODEL       = "mistral-small-latest"
MISTRAL_API_URL     = "https://api.mistral.ai/v1/chat/completions"

# NewsData.io — sign up free at: https://newsdata.io
# Free tier: 200 credits/day, 10 articles/credit = 2000 articles/day
# Get key at: newsdata.io → Dashboard → API Key
NEWSDATA_API_KEY    = "pub_727ab1d20b1946d9b9e44b6b298ab23a"
NEWSDATAIO_URL      = "https://newsdata.io/api/1/news"

# Alpha Vantage — backup OHLCV data (free at alphavantage.co)
ALPHA_VANTAGE_KEY   = "1UAHJFNCW7F51JVLE" #used 2306165@kiit.ac.in Email id

# ─── EMAIL SETTINGS (Resend) ─────────────────────────────────
# Sign up free at: https://resend.com
# Free tier: 3,000 emails/month — more than enough
# Get API key from: resend.com/api-keys
# Verify your domain OR use onboarding@resend.dev for testing
RESEND_API_KEY      = "re_PDpZ96Kq_Mxcfd7WVybs5aza2Jkfgd4b7"   # starts with re_
EMAIL_SENDER        = "onboarding@resend.dev"         # verified sender
EMAIL_RECEIVER      = "aayushguptaz@gmail.com"         # where signal goes
EMAIL_SENDER_NAME   = "NSE Stock Predictor"            # display name

# ─── TRADING SETTINGS ────────────────────────────────────────
CAPITAL             = 500         # your intraday capital in ₹
BROKERAGE_PER_LEG   = 20             # Zerodha flat ₹20 per order
STT_SELL_PCT        = 0.00025        # 0.025% STT on sell side only
NSE_TXN_PCT         = 0.0000297      # NSE transaction charge both sides
GST_PCT             = 0.18           # 18% GST on brokerage
STAMP_BUY_PCT       = 0.00003        # Stamp duty on buy side
SEBI_PCT            = 0.000001       # SEBI charge per side

# ─── PREDICTION SETTINGS ─────────────────────────────────────
LOOKBACK_DAYS       = 60             # days of history for model
TOP_N_STOCKS        = 3              # how many stocks to scan daily
MIN_CONFIDENCE      = 0.62           # minimum calibrated confidence to fire
MIN_RR_RATIO        = 1.2            # minimum risk:reward to fire signal
MIN_ADX_TREND       = 20             # ADX below this = choppy = no trade

# ─── TRADE TIMING (IST) ──────────────────────────────────────
ENTRY_TIME_START    = "09:45"        # earliest entry
ENTRY_TIME_END      = "09:50"        # latest entry
HARD_EXIT_TIME      = "10:30"        # force exit regardless
PIPELINE_RUN_TIME   = "15:35"        # pipeline runs daily after close

# ─── STOCK UNIVERSE ──────────────────────────────────────────
# Nifty 200 — liquid, F&O eligible, high-beta candidates
NIFTY200 = [
    "TCS",         "HDFCBANK",    "ICICIBANK",  "BHARTIARTL",
    "SBIN",       "INFY",     "HINDUNILVR",  "ITC",        "KOTAKBANK",
    "LT",         "AXISBANK",    "ADANIENT",   "MARUTI",
    "SUNPHARMA",  "TITAN",       "WIPRO",       "ULTRACEMCO", "BAJFINANCE",
    "ASIANPAINT", "ONGC",        "NTPC",        "POWERGRID",  "TECHM",
    "TATASTEEL",  "JSWSTEEL",    "HCLTECH",     "INDUSINDBK", "BAJAJFINSV",
    "COALINDIA",  "VEDL",        "HINDALCO",    "GRASIM",     "CIPLA",
    "DRREDDY",    "DIVISLAB",    "EICHERMOT",   "HEROMOTOCO", "BPCL",
    "TATACONSUM", "SBILIFE",     "HDFCLIFE",    "M&M",        "APOLLOHOSP",
    "ADANIPORTS", "ADANIPOWER",  "TRENT",       "ETERNAL",     "IRCTC",
    "SAIL",       "PNB",         "BANKBARODA",  "CANBK",      "UNIONBANK",
    "NHPC",       "RECLTD",      "PFC",         "IRFC",       "HUDCO",
    "BHEL",       "HAL",         "BEL",         "TATACHEM",   "TATAPOWER",
    "TORNTPOWER", "SUZLON",      "INOXWIND",    "DLF",        "GODREJPROP",
    "ZYDUSLIFE",  "LUPIN",       "AUROPHARMA",  "GLENMARK",   "MUTHOOTFIN",
    "CHOLAFIN",   "MANAPPURAM",  "BAJAJ-AUTO",  "TVSMOTOR",  "MOTHERSON",
    "BALKRISIND", "APOLLOTYRE",  "MRF",         "CEATLTD",    "DIXON",
    "HAVELLS",    "VOLTAS",      "WHIRLPOOL",   "CROMPTON",   "POLYCAB",
    "ABFRL",      "PAGEIND",       "RADICO",     "UBL",
    "NAUKRI",     "DMART",       "JUBLFOOD",    "DEVYANI",    "WESTLIFE",
]

# ─── MODEL ENSEMBLE WEIGHTS ──────────────────────────────────
WEIGHT_XGB          = 0.15    # Demotivted untill validated        # XGBoost (calibrated) — main predictor
WEIGHT_LGBM         = 0.65    # primary — proven AUC ~0.70          # BiLSTM + Attention — sequence model
WEIGHT_SENTIMENT    = 0.15           # Mistral sentiment score
WEIGHT_FII_PCR      = 0.10           # FII Long/Short + Put/Call ratio

# ─── MISTRAL SENTIMENT PROMPT SETTINGS ───────────────────────
MISTRAL_MAX_TOKENS  = 300            # keep responses short + fast
MISTRAL_TEMPERATURE = 0.1            # low temp = consistent JSON output
MISTRAL_NEWS_LIMIT  = 5              # max news headlines per stock call

# ─── INDICATOR PARAMETERS ────────────────────────────────────
RSI_PERIOD          = 14
MACD_FAST           = 12
MACD_SLOW           = 26
MACD_SIGNAL         = 9
BB_PERIOD           = 20
BB_STD              = 2
EMA_SHORT           = 9
EMA_MID             = 21
EMA_LONG            = 50
ATR_PERIOD          = 14
ADX_PERIOD          = 14
STOCH_PERIOD        = 14
OBV_SLOPE_DAYS      = 5
SR_WINDOW           = 20
VOLUME_AVG_DAYS     = 20
RS_PERIOD           = 20             # Relative Strength vs Nifty (days)

# ─── REGIME THRESHOLDS ───────────────────────────────────────
REGIME_TRENDING_ADX = 25             # ADX > 25  → trending → trade
REGIME_MODERATE_ADX = 18             # ADX 18–25 → moderate → cautious
REGIME_VIX_PANIC    = 20             # India VIX spike % → no trade

# ─── FILE PATHS ──────────────────────────────────────────────
import os
BASE_DIR            = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR           = os.path.join(BASE_DIR, "models")
DATA_DIR            = os.path.join(BASE_DIR, "data")
LOG_DIR             = os.path.join(BASE_DIR, "logs")
TRAINING_DIR        = os.path.join(DATA_DIR, "training_data")
PREDICTIONS_LOG     = os.path.join(DATA_DIR, "predictions_log.csv")
LSTM_MODEL_PATH     = os.path.join(MODEL_DIR, "lstm_weights.keras")
XGB_MODEL_PATH      = os.path.join(MODEL_DIR, "xgb_model.pkl")
CALIBRATOR_PATH     = os.path.join(MODEL_DIR, "xgb_calibrated.pkl")

# ─── NO-TRADE OVERRIDE DATES (add manually) ──────────────────
# Format: "YYYY-MM-DD"
NO_TRADE_DATES = [
    # "2025-02-01",   # Union Budget
    # "2025-04-09",   # RBI Policy
]

# ─── SKIP DAYS OF WEEK ───────────────────────────────────────
# 0=Monday 1=Tuesday 2=Wednesday 3=Thursday 4=Friday
NO_TRADE_WEEKDAYS   = [0]            # Skip Tuesday — NSE F&O expiry day # for tril

# ─── PRINT / LOG SETTINGS ────────────────────────────────────
VERBOSE             = True           # Print all steps to console
LOG_TO_FILE         = True           # Save output to logs/daily_run.log


# ─── QUICK SELF-TEST ─────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  CONFIG SELF-TEST")
    print("=" * 55)
    print(f"  Sentiment model  : {MISTRAL_MODEL}")
    print(f"  Capital          : ₹{CAPITAL:,}")
    print(f"  Lookback window  : {LOOKBACK_DAYS} days")
    print(f"  Top N stocks     : {TOP_N_STOCKS}")
    print(f"  Min confidence   : {MIN_CONFIDENCE*100:.0f}%")
    print(f"  Min R:R          : 1:{MIN_RR_RATIO}")
    print(f"  Entry window     : {ENTRY_TIME_START} – {ENTRY_TIME_END} IST")
    print(f"  Hard exit        : {HARD_EXIT_TIME} IST")
    print(f"  Pipeline runs at : {PIPELINE_RUN_TIME} IST")
    print(f"  Skip weekdays    : {NO_TRADE_WEEKDAYS}  (1 = Tuesday)")
    print(f"  Stock universe   : {len(NIFTY200)} stocks")
    print(f"  Weights          : XGB={WEIGHT_XGB} | LSTM={WEIGHT_LSTM} "
          f"| Mistral={WEIGHT_SENTIMENT} | FII={WEIGHT_FII_PCR}")
    print(f"  BASE_DIR         : {BASE_DIR}")
    print(f"  MODEL_DIR        : {MODEL_DIR}")
    print(f"  Calibrator path  : {CALIBRATOR_PATH}")
    print("=" * 55)
    print("  config.py loaded successfully ✅")