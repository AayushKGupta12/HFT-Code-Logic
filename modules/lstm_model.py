# =============================================================
#  lstm_model.py  —  BiLSTM + ATTENTION MODEL
#  📁 Place in: stock_predictor/modules/lstm_model.py
#
#  Builds, trains and saves a BiLSTM + Attention model.
#  Label: did price rise from 9:45 AM → 10:30 AM next day?
#  Input: 60 days × 25 features (OHLCV + indicators)
#  Output: probability of UP move (calibrated)
# =============================================================

import sys, os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"          # suppress TF noise
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import yfinance as yf
import pickle
import warnings
warnings.filterwarnings("ignore")

from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

import tensorflow as tf
import keras
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import (
    Input, LSTM, Bidirectional, Dense, Dropout,
    Multiply, Softmax, GlobalAveragePooling1D
)

from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)
from tensorflow.keras.optimizers import Adam
import tensorflow.keras.backend as K

from config import (
    LOOKBACK_DAYS, NIFTY200,
    LSTM_MODEL_PATH, MODEL_DIR,
    RSI_PERIOD, MACD_FAST, MACD_SLOW, MACD_SIGNAL,
    BB_PERIOD, BB_STD, EMA_SHORT, EMA_MID, EMA_LONG,
    ATR_PERIOD, ADX_PERIOD, VERBOSE
)

SEQUENCE_LEN   = LOOKBACK_DAYS          # 60 days lookback
N_FEATURES     = 25                     # OHLCV + 20 indicators
TRAIN_YEARS    = 2                      # years of history for training
BATCH_SIZE     = 32
MAX_EPOCHS     = 100                    # early stopping will cut this
LEARNING_RATE  = 0.001
DROPOUT_RATE   = 0.3


# ─── Print helpers ────────────────────────────────────────────

def header(title):
    print("\n" + "═" * 60)
    print(f"  {title}")
    print("═" * 60)

def log(tag, msg):
    if VERBOSE:
        print(f"  [{tag}] {msg}")

def divider():
    print("  " + "─" * 56)


# ─── Indicator calculations (self-contained) ─────────────────
# Duplicated here so lstm_model.py runs standalone

def _rsi(c, p=RSI_PERIOD):
    d = c.diff()
    g = d.clip(lower=0).ewm(com=p-1, min_periods=p).mean()
    l = (-d).clip(lower=0).ewm(com=p-1, min_periods=p).mean()
    return 100 - 100 / (1 + g / (l + 1e-9))

def _macd_hist(c):
    e1 = c.ewm(span=MACD_FAST,   adjust=False).mean()
    e2 = c.ewm(span=MACD_SLOW,   adjust=False).mean()
    sig = (e1-e2).ewm(span=MACD_SIGNAL, adjust=False).mean()
    return (e1 - e2) - sig

def _bb_pct(c, p=BB_PERIOD, s=BB_STD):
    mid = c.rolling(p).mean()
    std = c.rolling(p).std()
    return (c - (mid - s*std)) / (2*s*std + 1e-9)

def _ema(c, span):
    return c.ewm(span=span, adjust=False).mean()

def _atr(h, l, c, p=ATR_PERIOD):
    tr = pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    return tr.ewm(com=p-1, min_periods=p).mean()

def _adx(h, l, c, p=ADX_PERIOD):
    atr = _atr(h, l, c, p)
    up, dn = h.diff(), -l.diff()
    pdm = up.where((up>dn)&(up>0), 0.0)
    ndm = dn.where((dn>up)&(dn>0), 0.0)
    pdi = 100*pdm.ewm(com=p-1,min_periods=p).mean()/(atr+1e-9)
    ndi = 100*ndm.ewm(com=p-1,min_periods=p).mean()/(atr+1e-9)
    dx  = 100*(pdi-ndi).abs()/(pdi+ndi+1e-9)
    return dx.ewm(com=p-1, min_periods=p).mean(), pdi, ndi

def _obv(c, v):
    return (v * np.sign(c.diff().fillna(0))).cumsum()

def _vwap(h, l, c, v):
    tp = (h+l+c)/3
    return (tp*v).cumsum()/(v.cumsum()+1e-9)

def _vol_ratio(v, p=20):
    return v / (v.rolling(p).mean() + 1e-9)

def _stoch_k(c, p=14):
    mn = c.rolling(p).min()
    mx = c.rolling(p).max()
    return (c - mn) / (mx - mn + 1e-9) * 100


# ─── Feature builder ─────────────────────────────────────────

def build_features(df):
    """
    Build 25-feature matrix from OHLCV DataFrame.
    Returns DataFrame with same index as df.
    """
    o = df["Open"].squeeze()
    h = df["High"].squeeze()
    l = df["Low"].squeeze()
    c = df["Close"].squeeze()
    v = df["Volume"].squeeze()

    adx_s, pdi, ndi = _adx(h, l, c)
    e9  = _ema(c, EMA_SHORT)
    e21 = _ema(c, EMA_MID)
    e50 = _ema(c, EMA_LONG)

    feats = pd.DataFrame(index=df.index)

    # Price-derived
    feats["returns_1d"]     = c.pct_change()
    feats["returns_5d"]     = c.pct_change(5)
    feats["high_low_pct"]   = (h - l) / (c + 1e-9)
    feats["close_open_pct"] = (c - o) / (o + 1e-9)

    # Volume
    feats["vol_ratio"]      = _vol_ratio(v)
    feats["vol_returns"]    = v.pct_change().clip(-5, 5)

    # Trend
    feats["ema9_dist"]      = (c - e9)  / (e9  + 1e-9)
    feats["ema21_dist"]     = (c - e21) / (e21 + 1e-9)
    feats["ema50_dist"]     = (c - e50) / (e50 + 1e-9)
    feats["ema_aligned"]    = ((e9>e21)&(e21>e50)).astype(float) - \
                              ((e9<e21)&(e21<e50)).astype(float)

    # Momentum
    feats["rsi"]            = _rsi(c) / 100.0          # normalise to 0-1
    feats["macd_hist"]      = _macd_hist(c)
    feats["stoch_k"]        = _stoch_k(c) / 100.0

    # Volatility
    feats["bb_pct"]         = _bb_pct(c).clip(0, 1)
    feats["atr_pct"]        = _atr(h, l, c) / (c + 1e-9)

    # Trend strength
    feats["adx"]            = adx_s / 100.0
    feats["pdi_ndi_diff"]   = (pdi - ndi) / 100.0

    # Volume-price
    obv  = _obv(c, v)
    feats["obv_slope"]      = obv.diff(5) / (v.mean() + 1e-9)
    vwap = _vwap(h, l, c, v)
    feats["vwap_dev"]       = (c - vwap) / (vwap + 1e-9)

    # Support/Resistance distance
    feats["dist_support"]   = (c - c.rolling(20).min())  / (c + 1e-9)
    feats["dist_resist"]    = (c.rolling(20).max() - c)  / (c + 1e-9)

    # Candlestick
    body  = (c - o).abs()
    rng   = (h - l).clip(lower=1e-9)
    feats["body_ratio"]     = (body / rng).clip(0, 1)
    feats["upper_wick"]     = (h - pd.concat([c,o],axis=1).max(axis=1)) / rng
    feats["lower_wick"]     = (pd.concat([c,o],axis=1).min(axis=1) - l) / rng

    # Market-relative features (more signal for LSTM)
    feats["log_return_1d"]  = np.log1p(c.pct_change())
    feats["log_return_5d"]  = np.log1p(c.pct_change(5))
    feats["volatility_10d"] = c.pct_change().rolling(10).std()
    feats["vol_expansion"]  = (
        c.pct_change().rolling(5).std() /
        (c.pct_change().rolling(20).std() + 1e-9)
    )

    return feats.astype(float)


# ─── Label builder ────────────────────────────────────────────

def build_labels(df):
    # Label = 1 if next day return > +0.3% vs Nifty baseline
    # Filters out noise — only labels meaningful up moves
    next_close = df["Close"].squeeze().shift(-1)
    curr_close = df["Close"].squeeze()
    fwd_return = (next_close - curr_close) / (curr_close + 1e-9) * 100
    label = (fwd_return > 0.3).astype(int)
    return label


# ─── Data fetcher ────────────────────────────────────────────

def fetch_training_data(symbols, years=TRAIN_YEARS):
    """
    Download N years of daily OHLCV for training.
    Returns dict { symbol: DataFrame }
    """
    header(f"DATA FETCH — {years} years training data")
    end   = datetime.now()
    start = end - timedelta(days=years * 365 + 30)

    log("FETCH", f"Period : {start.strftime('%d %b %Y')} → {end.strftime('%d %b %Y')}")
    log("FETCH", f"Symbols: {len(symbols)}")

    tickers = [f"{s}.NS" for s in symbols]
    raw = yf.download(
        tickers, start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        group_by="ticker", auto_adjust=True,
        progress=False, threads=True
    )

    data = {}
    for sym in symbols:
        try:
            tk = f"{sym}.NS"
            df = raw[tk].copy() if isinstance(raw.columns, pd.MultiIndex) else raw.copy()
            df.dropna(inplace=True)
            if len(df) >= SEQUENCE_LEN + 10:
                data[sym] = df
        except Exception:
            pass

    log("FETCH", f"Loaded {len(data)} stocks ✅")
    return data


# ─── Sequence builder ─────────────────────────────────────────

def build_sequences(data_dict, scaler=None, fit_scaler=True):
    """
    Convert raw OHLCV dict → (X, y) sequences for LSTM.
    X shape: (samples, SEQUENCE_LEN, N_FEATURES)
    y shape: (samples,)
    """
    header("BUILDING SEQUENCES")

    all_X, all_y = [], []
    total_samples = 0

    for sym, df in data_dict.items():
        try:
            feats  = build_features(df)
            labels = build_labels(df)

            # Align and drop NaN
            combined = pd.concat([feats, labels.rename("label")], axis=1).dropna()
            F = combined.drop("label", axis=1).values
            L = combined["label"].values

            if len(F) < 200:
                continue

            # Create rolling windows
            for i in range(SEQUENCE_LEN, len(F) - 1):
                all_X.append(F[i-SEQUENCE_LEN:i])   # 60 × 25
                all_y.append(L[i])                   # 0 or 1

            total_samples += len(F) - SEQUENCE_LEN - 1
            log("SEQ", f"{sym:<14}: {len(F)-SEQUENCE_LEN-1} sequences")

        except Exception as e:
            log("SEQ", f"{sym}: skipped — {e}")

    X = np.array(all_X, dtype=np.float32)
    y = np.array(all_y, dtype=np.float32)

    # Replace any remaining NaN/Inf
    X = np.nan_to_num(X, nan=0.0, posinf=1.0, neginf=-1.0)

    # Scale features
    if fit_scaler:
        scaler = StandardScaler()
        n, t, f = X.shape
        X_2d = X.reshape(-1, f)
        X_2d = scaler.fit_transform(X_2d)
        X    = X_2d.reshape(n, t, f)
    elif scaler is not None:
        n, t, f = X.shape
        X_2d = X.reshape(-1, f)
        X_2d = scaler.transform(X_2d)
        X    = X_2d.reshape(n, t, f)

    log("SEQ", f"Total sequences : {len(X)}")
    log("SEQ", f"X shape         : {X.shape}")
    log("SEQ", f"y distribution  : UP={int(y.sum())}  DOWN={int((1-y).sum())}")

    return X, y, scaler


# ─── Attention layer ──────────────────────────────────────────

def attention_layer(inputs):
    """
    Bahdanau-style attention over LSTM sequence.
    Learns WHICH of the 60 past days matter most.
    """
    score    = Dense(1, activation="tanh")(inputs)
    weights  = Softmax(axis=1)(score)
    context  = Multiply()([inputs, weights])
    context  = GlobalAveragePooling1D()(context)
    return context, weights


# ─── Model builder ────────────────────────────────────────────

def build_model(seq_len=SEQUENCE_LEN, n_features=N_FEATURES):
    """
    BiLSTM + Attention architecture.

    Input  → BiLSTM(64) → Dropout → BiLSTM(32) → Attention
           → Dense(32) → Dropout → Dense(1, sigmoid)
    """
    inp = Input(shape=(seq_len, n_features), name="input")

    # BiLSTM layer 1
    x = Bidirectional(
        LSTM(64, return_sequences=True, dropout=0.1,
             recurrent_dropout=0.1),
        name="bilstm_1"
    )(inp)
    x = Dropout(DROPOUT_RATE, name="drop_1")(x)

    # BiLSTM layer 2
    x = Bidirectional(
        LSTM(32, return_sequences=True, dropout=0.1,
             recurrent_dropout=0.1),
        name="bilstm_2"
    )(x)
    x = Dropout(DROPOUT_RATE, name="drop_2")(x)

    # Attention
    context, _ = attention_layer(x)

    # Dense head
    x = Dense(32, activation="relu", name="dense_1")(context)
    x = Dropout(0.2, name="drop_3")(x)
    out = Dense(1, activation="sigmoid", name="output")(x)

    model = Model(inputs=inp, outputs=out, name="BiLSTM_Attention")
    model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE),
    loss="binary_crossentropy",
    metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
    )
    return model


# ─── Platt scaling calibrator ─────────────────────────────────

def calibrate_probs(raw_probs, y_val):
    """
    Fit a Logistic Regression on raw model probabilities
    to produce calibrated (realistic) probability outputs.
    """
    lr = LogisticRegression(C=1.0)
    lr.fit(raw_probs.reshape(-1, 1), y_val)
    return lr


# ─── Training pipeline ────────────────────────────────────────

def train(symbols=None, save=True):
    """
    Full training pipeline:
    1. Fetch 2 years of NSE data
    2. Build sequences
    3. Train BiLSTM + Attention
    4. Calibrate probabilities
    5. Save model + scaler + calibrator
    """
    if symbols is None:
        symbols = NIFTY200[:30]   # start with top 30 for speed

    header("LSTM TRAINING PIPELINE")
    log("INFO", f"Symbols      : {len(symbols)}")
    log("INFO", f"Sequence len : {SEQUENCE_LEN} days")
    log("INFO", f"Features     : {N_FEATURES}")
    log("INFO", f"Epochs max   : {MAX_EPOCHS} (early stopping active)")
    log("INFO", f"Batch size   : {BATCH_SIZE}")

    # ── Step 1: Fetch data ────────────────────────────────────
    data = fetch_training_data(symbols, years=TRAIN_YEARS)

    if len(data) == 0:
        log("ERROR", "No data fetched — check internet connection")
        return None

    # ── Step 2: Build sequences ───────────────────────────────
    X, y, scaler = build_sequences(data, fit_scaler=True)

    if len(X) < 500:
        log("ERROR", f"Only {len(X)} samples — need at least 500")
        return None

    # ── Step 3: Train/val split ───────────────────────────────
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, shuffle=False   # no shuffle — time series
    )

    log("SPLIT", f"Train : {len(X_tr)} samples")
    log("SPLIT", f"Val   : {len(X_val)} samples")
    divider()

    # ── Step 4: Build model ───────────────────────────────────
    model = build_model(SEQUENCE_LEN, X.shape[2])
    model.summary(print_fn=lambda x: print(f"  {x}"))
    divider()

    # ── Step 5: Callbacks ─────────────────────────────────────
    callbacks = [
        EarlyStopping(
            monitor="val_accuracy", patience=10,
            restore_best_weights=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=5, min_lr=1e-5, verbose=1
        ),
        ModelCheckpoint(
            LSTM_MODEL_PATH, monitor="val_accuracy",
            save_best_only=True, verbose=0
        ),
    ]

    # ── Step 6: Train ─────────────────────────────────────────
    header("TRAINING")
    history = model.fit(
        X_tr, y_tr,
        validation_data=(X_val, y_val),
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        class_weight={0: 1.0, 1: 1.40},
        verbose=1
    )

    # ── Step 7: Evaluate ──────────────────────────────────────
    header("EVALUATION")
    y_pred_raw = model.predict(X_val, verbose=0).flatten()
    y_pred_bin = (y_pred_raw >= 0.5).astype(int)

    acc = accuracy_score(y_val, y_pred_bin)
    log("EVAL", f"Validation accuracy : {acc:.1%}")
    log("EVAL", f"Baseline (always UP): {y_val.mean():.1%}")
    log("EVAL", f"Model edge          : {acc - y_val.mean():+.1%}")
    print(f"\n{classification_report(y_val, y_pred_bin, target_names=['DOWN','UP'])}")

    # ── Step 8: Calibrate ─────────────────────────────────────
    header("PROBABILITY CALIBRATION (Platt Scaling)")
    calibrator = calibrate_probs(y_pred_raw, y_val)
    cal_probs  = calibrator.predict_proba(
        y_pred_raw.reshape(-1,1)
    )[:, 1]

    log("CAL", f"Raw prob range      : {y_pred_raw.min():.2f} – {y_pred_raw.max():.2f}")
    log("CAL", f"Calibrated range    : {cal_probs.min():.2f} – {cal_probs.max():.2f}")
    log("CAL", "Calibration done ✅  Model confidence now = real probability")

    # ── Step 9: Save ──────────────────────────────────────────
    if save:
        header("SAVING")
        os.makedirs(MODEL_DIR, exist_ok=True)

        # LSTM weights
        model.save(LSTM_MODEL_PATH)
        log("SAVE", f"LSTM model → {LSTM_MODEL_PATH}")

        # Scaler
        scaler_path = os.path.join(MODEL_DIR, "lstm_scaler.pkl")
        with open(scaler_path, "wb") as f:
            pickle.dump(scaler, f)
        log("SAVE", f"Scaler    → {scaler_path}")

        # Calibrator
        cal_path = os.path.join(MODEL_DIR, "lstm_calibrator.pkl")
        with open(cal_path, "wb") as f:
            pickle.dump(calibrator, f)
        log("SAVE", f"Calibrator→ {cal_path}")

        log("SAVE", "All files saved ✅")

    divider()
    return {
        "model":      model,
        "scaler":     scaler,
        "calibrator": calibrator,
        "accuracy":   acc,
        "history":    history.history,
    }


# ─── Prediction (inference) ───────────────────────────────────

def predict(symbol, df, model=None, scaler=None, calibrator=None):
    """
    Predict next-day direction for a single stock.

    Parameters
    ----------
    symbol     : str
    df         : DataFrame — 60-day OHLCV from scanner
    model      : loaded Keras model (or loads from disk)
    scaler     : fitted StandardScaler
    calibrator : fitted LogisticRegression calibrator

    Returns
    -------
    dict:
        symbol, raw_prob, calibrated_prob, direction, confidence
    """
    header(f"LSTM PREDICTION  —  {symbol}")

    # ── Load from disk if not passed ──────────────────────────
    if model is None:
        if not os.path.exists(LSTM_MODEL_PATH):
            log("PREDICT", "No trained model found — run train() first")
            return None
        log("PREDICT", f"Loading model from {LSTM_MODEL_PATH}...")
        model = load_model(LSTM_MODEL_PATH)

    scaler_path = os.path.join(MODEL_DIR, "lstm_scaler.pkl")
    cal_path    = os.path.join(MODEL_DIR, "lstm_calibrator.pkl")

    if scaler is None and os.path.exists(scaler_path):
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)

    if calibrator is None and os.path.exists(cal_path):
        with open(cal_path, "rb") as f:
            calibrator = pickle.load(f)

    # ── Build feature sequence ────────────────────────────────
    feats = build_features(df).dropna()

    if len(feats) < SEQUENCE_LEN:
        log("PREDICT", f"Only {len(feats)} rows — need {SEQUENCE_LEN}")
        return None

    # Take last SEQUENCE_LEN rows
    X = feats.tail(SEQUENCE_LEN).values.astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=1.0, neginf=-1.0)

    # Scale
    if scaler is not None:
        X = scaler.transform(X)

    X = X.reshape(1, SEQUENCE_LEN, -1)   # (1, 60, features)

    # ── Inference ─────────────────────────────────────────────
    raw_prob = float(model.predict(X, verbose=0).flatten()[0])

    # ── Calibrate ─────────────────────────────────────────────
    if calibrator is not None:
        cal_prob = float(
            calibrator.predict_proba([[raw_prob]])[0][1]
        )
    else:
        cal_prob = raw_prob

    direction = "UP 📈" if cal_prob >= 0.5 else "DOWN 📉"

    log("LSTM", f"Raw probability       : {raw_prob:.4f} ({raw_prob:.1%})")
    log("LSTM", f"Calibrated probability: {cal_prob:.4f} ({cal_prob:.1%})")
    log("LSTM", f"Direction             : {direction}")
    divider()

    return {
        "symbol":          symbol,
        "raw_prob":        raw_prob,
        "calibrated_prob": cal_prob,
        "direction":       direction,
        "confidence":      cal_prob if cal_prob >= 0.5 else 1 - cal_prob,
    }


# ─── Standalone — train or predict ───────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="train",
                        choices=["train", "predict"],
                        help="train or predict")
    parser.add_argument("--symbol", default="TATAMOTORS",
                        help="Symbol for prediction mode")
    args = parser.parse_args()

    if args.mode == "train":
        # Train on top 100 stocks (fast demo — use all NIFTY200 for production)
        result = train(symbols=NIFTY200[:100], save=True)
        if result:
            print(f"\n  Final accuracy : {result['accuracy']:.1%}")
            print(f"  Model saved    : {LSTM_MODEL_PATH}")

    elif args.mode == "predict":
        # Quick prediction test
        end   = datetime.now()
        start = end - timedelta(days=95)
        df = yf.download(
            f"{args.symbol}.NS",
            start=start.strftime("%Y-%m-%d"),
            end=end.strftime("%Y-%m-%d"),
            auto_adjust=True, progress=False
        )
        if len(df) >= SEQUENCE_LEN:
            result = predict(args.symbol, df.tail(SEQUENCE_LEN))
            if result:
                print(f"\n  {args.symbol} → {result['direction']}")
                print(f"  Confidence : {result['confidence']:.1%}")
        else:
            print(f"  Not enough data for {args.symbol}")