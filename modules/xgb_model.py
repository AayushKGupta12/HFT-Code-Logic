# =============================================================
#  xgb_model.py  —  XGBOOST CLASSIFIER + CALIBRATION
#  📁 Place in: stock_predictor/modules/xgb_model.py
#
#  Trains XGBoost on indicator snapshots (single row per day).
#  Calibrates with CalibratedClassifierCV (isotonic regression).
#  Prints feature importance after training.
#  Saves model + calibrator to models/
# =============================================================

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import yfinance as yf
import pickle
import warnings
warnings.filterwarnings("ignore")

from datetime import datetime, timedelta
from xgboost import XGBClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler

from config import (
    NIFTY200, LOOKBACK_DAYS,
    MODEL_DIR, XGB_MODEL_PATH, CALIBRATOR_PATH,
    RSI_PERIOD, MACD_FAST, MACD_SLOW, MACD_SIGNAL,
    BB_PERIOD, BB_STD, EMA_SHORT, EMA_MID, EMA_LONG,
    ATR_PERIOD, ADX_PERIOD, VERBOSE
)

TRAIN_YEARS = 2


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


# ─── Indicator calculations (self-contained) ──────────────────

def _rsi(c, p=RSI_PERIOD):
    d = c.diff()
    g = d.clip(lower=0).ewm(com=p-1, min_periods=p).mean()
    l = (-d).clip(lower=0).ewm(com=p-1, min_periods=p).mean()
    return 100 - 100 / (1 + g / (l + 1e-9))

def _macd_hist(c):
    e1  = c.ewm(span=MACD_FAST,   adjust=False).mean()
    e2  = c.ewm(span=MACD_SLOW,   adjust=False).mean()
    sig = (e1-e2).ewm(span=MACD_SIGNAL, adjust=False).mean()
    return (e1 - e2) - sig

def _bb(c, p=BB_PERIOD, s=BB_STD):
    mid   = c.rolling(p).mean()
    sigma = c.rolling(p).std()
    upper = mid + s * sigma
    lower = mid - s * sigma
    pct_b = (c - lower) / (upper - lower + 1e-9)
    bw    = (upper - lower) / (mid + 1e-9) * 100
    return pct_b, bw

def _ema(c, span):
    return c.ewm(span=span, adjust=False).mean()

def _atr(h, l, c, p=ATR_PERIOD):
    tr = pd.concat([
        h - l,
        (h - c.shift()).abs(),
        (l - c.shift()).abs()
    ], axis=1).max(axis=1)
    return tr.ewm(com=p-1, min_periods=p).mean()

def _adx(h, l, c, p=ADX_PERIOD):
    atr = _atr(h, l, c, p)
    up, dn = h.diff(), -l.diff()
    pdm = up.where((up > dn) & (up > 0), 0.0)
    ndm = dn.where((dn > up) & (dn > 0), 0.0)
    pdi = 100 * pdm.ewm(com=p-1, min_periods=p).mean() / (atr + 1e-9)
    ndi = 100 * ndm.ewm(com=p-1, min_periods=p).mean() / (atr + 1e-9)
    dx  = 100 * (pdi - ndi).abs() / (pdi + ndi + 1e-9)
    return dx.ewm(com=p-1, min_periods=p).mean(), pdi, ndi

def _stoch_k(c, p=14):
    return (c - c.rolling(p).min()) / (c.rolling(p).max() - c.rolling(p).min() + 1e-9) * 100

def _obv(c, v):
    return (v * np.sign(c.diff().fillna(0))).cumsum()

def _vwap(h, l, c, v):
    tp = (h + l + c) / 3
    return (tp * v).cumsum() / (v.cumsum() + 1e-9)


# ─── Feature builder (snapshot — single row per day) ─────────

def build_snapshot_features(df):
    """
    Build one feature row per day from OHLCV.
    XGBoost sees today's indicator snapshot → predicts tomorrow.
    Returns DataFrame — one row per trading day.
    """
    o = df["Open"].squeeze()
    h = df["High"].squeeze()
    l = df["Low"].squeeze()
    c = df["Close"].squeeze()
    v = df["Volume"].squeeze()

    adx_s, pdi, ndi = _adx(h, l, c)
    e9    = _ema(c, EMA_SHORT)
    e21   = _ema(c, EMA_MID)
    e50   = _ema(c, EMA_LONG)
    rsi_s = _rsi(c)
    mh    = _macd_hist(c)
    pct_b, bw = _bb(c)
    sk    = _stoch_k(c)
    obv_s = _obv(c, v)
    vwap_s= _vwap(h, l, c, v)
    atr_s = _atr(h, l, c)
    vol_r = v / (v.rolling(20).mean() + 1e-9)

    feat = pd.DataFrame(index=df.index)

    # ── Momentum ──────────────────────────────────────────────
    feat["rsi"]              = rsi_s
    feat["rsi_slope"]        = rsi_s.diff(3)
    feat["macd_hist"]        = mh
    feat["macd_slope"]       = mh.diff(2)
    feat["stoch_k"]          = sk
    feat["stoch_kd_diff"]    = sk - sk.rolling(3).mean()

    # ── Trend ─────────────────────────────────────────────────
    feat["ema9_dist"]        = (c - e9)  / (e9  + 1e-9) * 100
    feat["ema21_dist"]       = (c - e21) / (e21 + 1e-9) * 100
    feat["ema50_dist"]       = (c - e50) / (e50 + 1e-9) * 100
    feat["ema_alignment"]    = (
        ((e9 > e21) & (e21 > e50)).astype(int) -
        ((e9 < e21) & (e21 < e50)).astype(int)
    )
    feat["price_vs_ema9"]    = (c > e9).astype(int)

    # ── Volatility ────────────────────────────────────────────
    feat["bb_pct"]           = pct_b.clip(0, 1)
    feat["bb_width"]         = bw
    feat["bb_squeeze"]       = (bw < 3.0).astype(int)
    feat["atr_pct"]          = atr_s / (c + 1e-9) * 100

    # ── Trend strength ────────────────────────────────────────
    feat["adx"]              = adx_s
    feat["pdi_ndi_diff"]     = pdi - ndi
    feat["adx_trending"]     = (adx_s > 25).astype(int)

    # ── Volume ────────────────────────────────────────────────
    feat["vol_ratio"]        = vol_r
    feat["vol_spike"]        = (vol_r > 2.0).astype(int)
    feat["obv_slope_5d"]     = obv_s.diff(5) / (v.mean() + 1e-9)

    # ── Price action ──────────────────────────────────────────
    feat["vwap_dev"]         = (c - vwap_s) / (vwap_s + 1e-9) * 100
    feat["day_return"]       = c.pct_change() * 100
    feat["return_5d"]        = c.pct_change(5) * 100
    feat["high_low_range"]   = (h - l) / (c + 1e-9) * 100

    # ── Support / Resistance ──────────────────────────────────
    feat["dist_support_20d"] = (c - c.rolling(20).min()) / (c + 1e-9) * 100
    feat["dist_resist_20d"]  = (c.rolling(20).max() - c) / (c + 1e-9) * 100
    feat["near_support"]     = (feat["dist_support_20d"] < 1.0).astype(int)
    feat["near_resist"]      = (feat["dist_resist_20d"]  < 1.0).astype(int)

    # ── Candlestick ───────────────────────────────────────────
    body  = (c - o).abs()
    rng   = (h - l).clip(lower=1e-9)
    feat["body_ratio"]       = (body / rng).clip(0, 1)
    feat["upper_wick_ratio"] = (h - pd.concat([c,o],axis=1).max(axis=1)) / rng
    feat["lower_wick_ratio"] = (pd.concat([c,o],axis=1).min(axis=1) - l) / rng
    feat["green_candle"]     = (c > o).astype(int)

    return feat.astype(float)


def build_labels(df):
    """Label = 1 if next day Close > Open (UP day)."""
    next_open  = df["Open"].squeeze().shift(-1)
    next_close = df["Close"].squeeze().shift(-1)
    return (next_close > next_open).astype(int)


# ─── Data fetcher ─────────────────────────────────────────────

def fetch_training_data(symbols, years=TRAIN_YEARS):
    header(f"DATA FETCH — {years} years")
    end   = datetime.now()
    start = end - timedelta(days=years * 365 + 30)
    log("FETCH", f"Period  : {start.strftime('%d %b %Y')} → {end.strftime('%d %b %Y')}")
    log("FETCH", f"Symbols : {len(symbols)}")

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
            if len(df) >= 80:
                data[sym] = df
        except Exception:
            pass

    log("FETCH", f"Loaded {len(data)} stocks ✅")
    return data


# ─── Dataset builder ──────────────────────────────────────────

def build_dataset(data_dict):
    """
    Build flat (X, y) dataset for XGBoost.
    X shape: (samples, n_features)  — one row per day
    y shape: (samples,)
    """
    header("BUILDING DATASET")
    all_X, all_y = [], []

    for sym, df in data_dict.items():
        try:
            feats  = build_snapshot_features(df)
            labels = build_labels(df)

            combined = pd.concat(
                [feats, labels.rename("label")], axis=1
            ).dropna()

            X = combined.drop("label", axis=1).values
            y = combined["label"].values

            all_X.append(X)
            all_y.append(y)
            log("DATA", f"{sym:<14}: {len(X)} rows")

        except Exception as e:
            log("DATA", f"{sym}: skipped — {e}")

    X = np.vstack(all_X).astype(np.float32)
    y = np.concatenate(all_y).astype(int)

    X = np.nan_to_num(X, nan=0.0, posinf=3.0, neginf=-3.0)

    log("DATA", f"Total rows      : {len(X)}")
    log("DATA", f"Features        : {X.shape[1]}")
    log("DATA", f"UP  labels      : {int(y.sum())}  ({y.mean():.1%})")
    log("DATA", f"DOWN labels     : {int((1-y).sum())}  ({1-y.mean():.1%})")

    return X, y, combined.drop("label", axis=1).columns.tolist()


# ─── Training pipeline ────────────────────────────────────────

def train(symbols=None, save=True):
    """
    Full XGBoost training pipeline.
    1. Fetch data → build dataset → train → calibrate → save
    """
    if symbols is None:
        symbols = NIFTY200

    header("XGBOOST TRAINING PIPELINE")
    log("INFO", f"Symbols  : {len(symbols)}")
    log("INFO", f"Years    : {TRAIN_YEARS}")

    # ── Fetch + build ─────────────────────────────────────────
    data     = fetch_training_data(symbols, TRAIN_YEARS)
    X, y, feat_names = build_dataset(data)

    # ── Split (no shuffle — time series) ──────────────────────
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    log("SPLIT", f"Train : {len(X_tr)}  |  Val : {len(X_val)}")
    divider()

    # ── Scale ─────────────────────────────────────────────────
    scaler = StandardScaler()
    X_tr  = scaler.fit_transform(X_tr)
    X_val = scaler.transform(X_val)

    # ── XGBoost model ─────────────────────────────────────────
    # scale_pos_weight balances UP/DOWN class imbalance
    neg  = int((1 - y_tr.mean()) * len(y_tr))
    pos  = int(y_tr.mean() * len(y_tr))
    spw  = round(neg / (pos + 1e-9), 2)

    xgb = XGBClassifier(
        n_estimators      = 500,
        max_depth         = 5,
        learning_rate     = 0.05,
        subsample         = 0.8,
        colsample_bytree  = 0.8,
        min_child_weight  = 3,
        gamma             = 0.1,
        reg_alpha         = 0.1,
        reg_lambda        = 1.0,
        scale_pos_weight  = spw,       # handles class imbalance
        use_label_encoder = False,
        eval_metric       = "logloss",
        random_state      = 42,
        n_jobs            = -1,
        verbosity         = 0,
    )

    header("TRAINING XGBoost")
    log("XGB", f"n_estimators     : 500 (early stop at 30)")
    log("XGB", f"scale_pos_weight : {spw}  (class balance fix)")
    log("XGB", f"Features         : {len(feat_names)}")

    xgb.fit(
        X_tr, y_tr,
        verbose=False
    )

    log("XGB", f"Trees built      : {xgb.n_estimators}")

    # ── Calibration (isotonic — better than Platt for XGB) ────
    header("CALIBRATING (Isotonic Regression)")
    cv = StratifiedKFold(n_splits=5, shuffle=False)
    calibrated = CalibratedClassifierCV(
        xgb, method="isotonic", cv=cv
    )
    calibrated.fit(X_tr, y_tr)
    log("CAL", "CalibratedClassifierCV (isotonic) fitted ✅")

    # ── Evaluate ──────────────────────────────────────────────
    header("EVALUATION")
    y_pred     = calibrated.predict(X_val)
    y_prob     = calibrated.predict_proba(X_val)[:, 1]
    acc        = accuracy_score(y_val, y_pred)

    log("EVAL", f"Validation accuracy : {acc:.1%}")
    log("EVAL", f"Baseline (all UP)   : {y_val.mean():.1%}")
    log("EVAL", f"Model edge          : {acc - y_val.mean():+.1%}")
    log("EVAL", f"Prob range          : {y_prob.min():.2f} – {y_prob.max():.2f}")
    print(f"\n{classification_report(y_val, y_pred, target_names=['DOWN','UP'])}")

    # ── Feature importance ────────────────────────────────────
    header("FEATURE IMPORTANCE (Top 15)")
    importances = xgb.feature_importances_
    fi = sorted(
        zip(feat_names, importances),
        key=lambda x: x[1], reverse=True
    )
    for rank, (name, imp) in enumerate(fi[:15], 1):
        bar = "█" * int(imp * 200)
        print(f"  #{rank:>2}  {name:<22}  {imp:.4f}  {bar}")

    divider()

    # ── Save ──────────────────────────────────────────────────
    if save:
        header("SAVING")
        os.makedirs(MODEL_DIR, exist_ok=True)

        # Save calibrated model
        with open(CALIBRATOR_PATH, "wb") as f:
            pickle.dump(calibrated, f)
        log("SAVE", f"Calibrated model → {CALIBRATOR_PATH}")

        # Save raw XGB for feature importance later
        with open(XGB_MODEL_PATH, "wb") as f:
            pickle.dump(xgb, f)
        log("SAVE", f"Raw XGB model    → {XGB_MODEL_PATH}")

        # Save scaler
        scaler_path = os.path.join(MODEL_DIR, "xgb_scaler.pkl")
        with open(scaler_path, "wb") as f:
            pickle.dump(scaler, f)
        log("SAVE", f"Scaler           → {scaler_path}")

        # Save feature names (needed at inference time)
        fn_path = os.path.join(MODEL_DIR, "xgb_feature_names.pkl")
        with open(fn_path, "wb") as f:
            pickle.dump(feat_names, f)
        log("SAVE", f"Feature names    → {fn_path}")

        log("SAVE", "All files saved ✅")

    divider()
    return {
        "model":      calibrated,
        "xgb_raw":    xgb,
        "scaler":     scaler,
        "accuracy":   acc,
        "feat_names": feat_names,
    }


# ─── Prediction (inference) ───────────────────────────────────

def predict(symbol, df,
            model=None, scaler=None, feat_names=None):
    """
    Predict next-day direction for one stock.

    Parameters
    ----------
    symbol     : str
    df         : 60-day OHLCV DataFrame from scanner
    model      : calibrated XGB (loads from disk if None)
    scaler     : fitted StandardScaler
    feat_names : list of feature column names

    Returns
    -------
    dict: symbol, prob, direction, confidence
    """
    header(f"XGBoost PREDICTION  —  {symbol}")

    # ── Load from disk if needed ──────────────────────────────
    if model is None:
        if not os.path.exists(CALIBRATOR_PATH):
            log("PREDICT", "No model found — run train() first")
            return None
        with open(CALIBRATOR_PATH, "rb") as f:
            model = pickle.load(f)
        log("PREDICT", "Calibrated model loaded ✅")

    scaler_path = os.path.join(MODEL_DIR, "xgb_scaler.pkl")
    fn_path     = os.path.join(MODEL_DIR, "xgb_feature_names.pkl")

    if scaler is None and os.path.exists(scaler_path):
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)

    if feat_names is None and os.path.exists(fn_path):
        with open(fn_path, "rb") as f:
            feat_names = pickle.load(f)

    # ── Build features ────────────────────────────────────────
    feats = build_snapshot_features(df).dropna()

    if len(feats) == 0:
        log("PREDICT", "No features built — insufficient data")
        return None

    # Take latest row (today's snapshot)
    row = feats.tail(1)

    # Align columns to training feature names
    if feat_names is not None:
        for col in feat_names:
            if col not in row.columns:
                row[col] = 0.0
        row = row[feat_names]

    X = row.values.astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=3.0, neginf=-3.0)

    if scaler is not None:
        X = scaler.transform(X)

    # ── Inference ─────────────────────────────────────────────
    prob      = float(model.predict_proba(X)[0][1])
    direction = "UP 📈" if prob >= 0.5 else "DOWN 📉"
    confidence = prob if prob >= 0.5 else 1 - prob

    log("XGB", f"Calibrated prob : {prob:.4f} ({prob:.1%})")
    log("XGB", f"Direction       : {direction}")
    log("XGB", f"Confidence      : {confidence:.1%}")
    divider()

    return {
        "symbol":     symbol,
        "prob":       prob,
        "direction":  direction,
        "confidence": confidence,
    }


# ─── Standalone ───────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",   default="train",
                        choices=["train", "predict"])
    parser.add_argument("--symbol", default="HDFCBANK")
    args = parser.parse_args()

    if args.mode == "train":
        result = train(symbols=NIFTY200, save=True)
        if result:
            print(f"\n  Accuracy     : {result['accuracy']:.1%}")
            print(f"  Model saved  : {CALIBRATOR_PATH}")

    elif args.mode == "predict":
        end   = datetime.now()
        start = end - timedelta(days=95)
        df = yf.download(
            f"{args.symbol}.NS",
            start=start.strftime("%Y-%m-%d"),
            end=end.strftime("%Y-%m-%d"),
            auto_adjust=True, progress=False
        )
        if len(df) >= 60:
            r = predict(args.symbol, df)
            if r:
                print(f"\n  {r['symbol']} → {r['direction']}")
                print(f"  Confidence   : {r['confidence']:.1%}")
        else:
            print(f"  Not enough data for {args.symbol}")