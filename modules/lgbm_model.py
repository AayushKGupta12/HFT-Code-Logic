# =============================================================
#  lgbm_model.py  —  LIGHTGBM 5-DAY WINDOW CLASSIFIER
#  📁 Place in: stock_predictor/modules/lgbm_model.py
#
#  Replaces LSTM in the ensemble.
#  Input  : last 5 days × 36 indicators = 180 features
#  Output : calibrated UP/DOWN probability + best threshold
#  Weight : 25% in ensemble
#
#  Install: pip install lightgbm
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
from lightgbm import LGBMClassifier
import lightgbm as lgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, classification_report,
    roc_auc_score, f1_score
)
from sklearn.utils.class_weight import compute_class_weight

from config import (
    NIFTY200, MODEL_DIR,
    RSI_PERIOD, MACD_FAST, MACD_SLOW, MACD_SIGNAL,
    BB_PERIOD, BB_STD, EMA_SHORT, EMA_MID, EMA_LONG,
    ATR_PERIOD, ADX_PERIOD, VERBOSE
)

# ─── Paths ───────────────────────────────────────────────────
WINDOW_DAYS          = 5
TRAIN_YEARS          = 2
LGBM_MODEL_PATH      = os.path.join(MODEL_DIR, "lgbm_model.pkl")
LGBM_CALIBRATOR_PATH = os.path.join(MODEL_DIR, "lgbm_calibrated.pkl")
LGBM_FEATURES_PATH   = os.path.join(MODEL_DIR, "lgbm_feature_names.pkl")
LGBM_THRESHOLD_PATH  = os.path.join(MODEL_DIR, "lgbm_threshold.pkl")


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


# ─── Indicator calculations ───────────────────────────────────

def _rsi(c, p=RSI_PERIOD):
    d = c.diff()
    g = d.clip(lower=0).ewm(com=p - 1, min_periods=p).mean()
    l = (-d).clip(lower=0).ewm(com=p - 1, min_periods=p).mean()
    return 100 - 100 / (1 + g / (l + 1e-9))

def _macd_hist(c):
    e1  = c.ewm(span=MACD_FAST,   adjust=False).mean()
    e2  = c.ewm(span=MACD_SLOW,   adjust=False).mean()
    sig = (e1 - e2).ewm(span=MACD_SIGNAL, adjust=False).mean()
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
    return tr.ewm(com=p - 1, min_periods=p).mean()

def _adx(h, l, c, p=ADX_PERIOD):
    atr = _atr(h, l, c, p)
    up, dn = h.diff(), -l.diff()
    pdm = up.where((up > dn) & (up > 0), 0.0)
    ndm = dn.where((dn > up) & (dn > 0), 0.0)
    pdi = 100 * pdm.ewm(com=p - 1, min_periods=p).mean() / (atr + 1e-9)
    ndi = 100 * ndm.ewm(com=p - 1, min_periods=p).mean() / (atr + 1e-9)
    dx  = 100 * (pdi - ndi).abs() / (pdi + ndi + 1e-9)
    return dx.ewm(com=p - 1, min_periods=p).mean(), pdi, ndi

def _stoch_k(c, p=14):
    mn = c.rolling(p).min()
    mx = c.rolling(p).max()
    return (c - mn) / (mx - mn + 1e-9) * 100

def _obv(c, v):
    return (v * np.sign(c.diff().fillna(0))).cumsum()

def _vwap(h, l, c, v):
    tp = (h + l + c) / 3
    return (tp * v).cumsum() / (v.cumsum() + 1e-9)


# ─── Fetch Nifty once (used during training) ─────────────────

_nifty_cache = {}

def _get_nifty(index, years=3):
    """
    Fetch Nifty50 ONCE and cache.
    Aligns to given index using ffill.
    Returns Series aligned to index, or None on failure.
    """
    global _nifty_cache
    cache_key = str(index[0])[:10]
    if cache_key in _nifty_cache:
        return _nifty_cache[cache_key].reindex(index, method="ffill")
    try:
        end   = datetime.now()
        start = end - timedelta(days=years * 365 + 30)
        raw = yf.download(
            "^NSEI",
            start=start.strftime("%Y-%m-%d"),
            end=end.strftime("%Y-%m-%d"),
            auto_adjust=True, progress=False
        )["Close"].squeeze().dropna()
        _nifty_cache[cache_key] = raw
        return raw.reindex(index, method="ffill")
    except Exception:
        return None


# ─── Daily snapshot features ─────────────────────────────────

def build_daily_features(df, nifty_series=None):
    """
    Build 36 features per day from OHLCV + Nifty relative.
    nifty_series: pre-fetched Nifty aligned to df.index (optional).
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
    pct_b, bw = _bb(c)
    vol_r = v / (v.rolling(20).mean() + 1e-9)

    feat = pd.DataFrame(index=df.index)

    # ── Momentum ──────────────────────────────────────────────
    feat["rsi"]              = _rsi(c)
    feat["rsi_slope"]        = feat["rsi"].diff(3)
    feat["macd_hist"]        = _macd_hist(c)
    feat["macd_slope"]       = feat["macd_hist"].diff(2)
    feat["stoch_k"]          = _stoch_k(c)
    feat["stoch_kd_diff"]    = feat["stoch_k"] - feat["stoch_k"].rolling(3).mean()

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
    feat["atr_pct"]          = _atr(h, l, c) / (c + 1e-9) * 100

    # ── Trend strength ────────────────────────────────────────
    feat["adx"]              = adx_s
    feat["pdi_ndi_diff"]     = pdi - ndi
    feat["adx_trending"]     = (adx_s > 25).astype(int)

    # ── Volume ────────────────────────────────────────────────
    feat["vol_ratio"]        = vol_r
    feat["vol_spike"]        = (vol_r > 2.0).astype(int)
    feat["obv_slope_5d"]     = _obv(c, v).diff(5) / (v.mean() + 1e-9)

    # ── Price action ──────────────────────────────────────────
    feat["vwap_dev"]         = (c - _vwap(h, l, c, v)) / (_vwap(h, l, c, v) + 1e-9) * 100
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
    feat["upper_wick_ratio"] = (h - pd.concat([c, o], axis=1).max(axis=1)) / rng
    feat["lower_wick_ratio"] = (pd.concat([c, o], axis=1).min(axis=1) - l) / rng
    feat["green_candle"]     = (c > o).astype(int)

    # ── Nifty relative — uses pre-fetched series ──────────────
    if nifty_series is not None:
        nifty = nifty_series.reindex(c.index, method="ffill")
        feat["rs_vs_nifty_5d"]  = (c.pct_change(5) - nifty.pct_change(5)) * 100
        feat["nifty_return_1d"] = nifty.pct_change() * 100
        feat["nifty_return_5d"] = nifty.pct_change(5) * 100
    else:
        feat["rs_vs_nifty_5d"]  = 0.0
        feat["nifty_return_1d"] = 0.0
        feat["nifty_return_5d"] = 0.0

    return feat.astype(float)


# ─── 5-day rolling window ─────────────────────────────────────

def build_rolling_features(df, nifty_series=None):
    """
    Concatenate last WINDOW_DAYS of daily features into one row.
    Output shape: (n_rows, WINDOW_DAYS × n_daily_features)
    """
    daily      = build_daily_features(df, nifty_series=nifty_series)
    daily_cols = daily.columns.tolist()
    vals       = daily.values
    idx        = daily.index

    rows, row_idx = [], []
    for i in range(WINDOW_DAYS - 1, len(daily)):
        window = vals[i - WINDOW_DAYS + 1 : i + 1].copy()
        window = np.nan_to_num(window, nan=0.0, posinf=3.0, neginf=-3.0)
        rows.append(window.flatten())
        row_idx.append(idx[i])

    col_names = [
        f"d{d}_{f}"
        for d in range(WINDOW_DAYS)
        for f in daily_cols
    ]
    return pd.DataFrame(rows, index=row_idx, columns=col_names).astype(float)


def build_labels(df):
    """Label = 1 if next-day forward return > +0.5% (meaningful up move)."""
    c          = df["Close"].squeeze()
    fwd_return = c.shift(-1).sub(c).div(c + 1e-9).mul(100)
    return (fwd_return > 0.5).astype(int)


# ─── Data fetcher ─────────────────────────────────────────────

def fetch_training_data(symbols, years=TRAIN_YEARS):
    header(f"DATA FETCH — {years} years")
    end   = datetime.now()
    start = end - timedelta(days=years * 365 + 30)
    log("FETCH", f"Period  : {start.strftime('%d %b %Y')} → {end.strftime('%d %b %Y')}")
    log("FETCH", f"Symbols : {len(symbols)}")

    tickers = [f"{s}.NS" for s in symbols]
    raw = yf.download(
        tickers,
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        group_by="ticker",
        auto_adjust=True,
        progress=False,
        threads=True
    )

    data = {}
    for sym in symbols:
        try:
            tk = f"{sym}.NS"
            df = raw[tk].copy() if isinstance(raw.columns, pd.MultiIndex) else raw.copy()
            df.dropna(inplace=True)
            if len(df) >= 100:
                data[sym] = df
        except Exception:
            pass

    log("FETCH", f"Loaded {len(data)} stocks ✅")
    return data


# ─── Dataset builder ──────────────────────────────────────────

def build_dataset(data_dict):
    """
    Build flat (X, y) for LightGBM.
    Fetches Nifty ONCE and passes to every stock's feature builder.
    """
    header("BUILDING 5-DAY WINDOW DATASET")

    # Fetch Nifty once for all stocks
    sample_df    = list(data_dict.values())[0]
    nifty_series = _get_nifty(sample_df.index, years=TRAIN_YEARS + 1)
    if nifty_series is not None:
        log("NIFTY", "Nifty50 fetched once ✅ — used for RS features")
    else:
        log("NIFTY", "⚠  Nifty unavailable — RS features set to 0")

    all_X, all_y = [], []

    for sym, df in data_dict.items():
        try:
            feats  = build_rolling_features(df, nifty_series=nifty_series)
            labels = build_labels(df)

            common = feats.index.intersection(labels.index)
            X = feats.loc[common].values
            y = labels.loc[common].values.astype(int)

            # Clean
            mask = ~(np.isnan(X).any(axis=1) | np.isinf(X).any(axis=1))
            X, y = X[mask], y[mask]

            if len(X) < 50:
                log("DATA", f"{sym:<14}: skipped (only {len(X)} rows)")
                continue

            all_X.append(X)
            all_y.append(y)
            log("DATA", f"{sym:<14}: {len(X)} rows")

        except Exception as e:
            log("DATA", f"{sym}: skipped — {e}")

    if not all_X:
        raise ValueError(
            "No stocks produced valid features. "
            "Check build_rolling_features and data quality."
        )

    X = np.vstack(all_X).astype(np.float32)
    y = np.concatenate(all_y).astype(np.int32)
    X = np.nan_to_num(X, nan=0.0, posinf=3.0, neginf=-3.0)

    log("DATA", f"Total rows   : {len(X):,}")
    log("DATA", f"Features     : {X.shape[1]}  "
                f"({WINDOW_DAYS} days × {X.shape[1]//WINDOW_DAYS} indicators)")
    log("DATA", f"UP  labels   : {int(y.sum()):,}  ({y.mean():.1%})")
    log("DATA", f"DOWN labels  : {int((1-y).sum()):,}  ({1-y.mean():.1%})")

    return X, y


# ─── Training pipeline ────────────────────────────────────────

def train(symbols=None, save=True):
    if symbols is None:
        symbols = NIFTY200

    header("LIGHTGBM TRAINING PIPELINE")
    log("INFO", f"Symbols     : {len(symbols)}")
    log("INFO", f"Window      : {WINDOW_DAYS} days")
    log("INFO", f"Train years : {TRAIN_YEARS}")

    # ── Fetch + dataset ───────────────────────────────────────
    data      = fetch_training_data(symbols, TRAIN_YEARS)
    X, y      = build_dataset(data)

    # Get feature names from actual rolling features
    sample_df    = list(data.values())[0]
    nifty_series = _get_nifty(sample_df.index, years=TRAIN_YEARS + 1)
    feat_names   = build_rolling_features(
        sample_df, nifty_series=nifty_series
    ).columns.tolist()
    log("INFO", f"Feature names: {len(feat_names)}")

    # ── Split ─────────────────────────────────────────────────
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    log("SPLIT", f"Train : {len(X_tr):,}  |  Val : {len(X_val):,}")

    # ── Class weights ─────────────────────────────────────────
    cw  = compute_class_weight("balanced",
                                classes=np.array([0, 1]), y=y_tr)
    spw = round(float(cw[1] / cw[0]), 3)
    log("WEIGHT", f"scale_pos_weight = {spw}  (balances UP/DOWN imbalance)")

    # ── LightGBM ──────────────────────────────────────────────
    model = LGBMClassifier(
        objective         = "binary",
        metric            = "auc",
        n_estimators      = 2000,
        learning_rate     = 0.02,
        num_leaves        = 31,
        max_depth         = 5,
        min_child_samples = 50,
        min_child_weight  = 0.01,
        subsample         = 0.8,
        subsample_freq    = 1,
        colsample_bytree  = 0.7,
        reg_alpha         = 1.0,
        reg_lambda        = 5.0,
        scale_pos_weight  = spw,
        random_state      = 42,
        n_jobs            = -1,
        verbose           = -1,
    )

    header("TRAINING LightGBM")
    log("LGBM", f"n_estimators     : 2000 (early stop at 100)")
    log("LGBM", f"num_leaves       : 31")
    log("LGBM", f"scale_pos_weight : {spw}")
    log("LGBM", f"Features         : {X_tr.shape[1]}")

    model.fit(
        X_tr, y_tr,
        eval_set      = [(X_val, y_val)],
        eval_metric   = "auc",
        callbacks     = [
            lgb.early_stopping(stopping_rounds=100, verbose=False),
            lgb.log_evaluation(period=50),
        ]
    )
    log("LGBM", f"Best iteration   : {model.best_iteration_}")

    # ── Calibration ───────────────────────────────────────────
    header("CALIBRATING (Isotonic Regression)")
    cv         = StratifiedKFold(n_splits=5, shuffle=False)
    calibrated = CalibratedClassifierCV(model, method="isotonic", cv=cv)
    calibrated.fit(X_tr, y_tr)
    log("CAL", "CalibratedClassifierCV (isotonic) ✅")

    # ── Evaluate ──────────────────────────────────────────────
    header("EVALUATION")
    y_prob = calibrated.predict_proba(X_val)[:, 1]
    auc    = roc_auc_score(y_val, y_prob)

    # Probability distribution — key health check
    pcts = np.percentile(y_prob, [1, 5, 25, 50, 75, 95, 99])
    log("DIST", f"[1,5,25,50,75,95,99] = {[round(p, 3) for p in pcts]}")
    log("DIST", f"Range = {y_prob.min():.3f} – {y_prob.max():.3f}"
                f"  ({'✅ good spread' if y_prob.max() - y_prob.min() > 0.3 else '⚠ narrow — may be weak'})")

    # Best threshold by F1
    best_thr, best_f1 = 0.50, 0.0
    for thr in np.arange(0.20, 0.60, 0.01):
        pred  = (y_prob >= thr).astype(int)
        score = f1_score(y_val, pred, zero_division=0)
        if score > best_f1:
            best_f1  = score
            best_thr = thr

    y_pred = (y_prob >= best_thr).astype(int)
    acc    = accuracy_score(y_val, y_pred)

    log("EVAL", f"Best threshold  : {best_thr:.2f}  (F1={best_f1:.4f})")
    log("EVAL", f"Accuracy        : {acc:.1%}")
    log("EVAL", f"ROC AUC         : {auc:.4f}  "
                f"({'✅ has edge' if auc > 0.55 else '⚠ weak — near random'})")
    log("EVAL", f"Baseline (UP %) : {y_val.mean():.1%}")
    log("EVAL", f"Model edge      : {acc - y_val.mean():+.1%}")
    print(f"\n{classification_report(y_val, y_pred, target_names=['DOWN','UP'], zero_division=0)}")

    # ── Feature importance ────────────────────────────────────
    header("FEATURE IMPORTANCE (Top 15)")
    imps = model.feature_importances_
    fi   = sorted(
        zip(feat_names[:len(imps)], imps),
        key=lambda x: x[1], reverse=True
    )
    for rank, (name, imp) in enumerate(fi[:15], 1):
        bar = "█" * int(imp / (max(imps) + 1e-9) * 20)
        print(f"  #{rank:>2}  {name:<30}  {imp:>6.0f}  {bar}")
    divider()

    # ── Save ──────────────────────────────────────────────────
    if save:
        header("SAVING")
        os.makedirs(MODEL_DIR, exist_ok=True)

        with open(LGBM_CALIBRATOR_PATH, "wb") as f:
            pickle.dump(calibrated, f)
        log("SAVE", f"Calibrated model  → {LGBM_CALIBRATOR_PATH}")

        with open(LGBM_MODEL_PATH, "wb") as f:
            pickle.dump(model, f)
        log("SAVE", f"Raw LGBM model    → {LGBM_MODEL_PATH}")

        with open(LGBM_FEATURES_PATH, "wb") as f:
            pickle.dump(feat_names, f)
        log("SAVE", f"Feature names     → {LGBM_FEATURES_PATH}")

        with open(LGBM_THRESHOLD_PATH, "wb") as f:
            pickle.dump(best_thr, f)
        log("SAVE", f"Best threshold    → {LGBM_THRESHOLD_PATH}  ({best_thr:.3f})")

        log("SAVE", "All files saved ✅")

    divider()
    return {
        "model":     calibrated,
        "lgbm_raw":  model,
        "accuracy":  acc,
        "auc":       auc,
        "threshold": best_thr,
    }


# ─── Prediction (inference) ───────────────────────────────────

def predict(symbol, df, model=None):
    """
    Predict next-day direction using 5-day rolling window.

    Parameters
    ----------
    symbol : str    NSE symbol
    df     : DataFrame  at least 30 days OHLCV
    model  : calibrated LightGBM (loads from disk if None)

    Returns
    -------
    dict: symbol, prob, direction, confidence
    """
    header(f"LightGBM PREDICTION  —  {symbol}")

    # ── Load model ────────────────────────────────────────────
    if model is None:
        if not os.path.exists(LGBM_CALIBRATOR_PATH):
            log("PREDICT", "No model found — run train() first")
            return None
        with open(LGBM_CALIBRATOR_PATH, "rb") as f:
            model = pickle.load(f)
        log("PREDICT", "Calibrated model loaded ✅")

    # ── Load feature names ────────────────────────────────────
    feat_names = None
    if os.path.exists(LGBM_FEATURES_PATH):
        with open(LGBM_FEATURES_PATH, "rb") as f:
            feat_names = pickle.load(f)

    # ── Load threshold ────────────────────────────────────────
    threshold = 0.5
    if os.path.exists(LGBM_THRESHOLD_PATH):
        with open(LGBM_THRESHOLD_PATH, "rb") as f:
            threshold = pickle.load(f)
        log("PREDICT", f"Threshold loaded : {threshold:.3f}")

    # ── Build features ────────────────────────────────────────
    nifty = _get_nifty(df.index)
    feats = build_rolling_features(df, nifty_series=nifty)

    if len(feats) == 0:
        log("PREDICT", "No features built — need ≥ 30 days OHLCV")
        return None

    row = feats.tail(1).copy()

    # Align columns to training feature names
    if feat_names is not None:
        for col in feat_names:
            if col not in row.columns:
                row[col] = 0.0
        existing = [c for c in feat_names if c in row.columns]
        row = row[existing]

    X = np.nan_to_num(
        row.values.astype(np.float32),
        nan=0.0, posinf=3.0, neginf=-3.0
    )

    # ── Inference ─────────────────────────────────────────────
    prob       = float(model.predict_proba(X)[0][1])
    direction  = "UP 📈" if prob >= threshold else "DOWN 📉"
    confidence = prob if prob >= threshold else 1 - prob

    log("LGBM", f"Calibrated prob : {prob:.4f} ({prob:.1%})")
    log("LGBM", f"Threshold       : {threshold:.3f}")
    log("LGBM", f"Direction       : {direction}")
    log("LGBM", f"Confidence      : {confidence:.1%}")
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
    parser = argparse.ArgumentParser(description="LightGBM 5-day window predictor")
    parser.add_argument("--mode",   default="train", choices=["train", "predict"])
    parser.add_argument("--symbol", default="HDFCBANK")
    args = parser.parse_args()

    if args.mode == "train":
        result = train(symbols=NIFTY200, save=True)
        if result:
            print(f"\n  Accuracy  : {result['accuracy']:.1%}")
            print(f"  AUC       : {result['auc']:.4f}")
            print(f"  Threshold : {result['threshold']:.3f}")
            print(f"  Saved to  : {LGBM_CALIBRATOR_PATH}")

    elif args.mode == "predict":
        end   = datetime.now()
        start = end - timedelta(days=60)
        df = yf.download(
            f"{args.symbol}.NS",
            start=start.strftime("%Y-%m-%d"),
            end=end.strftime("%Y-%m-%d"),
            auto_adjust=True, progress=False
        )
        if len(df) >= WINDOW_DAYS + 25:
            r = predict(args.symbol, df)
            if r:
                print(f"\n  {r['symbol']} → {r['direction']}")
                print(f"  Prob       : {r['prob']:.1%}")
                print(f"  Confidence : {r['confidence']:.1%}")
        else:
            print(f"  Not enough data for {args.symbol}")