# ==========================================
# FINAL HYBRID CRYPTO AI TRAINING SYSTEM
# LSTM + GRU + CNN-LSTM + Transformer + Temporal Fusion + XGBoost
# No External API Keys Required
#
# Run manually:
#   python train_models.py --epochs 12
#
# The web app runs this file in a background process and streams the
# @@PROGRESS@@ / @@EPOCH@@ / @@METRICS@@ lines to the dashboard.
# ==========================================

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime

# Make sure redirected stdout (used by the web app) can carry emojis.
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor

from tensorflow.keras.callbacks import Callback, EarlyStopping
from tensorflow.keras.layers import (
    LSTM,
    GRU,
    Attention,
    Concatenate,
    Conv1D,
    Dense,
    Dropout,
    GlobalAveragePooling1D,
    Input,
    LayerNormalization,
    MaxPooling1D,
    MultiHeadAttention,
)
from tensorflow.keras.models import Model, Sequential, load_model
from tensorflow.keras.optimizers import Adam

# TA imports
from ta.momentum import rsi as ta_rsi, roc as ta_roc
from ta.trend import adx as ta_adx, cci as ta_cci, ema_indicator as ta_ema, macd as ta_macd
from ta.volatility import (
    average_true_range as ta_atr,
    bollinger_hband as ta_bb_high,
    bollinger_lband as ta_bb_low,
)

# Config
from config import BATCH_SIZE, EPOCHS, MODEL_PATHS, MODELS_DIR, WINDOW

# IMPORTANT: DO NOT CHANGE ORDER
FEATURES = [
    "Open", "High", "Low", "Close", "Volume",
    "EMA_10", "EMA_30", "RSI", "MACD",
    "BB_High", "BB_Low", "ATR",
    "Momentum", "ROC", "CCI", "ADX",
    "News_Sentiment", "Tech_Sentiment",
]


# ================= MACHINE-READABLE PROGRESS =================
# Lines prefixed with @@...@@ are parsed by app.py. Everything else is
# normal human-readable console output shown in the live log panel.

def emit(kind, payload):
    print(f"@@{kind}@@ {json.dumps(payload, default=str)}", flush=True)


def progress(percent, stage, message):
    emit("PROGRESS", {
        "percent": round(float(percent), 1),
        "stage": stage,
        "message": message,
    })


class EpochProgress(Callback):
    """Report global training progress after every epoch."""

    def __init__(self, model_name, base, span, epochs):
        super().__init__()
        self.model_name = model_name
        self.base = base
        self.span = span
        self.epochs = epochs

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        done = epoch + 1
        frac = min(1.0, done / max(1, self.epochs))
        progress(
            self.base + self.span * frac,
            self.model_name,
            f"{self.model_name} epoch {done}/{self.epochs}",
        )
        emit("EPOCH", {
            "model": self.model_name,
            "epoch": done,
            "epochs": self.epochs,
            "loss": logs.get("loss"),
            "val_loss": logs.get("val_loss"),
        })


# ================= FREE SENTIMENT ANALYZER =================

class FreeSentimentAnalyzer:
    """Free crypto sentiment using CoinGecko (no API key required)."""

    def __init__(self):
        self.cache = {}
        self.cache_duration = 300  # 5 minutes

    def get_coingecko_sentiment(self, coin_id="bitcoin"):
        cache_key = f"cg_{coin_id}"
        current_time = datetime.now().timestamp()

        if cache_key in self.cache:
            cached_data, cached_time = self.cache[cache_key]
            if current_time - cached_time < self.cache_duration:
                return cached_data

        try:
            url = f"https://api.coingecko.com/api/v3/coins/{coin_id}"
            response = requests.get(url, timeout=10)
            data = response.json()

            sentiment_up = data.get("sentiment_votes_up_percentage", 50)
            sentiment_down = data.get("sentiment_votes_down_percentage", 50)
            market_cap_rank = data.get("market_cap_rank", 100)

            if sentiment_up + sentiment_down > 0:
                score = (sentiment_up - sentiment_down) / 100
            else:
                score = 0

            if market_cap_rank and market_cap_rank <= 10:
                score *= 1.2

            score = max(-1, min(1, score))
            result = {
                "score": score,
                "percent": int((score + 1) / 2 * 100),
                "label": self._get_label(score),
                "source": "CoinGecko Community",
                "rank": market_cap_rank,
            }

            self.cache[cache_key] = (result, current_time)
            return result

        except Exception as e:
            print(f"CoinGecko error: {e}")
            return self._neutral_sentiment()

    def _get_label(self, score):
        if score > 0.3:
            return "Very Bullish 🚀"
        elif score > 0.1:
            return "Bullish 📈"
        elif score > -0.1:
            return "Neutral ➡️"
        elif score > -0.3:
            return "Bearish 📉"
        else:
            return "Very Bearish 🔻"

    def _neutral_sentiment(self):
        return {
            "score": 0,
            "percent": 50,
            "label": "Neutral ➡️",
            "source": "Fallback",
            "rank": 0,
        }

    def get_sentiment(self, symbol="BTC-USD"):
        coin_map = {
            "BTC-USD": "bitcoin",
            "ETH-USD": "ethereum",
            "SOL-USD": "solana",
            "ADA-USD": "cardano",
            "DOT-USD": "polkadot",
            "XRP-USD": "ripple",
            "LTC-USD": "litecoin",
            "BNB-USD": "binancecoin",
        }
        coin_id = coin_map.get(symbol, "bitcoin")
        return self.get_coingecko_sentiment(coin_id)


# ================= DATA =================

def download_ohlcv(symbol, attempts=3):
    """Download daily candles with a few retries for flaky public endpoints."""
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            print(f"Downloading {symbol} OHLCV data (attempt {attempt}/{attempts})...")
            df = yf.download(
                symbol,
                start="2015-01-01",
                auto_adjust=True,
                progress=False,
                threads=False,
            )
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if not df.empty:
                return df
            last_error = "Yahoo Finance returned no rows"
        except Exception as e:
            last_error = str(e)
            print(f"Download error: {e}")
        time.sleep(3)

    raise RuntimeError(f"Could not download data for {symbol}: {last_error}")


def add_technical_indicators(df):
    close = df["Close"].squeeze()
    df["EMA_10"] = ta_ema(close, window=10)
    df["EMA_30"] = ta_ema(close, window=30)
    df["RSI"] = ta_rsi(close, window=14)
    df["MACD"] = ta_macd(close)
    df["BB_High"] = ta_bb_high(close)
    df["BB_Low"] = ta_bb_low(close)
    df["ATR"] = ta_atr(df["High"].squeeze(), df["Low"].squeeze(), close, window=14)
    df["Momentum"] = close.diff()
    df["ROC"] = ta_roc(close)
    df["CCI"] = ta_cci(df["High"].squeeze(), df["Low"].squeeze(), close, window=20)
    df["ADX"] = ta_adx(df["High"].squeeze(), df["Low"].squeeze(), close, window=14)
    return df


def build_sequences(scaled, window):
    X, y = [], []
    for i in range(window, len(scaled)):
        X.append(scaled[i - window:i])
        y.append(scaled[i, FEATURES.index("Close")])
    return np.asarray(X), np.asarray(y)


def inverse_close(scaler, values):
    """Inverse-transform a vector of scaled Close values."""
    values = np.asarray(values).reshape(-1)
    dummy = np.zeros((len(values), len(FEATURES)))
    dummy[:, FEATURES.index("Close")] = values
    return scaler.inverse_transform(dummy)[:, FEATURES.index("Close")]


# ================= MODEL DEFINITIONS =================

def build_lstm(input_shape):
    model = Sequential([
        Input(shape=input_shape),
        LSTM(128, return_sequences=True),
        Dropout(0.3),
        LSTM(64),
        Dropout(0.3),
        Dense(1),
    ])
    model.compile(optimizer=Adam(0.0005), loss="mse")
    return model


def build_gru(input_shape):
    model = Sequential([
        Input(shape=input_shape),
        GRU(128, return_sequences=True),
        Dropout(0.3),
        GRU(64),
        Dropout(0.3),
        Dense(1),
    ])
    model.compile(optimizer=Adam(0.0005), loss="mse")
    return model


def build_cnn_lstm(input_shape):
    model = Sequential([
        Input(shape=input_shape),
        Conv1D(64, 3, activation="relu"),
        MaxPooling1D(2),
        LSTM(100),
        Dropout(0.3),
        Dense(1),
    ])
    model.compile(optimizer=Adam(0.0005), loss="mse")
    return model


def build_transformer(input_shape):
    inputs = Input(shape=input_shape)
    attention = MultiHeadAttention(num_heads=4, key_dim=32)(inputs, inputs)
    x = LayerNormalization()(attention + inputs)
    x = Dense(128, activation="relu")(x)
    x = Dense(64, activation="relu")(x)
    x = GlobalAveragePooling1D()(x)
    outputs = Dense(1)(x)
    model = Model(inputs, outputs)
    model.compile(optimizer=Adam(0.0005), loss="mse")
    return model


def build_temporal_fusion(input_shape):
    inputs = Input(shape=input_shape)
    lstm_out = LSTM(64, return_sequences=True)(inputs)
    gru_out = GRU(64, return_sequences=True)(inputs)
    combined = Concatenate()([lstm_out, gru_out])
    attention = Attention()([combined, combined])
    x = GlobalAveragePooling1D()(attention)
    x = Dense(64, activation="relu")(x)
    outputs = Dense(1)(x)
    model = Model(inputs, outputs)
    model.compile(optimizer=Adam(0.0005), loss="mse")
    return model


def train_neural_model(name, builder, X_train, y_train, epochs, base, span):
    print(f"\nTraining {name} ({epochs} epochs)...")
    model = builder((X_train.shape[1], X_train.shape[2]))
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
        EpochProgress(name, base, span, epochs),
    ]
    model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        shuffle=False,
        callbacks=callbacks,
        verbose=2,
    )
    return model


# ================= TRAINING PIPELINE =================

def run_training(symbol="BTC-USD", epochs=EPOCHS):
    started = time.time()
    trained_at = datetime.now().isoformat(timespec="seconds")

    progress(1, "setup", "Starting training run")
    print("=" * 60)
    print("CRYPTO AI TRAINING SYSTEM - NO API KEYS NEEDED")
    print("=" * 60)
    print(f"Symbol: {symbol} | Epochs: {epochs} | Window: {WINDOW}")

    # ---- Data ----
    df = download_ohlcv(symbol)
    print(f"Downloaded {len(df)} daily candles ({df.index[0].date()} → {df.index[-1].date()})")
    progress(4, "data", f"Downloaded {len(df)} candles")

    print("Calculating technical indicators...")
    df = add_technical_indicators(df)
    progress(7, "indicators", "Technical indicators calculated")

    print("Fetching free sentiment data...")
    sentiment_data = FreeSentimentAnalyzer().get_sentiment(symbol)
    print(f"Sentiment: {sentiment_data['label']} ({sentiment_data['percent']}%) from {sentiment_data['source']}")
    df["News_Sentiment"] = sentiment_data["score"]
    df["Tech_Sentiment"] = 0  # constant at training time, computed live at prediction time

    df.dropna(inplace=True)
    data = df[FEATURES]
    print(f"Usable rows after indicators: {len(data)}")

    # ---- Scale + sequences ----
    # Fit the scaler on all available history so today's price maps into the
    # same range the models are trained on. Frequent retraining (Train button)
    # keeps that range current. Test metrics are still measured on unseen rows.
    scaler = MinMaxScaler()
    scaler.fit(data)
    X, y = build_sequences(scaler.transform(data), WINDOW)
    progress(10, "sequences", f"Built {len(X)} sliding windows")

    # Chronological 80 / 10 / 10 split:
    #   train  -> base neural nets + XGBoost
    #   meta   -> trains the stacked meta-learner (out-of-sample base predictions)
    #   test   -> untouched, used for the metrics shown in the UI
    n = len(X)
    train_end = int(n * 0.80)
    meta_end = int(n * 0.90)

    X_train, y_train = X[:train_end], y[:train_end]
    X_meta, y_meta = X[train_end:meta_end], y[train_end:meta_end]
    X_test, y_test = X[meta_end:], y[meta_end:]

    if min(len(X_train), len(X_meta), len(X_test)) < 20:
        raise RuntimeError("Not enough samples to train/validate/test. Try a longer history.")

    print(f"\nTraining samples : {len(X_train)}")
    print(f"Meta samples     : {len(X_meta)}")
    print(f"Test samples     : {len(X_test)}")
    print(f"Features         : {X.shape[2]}")
    progress(11, "split", f"Train {len(X_train)} | Meta {len(X_meta)} | Test {len(X_test)}")

    # ---- Base neural models (14% progress each) ----
    model_specs = [
        ("lstm", "LSTM", build_lstm, 11, 14),
        ("gru", "GRU", build_gru, 25, 14),
        ("cnn", "CNN-LSTM", build_cnn_lstm, 39, 13),
        ("transformer", "Transformer", build_transformer, 52, 13),
        ("fusion", "Temporal Fusion", build_temporal_fusion, 65, 13),
    ]

    models = {}
    for key, label, builder, base, span in model_specs:
        progress(base, label, f"Training {label}...")
        models[key] = train_neural_model(
            label, builder, X_train, y_train, epochs, base, span
        )
        print(f"✓ {label} trained")
        progress(base + span, label, f"{label} finished")

    # ---- XGBoost ----
    progress(78, "XGBoost", "Training XGBoost...")
    print("\nTraining XGBoost...")
    xgb = XGBRegressor(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.03,
        subsample=0.9,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=42,
    )
    X_train_flat = X_train.reshape(len(X_train), -1)
    X_meta_flat = X_meta.reshape(len(X_meta), -1)
    X_test_flat = X_test.reshape(len(X_test), -1)
    xgb.fit(X_train_flat, y_train)
    print("✓ XGBoost trained")
    progress(85, "XGBoost", "XGBoost finished")

    def base_predictions(Xs):
        """Base-model predictions (scaled) for a set of windows."""
        feats = [
            models[key].predict(Xs, verbose=0).flatten()
            for key in ("lstm", "gru", "cnn", "transformer", "fusion")
        ]
        feats.append(xgb.predict(Xs.reshape(len(Xs), -1)))
        return np.column_stack(feats)

    # ---- Stacked meta-learner (trained on held-out meta split) ----
    progress(86, "Meta-Learner", "Building meta-learner features...")
    print("\nTraining Meta-Learner...")
    meta_X = np.column_stack([
        base_predictions(X_meta),
        np.full(len(X_meta), sentiment_data["score"]),
    ])

    meta_model = XGBRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.9,
        n_jobs=-1,
        random_state=42,
    )
    meta_model.fit(meta_X, y_meta)
    print("✓ Meta-Learner trained")
    progress(90, "Meta-Learner", "Meta-Learner finished")

    # ---- Evaluate on the untouched test split ----
    progress(92, "evaluation", "Evaluating on held-out test data...")
    test_meta_X = np.column_stack([
        base_predictions(X_test),
        np.full(len(X_test), sentiment_data["score"]),
    ])
    pred_scaled = meta_model.predict(test_meta_X)

    predicted_prices = inverse_close(scaler, pred_scaled)
    actual_prices = inverse_close(scaler, y_test)

    rmse = math.sqrt(mean_squared_error(actual_prices, predicted_prices))
    mae = mean_absolute_error(actual_prices, predicted_prices)
    mape = mean_absolute_percentage_error(actual_prices, predicted_prices)
    r2 = r2_score(actual_prices, predicted_prices)

    actual_direction = np.sign(np.diff(actual_prices))
    pred_direction = np.sign(np.diff(predicted_prices))
    directional_accuracy = float(np.mean(actual_direction == pred_direction)) if len(actual_direction) else 0.0

    actual_class = (actual_direction > 0).astype(int)
    pred_class = (pred_direction > 0).astype(int)
    f1 = float(f1_score(actual_class, pred_class, zero_division=0)) if len(actual_class) else 0.0

    duration = time.time() - started
    metrics = {
        "symbol": symbol,
        "epochs": epochs,
        "window": WINDOW,
        "features": len(FEATURES),
        "trained_at": trained_at,
        "duration_seconds": round(duration, 1),
        "train_samples": int(len(X_train)),
        "meta_samples": int(len(X_meta)),
        "test_samples": int(len(X_test)),
        "rmse": float(rmse),
        "mae": float(mae),
        "mape": float(mape),
        "r2": float(r2),
        "directional_accuracy": directional_accuracy,
        "f1": f1,
    }

    print("\n" + "=" * 60)
    print("MODEL PERFORMANCE (held-out test set)")
    print("=" * 60)
    print(f"RMSE        : ${rmse:,.2f}")
    print(f"MAE         : ${mae:,.2f}")
    print(f"MAPE        : {mape * 100:.2f}%")
    print(f"R2          : {r2:.4f}")
    print(f"Directional : {directional_accuracy * 100:.2f}%")
    print(f"F1 Score    : {f1 * 100:.2f}%")
    print(f"Duration    : {duration / 60:.1f} min")
    print("=" * 60)
    emit("METRICS", metrics)
    progress(95, "evaluation", "Evaluation complete")

    # ---- Refit the meta-learner on the latest out-of-sample data ----
    # The evaluation above used a meta-learner trained on the older 10% slice.
    # For deployment we refit it on every out-of-sample prediction available
    # (meta + test), so it reflects the most recent market regime. Reported
    # metrics still come from the pre-refit evaluation.
    print("\nRefitting meta-learner on the latest out-of-sample data...")
    deployment_meta = XGBRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.9,
        n_jobs=-1,
        random_state=42,
    )
    deployment_meta.fit(
        np.vstack([meta_X, test_meta_X]),
        np.concatenate([y_meta, y_test]),
    )

    latest_meta_X = np.column_stack([
        base_predictions(X[-1:]),
        np.array([sentiment_data["score"]]),
    ])
    latest_scaled = float(deployment_meta.predict(latest_meta_X)[0])
    latest_price = float(inverse_close(scaler, [latest_scaled])[0])
    metrics["meta_refit"] = True
    metrics["latest_prediction"] = round(latest_price, 2)
    print(f"✓ Deployment meta-learner refit on {len(meta_X) + len(test_meta_X)} windows")
    print(f"Latest deployed prediction: ${latest_price:,.2f}")

    # ---- Save ----
    progress(96, "saving", "Saving models...")
    print("\nSaving models...")
    models["lstm"].save(MODEL_PATHS["lstm"])
    models["gru"].save(MODEL_PATHS["gru"])
    models["cnn"].save(MODEL_PATHS["cnn"])
    models["transformer"].save(MODEL_PATHS["transformer"])
    models["fusion"].save(MODEL_PATHS["fusion"])

    joblib.dump(xgb, MODEL_PATHS["xgb"])
    joblib.dump(deployment_meta, MODEL_PATHS["meta"])
    joblib.dump(scaler, MODEL_PATHS["scaler"])

    config = {
        "features": FEATURES,
        "window": WINDOW,
        "sentiment_training": sentiment_data["score"],
        "symbol": symbol,
        "epochs": epochs,
        "trained_at": trained_at,
        "metrics": metrics,
    }
    joblib.dump(config, MODEL_PATHS["config"])

    with open(MODEL_PATHS["metrics"], "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    progress(100, "done", "All models saved successfully")
    print("\n" + "=" * 60)
    print("ALL MODELS SAVED SUCCESSFULLY")
    print("=" * 60)
    print(f"Models location: {MODELS_DIR}")
    print("Total: 5 neural networks + XGBoost + Meta-ensemble")
    emit("DONE", {"ok": True, "metrics": metrics})
    return metrics


def refit_meta_only(symbol="BTC-USD"):
    """Refit only the deployment meta-learner from saved base models.

    Useful after new candles arrive without paying for a full neural retrain.
    Evaluation metrics in models/metrics.json are preserved.
    """
    started = time.time()
    print("=" * 60)
    print("REFITTING META-LEARNER ONLY (saved base models)")
    print("=" * 60)

    saved_config = joblib.load(MODEL_PATHS["config"])
    sentiment_score = float(saved_config.get("sentiment_training", 0.0))

    df = download_ohlcv(symbol)
    df = add_technical_indicators(df)
    df["News_Sentiment"] = sentiment_score
    df["Tech_Sentiment"] = 0
    df.dropna(inplace=True)
    data = df[FEATURES]

    scaler = joblib.load(MODEL_PATHS["scaler"])
    X, y = build_sequences(scaler.transform(data), WINDOW)

    n = len(X)
    train_end = int(n * 0.80)
    meta_end = int(n * 0.90)
    X_meta, y_meta = X[train_end:meta_end], y[train_end:meta_end]
    X_test, y_test = X[meta_end:], y[meta_end:]

    models = {
        key: load_model(MODEL_PATHS[key])
        for key in ("lstm", "gru", "cnn", "transformer", "fusion")
    }
    xgb = joblib.load(MODEL_PATHS["xgb"])

    def base_predictions(Xs):
        feats = [
            models[key].predict(Xs, verbose=0).flatten()
            for key in ("lstm", "gru", "cnn", "transformer", "fusion")
        ]
        feats.append(xgb.predict(Xs.reshape(len(Xs), -1)))
        return np.column_stack(feats)

    meta_X = np.column_stack([base_predictions(X_meta), np.full(len(X_meta), sentiment_score)])
    test_X = np.column_stack([base_predictions(X_test), np.full(len(X_test), sentiment_score)])

    deployment_meta = XGBRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.9,
        n_jobs=-1,
        random_state=42,
    )
    deployment_meta.fit(
        np.vstack([meta_X, test_X]),
        np.concatenate([y_meta, y_test]),
    )

    latest_X = np.column_stack([
        base_predictions(X[-1:]),
        np.array([sentiment_score]),
    ])
    latest_scaled = float(deployment_meta.predict(latest_X)[0])
    latest_price = float(inverse_close(scaler, [latest_scaled])[0])

    joblib.dump(deployment_meta, MODEL_PATHS["meta"])
    saved_config["meta_refit"] = True
    saved_config["latest_prediction"] = round(latest_price, 2)
    joblib.dump(saved_config, MODEL_PATHS["config"])

    try:
        metrics = _read_json(MODEL_PATHS["metrics"]) or {}
    except Exception:
        metrics = {}
    metrics["meta_refit"] = True
    metrics["latest_prediction"] = round(latest_price, 2)
    with open(MODEL_PATHS["metrics"], "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"✓ Meta-learner refit on {len(meta_X) + len(test_X)} windows")
    print(f"Latest prediction: ${latest_price:,.2f}")
    print(f"Duration: {time.time() - started:.1f}s")
    return latest_price


def _read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Train the crypto forecasting ensemble")
    parser.add_argument("--symbol", default="BTC-USD", help="yfinance symbol (default: BTC-USD)")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Training epochs per neural network")
    parser.add_argument(
        "--refit-meta-only",
        action="store_true",
        help="Only refit the meta-learner using the saved base models (fast)",
    )
    args = parser.parse_args()

    if args.epochs < 1 or args.epochs > 50:
        parser.error("--epochs must be between 1 and 50")

    np.random.seed(42)
    try:
        import tensorflow as tf
        tf.random.set_seed(42)
    except Exception:
        pass

    if args.refit_meta_only:
        refit_meta_only(symbol=args.symbol.upper().strip())
    else:
        run_training(symbol=args.symbol.upper().strip(), epochs=args.epochs)


if __name__ == "__main__":
    main()
