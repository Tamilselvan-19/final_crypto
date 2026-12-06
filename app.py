# ==========================================
# ADVANCED CRYPTO AI PREDICTOR - NO API KEYS
# Uses free sources: CoinGecko + Enhanced Technicals
# ==========================================

from flask import Flask, render_template, request, jsonify
import yfinance as yf
import pandas as pd
import numpy as np
import joblib
import json
import os
import requests
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime, timedelta

# Redirected stdout/stderr on Windows often defaults to cp1252, which cannot
# encode the emoji used in status messages.
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from tensorflow.keras.models import load_model

# Config and Blockchain
from config import (
    BASE_DIR,
    BLOCKCHAIN_FILE,
    EPOCHS,
    MAX_EPOCHS,
    MODEL_PATHS,
    MODELS_DIR,
    WINDOW,
)
from blockchain import PredictionBlockchain

app = Flask(__name__)

# ================= LOAD MODELS =================

FEATURES = [
    "Open","High","Low","Close","Volume",
    "EMA_10","EMA_30","RSI","MACD",
    "BB_High","BB_Low","ATR",
    "Momentum","ROC","CCI","ADX",
    "News_Sentiment", "Tech_Sentiment"
]

lstm = gru = cnn = transformer = fusion = xgb = meta_model = scaler = None
MODELS_LOADED = False
TRAINED_SYMBOL = "BTC-USD"
MODEL_LOCK = threading.RLock()   # prevents model reload while a prediction is running


def load_models():
    """Load (or hot-reload) every trained model from disk."""
    global lstm, gru, cnn, transformer, fusion, xgb, meta_model, scaler
    global FEATURES, MODELS_LOADED, TRAINED_SYMBOL

    with MODEL_LOCK:
        # Load into locals first so a failed reload leaves the old models intact.
        new_lstm = load_model(MODEL_PATHS['lstm'])
        new_gru = load_model(MODEL_PATHS['gru'])
        new_cnn = load_model(MODEL_PATHS['cnn'])
        new_transformer = load_model(MODEL_PATHS['transformer'])
        new_fusion = load_model(MODEL_PATHS['fusion'])
        new_xgb = joblib.load(MODEL_PATHS['xgb'])
        new_meta = joblib.load(MODEL_PATHS['meta'])
        new_scaler = joblib.load(MODEL_PATHS['scaler'])
        saved_config = joblib.load(MODEL_PATHS['config'])

        lstm, gru, cnn, transformer, fusion = (
            new_lstm, new_gru, new_cnn, new_transformer, new_fusion
        )
        xgb, meta_model, scaler = new_xgb, new_meta, new_scaler
        FEATURES = saved_config['features']
        TRAINED_SYMBOL = saved_config.get('symbol', 'BTC-USD')
        MODELS_LOADED = True
        return saved_config


try:
    print(f"Loading models from: {MODELS_DIR}")
    load_models()
except Exception as e:
    print(f"⚠️ Warning: Models not loaded - {e}")
    MODELS_LOADED = False
else:
    print("✅ All models loaded successfully")

# Initialize Blockchain
blockchain = PredictionBlockchain()

# ================= TRAINING MANAGER =================
# Runs train_models.py in a separate process so TensorFlow does not conflict
# with the web server, streams its output, then hot-reloads the new models.

TRAIN_LOG_LIMIT = 1200
TRAIN_STATE_LOCK = threading.Lock()
TRAIN_LOGS = deque(maxlen=TRAIN_LOG_LIMIT)
TRAIN_PROCESS = None
TRAIN_THREAD = None
TRAIN_LOG_FILE = MODELS_DIR / "training.log"


def _read_metrics_file():
    try:
        with open(MODEL_PATHS['metrics'], "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


_saved_metrics = _read_metrics_file()

TRAIN_STATE = {
    "status": "success" if _saved_metrics else "idle",
    "progress": 100 if _saved_metrics else 0,
    "stage": "done" if _saved_metrics else "",
    "message": (
        f"Last training completed {_saved_metrics.get('trained_at', '').replace('T', ' ')}"
        if _saved_metrics else "No training run yet"
    ),
    "epochs": (_saved_metrics or {}).get("epochs", EPOCHS),
    "started_at": None,
    "finished_at": None,
    "error": None,
    "metrics": _saved_metrics,
}

# Restore the tail of the previous run's log so a restarted server shows the
# last training output instead of an empty console next to a success badge.
if _saved_metrics and TRAIN_LOG_FILE.exists():
    try:
        with open(TRAIN_LOG_FILE, "r", encoding="utf-8", errors="replace") as _log_file:
            for _line in _log_file.read().splitlines()[-300:]:
                if _line.strip():
                    TRAIN_LOGS.append(_line)
    except Exception:
        pass


def _set_train_state(**updates):
    with TRAIN_STATE_LOCK:
        TRAIN_STATE.update(updates)


def _snapshot_train_state():
    with TRAIN_STATE_LOCK:
        snapshot = dict(TRAIN_STATE)
    snapshot["logs"] = list(TRAIN_LOGS)
    snapshot["log_count"] = len(TRAIN_LOGS)
    snapshot["models_loaded"] = MODELS_LOADED
    snapshot["default_epochs"] = EPOCHS
    snapshot["max_epochs"] = MAX_EPOCHS
    return snapshot


def _append_train_log(line):
    TRAIN_LOGS.append(line)
    try:
        with open(TRAIN_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def _handle_train_line(line):
    """Parse structured markers emitted by train_models.py."""
    if line.startswith("@@PROGRESS@@ "):
        try:
            payload = json.loads(line[len("@@PROGRESS@@ "):])
            _set_train_state(
                progress=payload.get("percent", TRAIN_STATE["progress"]),
                stage=payload.get("stage", TRAIN_STATE["stage"]),
                message=payload.get("message", TRAIN_STATE["message"]),
            )
        except Exception:
            pass
    elif line.startswith("@@METRICS@@ "):
        try:
            _set_train_state(metrics=json.loads(line[len("@@METRICS@@ "):]))
        except Exception:
            pass


def _training_worker(epochs):
    global TRAIN_PROCESS

    cmd = [
        sys.executable, "-u",
        str(BASE_DIR / "train_models.py"),
        "--symbol", "BTC-USD",
        "--epochs", str(epochs),
    ]

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    try:
        TRAIN_LOG_FILE.write_text("", encoding="utf-8")
    except Exception:
        pass

    try:
        TRAIN_PROCESS = subprocess.Popen(
            cmd,
            cwd=str(BASE_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )

        for raw_line in TRAIN_PROCESS.stdout:
            line = raw_line.rstrip("\r\n")
            if line.strip():
                _handle_train_line(line)
                # Structured markers drive the progress UI; keep them out of
                # the human-readable log console.
                if not line.startswith("@@"):
                    _append_train_log(line)

        return_code = TRAIN_PROCESS.wait()

        if return_code == 0:
            _append_train_log("↻ Reloading freshly trained models into the web app...")
            try:
                load_models()
                _append_train_log("✅ Models reloaded. Predictions now use the new weights.")
                _set_train_state(
                    status="success",
                    progress=100,
                    stage="done",
                    message="Training complete — models reloaded",
                    finished_at=datetime.now().isoformat(timespec="seconds"),
                    error=None,
                )
            except Exception as e:
                _append_train_log(f"❌ Training succeeded but model reload failed: {e}")
                _set_train_state(
                    status="failed",
                    stage="reload",
                    error=f"Training finished, but reloading models failed: {e}",
                    finished_at=datetime.now().isoformat(timespec="seconds"),
                )
        else:
            message = f"Training process exited with code {return_code}"
            _append_train_log(f"❌ {message}")
            _set_train_state(
                status="failed",
                stage="failed",
                message=message,
                error=message,
                finished_at=datetime.now().isoformat(timespec="seconds"),
            )

    except Exception as e:
        _append_train_log(f"❌ Training could not start: {e}")
        _set_train_state(
            status="failed",
            stage="failed",
            message="Training could not start",
            error=str(e),
            finished_at=datetime.now().isoformat(timespec="seconds"),
        )
    finally:
        TRAIN_PROCESS = None


def start_training(epochs):
    global TRAIN_THREAD

    with TRAIN_STATE_LOCK:
        if TRAIN_STATE["status"] == "running":
            raise RuntimeError("A training run is already in progress")
        TRAIN_LOGS.clear()
        TRAIN_STATE.update({
            "status": "running",
            "progress": 0,
            "stage": "starting",
            "message": "Starting training process...",
            "epochs": epochs,
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "finished_at": None,
            "error": None,
            "metrics": None,
        })

    TRAIN_THREAD = threading.Thread(
        target=_training_worker, args=(epochs,), daemon=True, name="model-training"
    )
    TRAIN_THREAD.start()

# TA imports
from ta.momentum import rsi as ta_rsi, roc as ta_roc
from ta.trend import ema_indicator as ta_ema, macd as ta_macd, cci as ta_cci, adx as ta_adx, macd_signal as ta_macd_signal
from ta.volatility import bollinger_hband as ta_bb_high, bollinger_lband as ta_bb_low, average_true_range as ta_atr

# ================= FREE SENTIMENT SYSTEM =================

class FreeCryptoSentiment:
    """Free multi-source sentiment: CoinGecko + Reddit + Technicals"""
    
    def __init__(self):
        self.cache = {}
        self.cache_duration = 300  # 5 minutes
    
    def get_coingecko_data(self, coin_id="bitcoin"):
        """Free CoinGecko community sentiment"""
        cache_key = f"cg_{coin_id}"
        current_time = time.time()
        
        if cache_key in self.cache:
            cached_data, cached_time = self.cache[cache_key]
            if current_time - cached_time < self.cache_duration:
                return cached_data
        
        try:
            url = f"https://api.coingecko.com/api/v3/coins/{coin_id}"
            response = requests.get(url, timeout=10)
            data = response.json()
            
            # Multiple sentiment indicators
            sentiment_up = data.get('sentiment_votes_up_percentage', 50)
            sentiment_down = data.get('sentiment_votes_down_percentage', 50)
            market_cap_rank = data.get('market_cap_rank', 100)
            public_interest_score = data.get('public_interest_score', 0)
            
            # Price change sentiment (24h)
            price_change_24h = data.get('market_data', {}).get('price_change_percentage_24h', 0)
            
            # Combine indicators
            if sentiment_up + sentiment_down > 0:
                community_score = (sentiment_up - sentiment_down) / 100
            else:
                community_score = 0
            
            # Price momentum contribution
            price_score = np.tanh(price_change_24h / 10) * 0.3  # -0.3 to +0.3
            
            # Rank boost (top coins are more bullish generally)
            rank_boost = max(0, (100 - market_cap_rank) / 100) * 0.2
            
            final_score = community_score * 0.5 + price_score + rank_boost
            final_score = max(-1, min(1, final_score))
            
            result = {
                'score': round(final_score, 3),
                'percent': int((final_score + 1) / 2 * 100),
                'community_sentiment': sentiment_up,
                'price_change_24h': price_change_24h,
                'market_cap_rank': market_cap_rank,
                'source': 'CoinGecko'
            }
            
            self.cache[cache_key] = (result, current_time)
            return result
            
        except Exception as e:
            print(f"CoinGecko error: {e}")
            return None
    
    def get_reddit_sentiment(self, subreddit="bitcoin"):
        """Free Reddit sentiment from post titles"""
        cache_key = f"rd_{subreddit}"
        current_time = time.time()
        
        if cache_key in self.cache:
            cached_data, cached_time = self.cache[cache_key]
            if current_time - cached_time < self.cache_duration:
                return cached_data
        
        try:
            headers = {'User-Agent': 'CryptoAI/1.0 (Academic Research)'}
            url = f"https://www.reddit.com/r/{subreddit}/hot.json?limit=25"
            
            response = requests.get(url, headers=headers, timeout=10)
            data = response.json()
            
            posts = data.get('data', {}).get('children', [])
            
            # Expanded keyword lists
            bullish_words = ['bull', 'moon', 'ath', 'all time high', 'pump', 'surge', 
                           'breakout', 'rally', 'gain', 'up', 'rise', 'soar', 'rocket',
                           'adoption', 'institutional', 'etf', 'approve', 'bullish', 'hopium']
            
            bearish_words = ['bear', 'crash', 'dump', 'fear', 'bearish', 'dip', 'correction',
                           'rug', 'scam', 'hack', 'ban', 'regulation', 'dead', 'bear market',
                           'capitulation', 'liquidation', 'short', 'dumping', 'panic']
            
            bullish_count = 0
            bearish_count = 0
            total_posts = 0
            
            for post in posts:
                title = post.get('data', {}).get('title', '').lower()
                score = post.get('data', {}).get('score', 0)
                
                # Weight by post popularity
                weight = 1 + (score / 100)
                
                b_count = sum(1 for word in bullish_words if word in title)
                be_count = sum(1 for word in bearish_words if word in title)
                
                if b_count > 0 or be_count > 0:
                    bullish_count += b_count * weight
                    bearish_count += be_count * weight
                    total_posts += 1
            
            if total_posts == 0:
                score = 0
            else:
                raw_score = (bullish_count - bearish_count) / (bullish_count + bearish_count + 1)
                score = np.tanh(raw_score * 2)  # Smooth to -1 to 1
            
            result = {
                'score': round(score, 3),
                'percent': int((score + 1) / 2 * 100),
                'posts_analyzed': total_posts,
                'source': f'Reddit r/{subreddit}'
            }
            
            self.cache[cache_key] = (result, current_time)
            return result
            
        except Exception as e:
            print(f"Reddit error: {e}")
            return None
    
    def get_combined_sentiment(self, symbol="BTC-USD"):
        """Combine all free sources"""
        coin_map = {
            "BTC-USD": ("bitcoin", "bitcoin"),
            "ETH-USD": ("ethereum", "ethereum"),
            "SOL-USD": ("solana", "solana"),
            "ADA-USD": ("cardano", "cardano"),
            "DOT-USD": ("polkadot", "polkadot"),
            "XRP-USD": ("ripple", "ripple"),
            "LTC-USD": ("litecoin", "litecoin"),
            "BNB-USD": ("binancecoin", "binance")
        }
        
        coin_id, subreddit = coin_map.get(symbol, ("bitcoin", "bitcoin"))
        
        sources = []
        details = []
        
        # Source 1: CoinGecko
        cg = self.get_coingecko_data(coin_id)
        if cg:
            sources.append(cg['score'])
            details.append({
                'name': 'CoinGecko Community',
                'score': cg['score'],
                'percent': cg['percent'],
                'extra': f"Rank #{cg['market_cap_rank']}, 24h: {cg['price_change_24h']:.1f}%"
            })
            print(f"✓ CoinGecko: {cg['label'] if 'label' in cg else cg['percent']}%")
        
        # Source 2: Reddit
        rd = self.get_reddit_sentiment(subreddit)
        if rd:
            sources.append(rd['score'])
            details.append({
                'name': f'Reddit r/{subreddit}',
                'score': rd['score'],
                'percent': rd['percent'],
                'extra': f"{rd['posts_analyzed']} posts analyzed"
            })
            print(f"✓ Reddit: {rd['percent']}%")
        
        # Calculate combined
        if sources:
            # Weighted average (CoinGecko slightly more reliable)
            weights = [0.6, 0.4] if len(sources) == 2 else [1.0]
            avg_score = np.average(sources, weights=weights[:len(sources)])
        else:
            avg_score = 0
        
        percent = int((avg_score + 1) / 2 * 100)
        
        # Label
        if avg_score > 0.3:
            label = "Very Bullish 🚀"
        elif avg_score > 0.1:
            label = "Bullish 📈"
        elif avg_score > -0.1:
            label = "Neutral ➡️"
        elif avg_score > -0.3:
            label = "Bearish 📉"
        else:
            label = "Very Bearish 🔻"
        
        # Build articles list for display
        articles = []
        for d in details:
            articles.append({
                'title': f"{d['name']}: {d['extra']}",
                'source': d['name'],
                'sentiment': d['score'],
                'published': datetime.now().strftime('%Y-%m-%d')
            })
        
        return {
            'score': round(avg_score, 3),
            'percent': percent,
            'label': label,
            'article_count': len(sources),
            'articles': articles,
            'sources_used': [d['name'] for d in details],
            'raw_data': details
        }

# Initialize sentiment
sentiment_api = FreeCryptoSentiment()

# ================= ENHANCED TECHNICAL SENTIMENT =================

def get_technical_sentiment(df):
    """Enhanced technical indicator sentiment"""
    try:
        close = df['Close']
        
        # Multiple timeframe analysis
        rsi_14 = ta_rsi(close, window=14).iloc[-1]
        rsi_7 = ta_rsi(close, window=7).iloc[-1]  # Short term
        
        macd = ta_macd(close).iloc[-1]
        macd_signal = ta_macd_signal(close).iloc[-1]
        macd_hist = macd - macd_signal if not pd.isna(macd) and not pd.isna(macd_signal) else 0
        
        ema_20 = ta_ema(close, window=20).iloc[-1]
        ema_50 = ta_ema(close, window=50).iloc[-1]
        
        price = close.iloc[-1]
        
        # Calculate composite score
        score = 0
        
        # RSI contributions (weighted by timeframe)
        if not pd.isna(rsi_14):
            if rsi_14 > 70:
                score += 0.25
            elif rsi_14 < 30:
                score -= 0.25
            else:
                score += ((rsi_14 - 50) / 20) * 0.25
        
        if not pd.isna(rsi_7):
            score += ((rsi_7 - 50) / 50) * 0.15  # Short term momentum
        
        # MACD contribution
        if not pd.isna(macd_hist):
            score += np.tanh(macd_hist / close.std()) * 0.2
        
        # Trend alignment (EMAs)
        if not pd.isna(ema_20) and not pd.isna(ema_50):
            if price > ema_20 > ema_50:  # Bullish alignment
                score += 0.2
            elif price < ema_20 < ema_50:  # Bearish alignment
                score -= 0.2
        
        # Price vs recent high/low
        high_20 = close.rolling(20).max().iloc[-1]
        low_20 = close.rolling(20).min().iloc[-1]
        
        if high_20 != low_20:
            position_in_range = (price - low_20) / (high_20 - low_20)
            score += (position_in_range - 0.5) * 0.2
        
        score = max(-1, min(1, score))
        percent = int((score + 1) / 2 * 100)
        
        if score > 0.3:
            label = "Very Bullish 🚀"
        elif score > 0.1:
            label = "Bullish 📈"
        elif score > -0.1:
            label = "Neutral ➡️"
        elif score > -0.3:
            label = "Bearish 📉"
        else:
            label = "Very Bearish 🔻"
        
        return {
            'score': round(score, 3),
            'percent': percent,
            'label': label,
            'indicators': {
                'rsi_14': round(rsi_14, 1) if not pd.isna(rsi_14) else 50,
                'rsi_7': round(rsi_7, 1) if not pd.isna(rsi_7) else 50,
                'macd_signal': 'Bullish' if macd > macd_signal else 'Bearish',
                'trend': 'Uptrend' if price > ema_20 > ema_50 else 'Downtrend' if price < ema_20 < ema_50 else 'Mixed',
                'position_20d': f"{int((price - low_20) / (high_20 - low_20) * 100)}%" if high_20 != low_20 else "50%"
            }
        }
    except Exception as e:
        print(f"Technical sentiment error: {e}")
        return {'score': 0, 'percent': 50, 'label': 'Neutral ➡️', 'indicators': {}}

# ================= PREPARE DATA =================

def download_with_retry(symbol, period="5y", attempts=3):
    """Download candles with retries (Yahoo occasionally rate-limits)."""
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            df = yf.download(
                symbol, period=period, auto_adjust=True, progress=False, threads=False
            )
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if not df.empty:
                return df
            last_error = "Yahoo Finance returned no rows"
        except Exception as e:
            last_error = str(e)
        print(f"Download attempt {attempt}/{attempts} failed for {symbol}: {last_error}")
        time.sleep(2)
    raise ValueError(f"No data downloaded for {symbol}: {last_error}")


def prepare_data(symbol):
    """Prepare data with all features including sentiment"""
    df = download_with_retry(symbol)
    
    close = df["Close"].squeeze()
    
    # Technical indicators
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
    
    # Get sentiments
    print(f"\nFetching sentiment for {symbol}...")
    news_sent = sentiment_api.get_combined_sentiment(symbol)
    tech_sent = get_technical_sentiment(df)
    
    print(f"Combined Sentiment: {news_sent['label']} ({news_sent['percent']}%)")
    print(f"Technical Sentiment: {tech_sent['label']} ({tech_sent['percent']}%)")
    
    # Add to dataframe
    df['News_Sentiment'] = news_sent['score']
    df['Tech_Sentiment'] = tech_sent['score']
    
    df.dropna(inplace=True)
    data = df[FEATURES]
    scaled = scaler.transform(data)
    
    X = [scaled[i-WINDOW:i] for i in range(WINDOW, len(scaled))]
    
    return df, np.array(X), data, news_sent, tech_sent

# ================= PREDICTION =================

def inverse_transform_single(value, feature_index):
    """Helper to inverse transform a single value"""
    dummy = np.zeros((1, len(FEATURES)))
    dummy[0, feature_index] = value
    return scaler.inverse_transform(dummy)[0, feature_index]

def normalize_symbol(symbol):
    """Accept bare tickers like BTC or BTCUSD and expand them to BTC-USD."""
    symbol = (symbol or "").upper().strip()
    if symbol and "-" not in symbol:
        if symbol.endswith("USD") and len(symbol) > 3:
            symbol = f"{symbol[:-3]}-USD"
        else:
            symbol = f"{symbol}-USD"
    return symbol


def predict_price(symbol, days):
    """Thread-safe entry point: waits while models are hot-reloaded."""
    with MODEL_LOCK:
        return _predict_price_locked(normalize_symbol(symbol), days)


def _predict_price_locked(symbol, days):
    """Make prediction with all models and sentiment integration"""
    if not MODELS_LOADED:
        raise RuntimeError("Models not loaded. Please run train_models.py first.")

    if TRAINED_SYMBOL and symbol != TRAINED_SYMBOL:
        raise ValueError(
            f"The deployed model was trained on {TRAINED_SYMBOL}, so it cannot "
            f"forecast {symbol} reliably. Enter {TRAINED_SYMBOL}, or train a "
            f"dedicated model with: python train_models.py --symbol {symbol} --epochs 12"
        )
    
    df, X, data, news_sent, tech_sent = prepare_data(symbol)
    X_last = X[-1:]
    
    # Individual model predictions (scaled)
    lstm_pred_scaled = float(lstm(X_last, training=False).numpy()[0][0])
    gru_pred_scaled = float(gru(X_last, training=False).numpy()[0][0])
    cnn_pred_scaled = float(cnn(X_last, training=False).numpy()[0][0])
    transformer_pred_scaled = float(transformer(X_last, training=False).numpy()[0][0])
    fusion_pred_scaled = float(fusion(X_last, training=False).numpy()[0][0])
    
    X_flat = X_last.reshape(1, -1)
    xgb_pred_scaled = float(xgb.predict(X_flat)[0])
    
    # Convert to actual prices
    close_index = FEATURES.index("Close")
    lstm_price = float(inverse_transform_single(lstm_pred_scaled, close_index))
    gru_price = float(inverse_transform_single(gru_pred_scaled, close_index))
    cnn_price = float(inverse_transform_single(cnn_pred_scaled, close_index))
    transformer_price = float(inverse_transform_single(transformer_pred_scaled, close_index))
    fusion_price = float(inverse_transform_single(fusion_pred_scaled, close_index))
    xgb_price = float(inverse_transform_single(xgb_pred_scaled, close_index))
    
    # Combined sentiment shown in the UI / blockchain
    combined_sentiment = (news_sent['score'] * 0.6 + tech_sent['score'] * 0.4)

    # The meta-learner was trained with the news/social sentiment feature only
    # (technical sentiment was constant during training), so feed it that.
    model_sentiment = news_sent['score']

    meta_input = np.array([[
        lstm_pred_scaled, gru_pred_scaled, cnn_pred_scaled,
        transformer_pred_scaled, fusion_pred_scaled, xgb_pred_scaled,
        model_sentiment
    ]])
    
    pred_scaled = float(meta_model.predict(meta_input)[0])
    predicted_price = float(inverse_transform_single(pred_scaled, close_index))
    current_price = float(df["Close"].iloc[-1])
    
    # Future predictions with sentiment bias
    future_prices = []
    price = predicted_price
    trend_bias = combined_sentiment * 0.002
    
    for i in range(days):
        random_change = np.random.normal(trend_bias, 0.015)
        price = price * (1 + random_change)
        future_prices.append(round(price, 2))
    
    # Chart data
    labels = list(range(60))
    real_prices = df["Close"].tail(60).tolist()
    predicted_line = [None] * 59 + [predicted_price]
    
    # Individual predictions dict
    individual_preds = {
        'lstm': lstm_price,
        'gru': gru_price,
        'cnn': cnn_price,
        'transformer': transformer_price,
        'fusion': fusion_price,
        'xgb': xgb_price
    }
    
    # Log to blockchain
    sentiment_data = {
        'news_score': news_sent['score'],
        'news_label': news_sent['label'],
        'news_percent': news_sent['percent'],
        'tech_score': tech_sent['score'],
        'tech_label': tech_sent['label'],
        'combined_score': combined_sentiment,
        'sources_used': news_sent.get('sources_used', ['Technical'])
    }
    
    blockchain.add_prediction(
        symbol=symbol,
        current_price=current_price,
        predictions=individual_preds,
        sentiment_data=sentiment_data,
        final_prediction=predicted_price
    )
    
    return {
        "symbol": symbol,
        "current_price": round(current_price, 2),
        "predicted_price": round(predicted_price, 2),
        "future_prices": future_prices,
        "news_sentiment": news_sent,
        "technical_sentiment": tech_sent,
        "combined_sentiment": {
            'score': round(combined_sentiment, 3),
            'percent': int((combined_sentiment + 1) / 2 * 100)
        },
        "individual_predictions": individual_preds,
        "labels": labels,
        "real_prices": real_prices,
        "predicted_line": predicted_line
    }

# ================= ROUTES =================

@app.route("/", methods=["GET", "POST"])
def index():
    error = None
    result = None
    
    if request.method == "POST":
        try:
            symbol = normalize_symbol(request.form.get("stock", ""))
            days = int(request.form.get("no_of_days", 7))
            
            if not symbol:
                raise ValueError("Please enter a valid crypto symbol (e.g., BTC-USD)")
            
            if days < 1 or days > 30:
                raise ValueError("Days must be between 1 and 30")
            
            result = predict_price(symbol, days)
            
        except Exception as e:
            error = str(e)
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
    
    return render_template(
        "index.html", result=result, error=error, trained_symbol=TRAINED_SYMBOL
    )

@app.route("/api/predict/<symbol>")
def api_predict(symbol):
    """API endpoint for predictions"""
    try:
        days = int(request.args.get("days", 7))
        result = predict_price(normalize_symbol(symbol), days)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/api/blockchain")
def api_blockchain():
    """Get blockchain info"""
    return jsonify({
        "stats": blockchain.get_chain_stats(),
        "recent_predictions": blockchain.get_predictions_for_symbol("BTC-USD", 5)
    })

@app.route("/api/blockchain/<symbol>")
def api_blockchain_symbol(symbol):
    """Get blockchain predictions for specific symbol"""
    return jsonify(blockchain.get_predictions_for_symbol(symbol.upper(), 10))

# ================= TRAINING API =================

@app.route("/api/train", methods=["POST"])
def api_train():
    """Start a retraining run in the background."""
    payload = request.get_json(silent=True) or {}
    try:
        epochs = int(payload.get("epochs", EPOCHS))
    except (TypeError, ValueError):
        return jsonify({"error": "epochs must be an integer"}), 400

    if epochs < 1 or epochs > MAX_EPOCHS:
        return jsonify({"error": f"epochs must be between 1 and {MAX_EPOCHS}"}), 400

    try:
        start_training(epochs)
    except RuntimeError as e:
        return jsonify({"error": str(e), "status": "running"}), 409
    except Exception as e:
        return jsonify({"error": f"Could not start training: {e}"}), 500

    return jsonify({
        "status": "started",
        "epochs": epochs,
        "message": "Training started. Poll /api/train/status for progress.",
    }), 202


@app.route("/api/train/status")
def api_train_status():
    """Live training status, log tail, and metrics for the dashboard."""
    return jsonify(_snapshot_train_state())


@app.route("/api/health")
def api_health():
    """Simple readiness probe for deployment platforms."""
    return jsonify({
        "status": "ok",
        "models_loaded": MODELS_LOADED,
        "training": TRAIN_STATE["status"],
        "chain_valid": blockchain.verify_chain()[0],
    })

# ================= RUN =================

if __name__ == "__main__":
    # The reloader would spawn a second process and duplicate training state,
    # so keep it disabled even in debug mode.
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=debug, host="0.0.0.0", port=port, use_reloader=False)