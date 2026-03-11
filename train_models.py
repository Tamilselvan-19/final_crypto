# ==========================================
# FINAL HYBRID CRYPTO AI TRAINING SYSTEM
# LSTM + GRU + CNN-LSTM + Transformer + Temporal Fusion + XGBoost
# No External API Keys Required
# ==========================================

import yfinance as yf
import pandas as pd
import numpy as np
import math
import joblib
import requests
from datetime import datetime, timedelta

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error, r2_score, f1_score
from xgboost import XGBRegressor

from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    LSTM, GRU, Dense, Dropout,
    Conv1D, MaxPooling1D,
    LayerNormalization,
    MultiHeadAttention,
    Input,
    GlobalAveragePooling1D,
    Attention,
    Concatenate
)
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

# TA imports
from ta.momentum import rsi as ta_rsi, roc as ta_roc
from ta.trend import ema_indicator as ta_ema, macd as ta_macd, cci as ta_cci, adx as ta_adx
from ta.volatility import bollinger_hband as ta_bb_high, bollinger_lband as ta_bb_low, average_true_range as ta_atr

# Config
from config import MODEL_PATHS, MODELS_DIR, WINDOW, EPOCHS, BATCH_SIZE

# ================= FREE SENTIMENT ANALYZER =================

class FreeSentimentAnalyzer:
    """Free crypto sentiment using CoinGecko (no API key required)"""
    
    def __init__(self):
        self.cache = {}
        self.cache_duration = 300  # 5 minutes
    
    def get_coingecko_sentiment(self, coin_id="bitcoin"):
        """Get sentiment from CoinGecko community data (FREE, no key)"""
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
            
            # Get community sentiment data
            sentiment_up = data.get('sentiment_votes_up_percentage', 50)
            sentiment_down = data.get('sentiment_votes_down_percentage', 50)
            market_cap_rank = data.get('market_cap_rank', 100)
            
            # Calculate score (-1 to 1)
            if sentiment_up + sentiment_down > 0:
                score = (sentiment_up - sentiment_down) / 100
            else:
                score = 0
            
            # Boost score if ranking is good (top 10)
            if market_cap_rank <= 10:
                score *= 1.2
            
            result = {
                'score': max(-1, min(1, score)),
                'percent': int((max(-1, min(1, score)) + 1) / 2 * 100),
                'label': self._get_label(score),
                'source': 'CoinGecko Community',
                'rank': market_cap_rank
            }
            
            self.cache[cache_key] = (result, current_time)
            return result
            
        except Exception as e:
            print(f"CoinGecko error: {e}")
            return self._neutral_sentiment()
    
    def _get_label(self, score):
        """Get sentiment label from score"""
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
        """Return neutral sentiment as fallback"""
        return {
            'score': 0,
            'percent': 50,
            'label': 'Neutral ➡️',
            'source': 'Fallback',
            'rank': 0
        }
    
    def get_sentiment(self, symbol="Bitcoin"):
        """Main sentiment getter"""
        coin_map = {
            "BTC-USD": "bitcoin",
            "ETH-USD": "ethereum",
            "SOL-USD": "solana",
            "ADA-USD": "cardano",
            "DOT-USD": "polkadot",
            "XRP-USD": "ripple",
            "LTC-USD": "litecoin",
            "BNB-USD": "binancecoin"
        }
        
        coin_id = coin_map.get(symbol, "bitcoin")
        return self.get_coingecko_sentiment(coin_id)

# Initialize sentiment analyzer
sentiment_analyzer = FreeSentimentAnalyzer()

# ================= DOWNLOAD DATA =================

print("=" * 60)
print("CRYPTO AI TRAINING SYSTEM - NO API KEYS NEEDED")
print("=" * 60)

SYMBOL = "BTC-USD"
print(f"\nDownloading data for {SYMBOL}...")

df = yf.download(SYMBOL, start="2015-01-01")

if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

close = df["Close"].squeeze()

# ================= TECHNICAL INDICATORS =================

print("Calculating technical indicators...")

df["EMA_10"] = ta_ema(close, window=10)
df["EMA_30"] = ta_ema(close, window=30)
df["RSI"] = ta_rsi(close, window=14)
df["MACD"] = ta_macd(close)
df["BB_High"] = ta_bb_high(close)
df["BB_Low"] = ta_bb_low(close)
df["ATR"] = ta_atr(df["High"], df["Low"], close, window=14)
df["Momentum"] = close.diff()
df["ROC"] = ta_roc(close)
df["CCI"] = ta_cci(df["High"], df["Low"], close, window=20)
df["ADX"] = ta_adx(df["High"], df["Low"], close, window=14)

# Get free sentiment
print("Fetching free sentiment data...")
sentiment_data = sentiment_analyzer.get_sentiment("BTC-USD")
print(f"Sentiment: {sentiment_data['label']} ({sentiment_data['percent']}%) from {sentiment_data['source']}")

df['News_Sentiment'] = sentiment_data['score']
df['Tech_Sentiment'] = 0  # Calculated per row in production

df.dropna(inplace=True)

# IMPORTANT: DO NOT CHANGE ORDER
FEATURES = [
    "Open","High","Low","Close","Volume",
    "EMA_10","EMA_30","RSI","MACD",
    "BB_High","BB_Low","ATR",
    "Momentum","ROC","CCI","ADX",
    "News_Sentiment", "Tech_Sentiment"
]

data = df[FEATURES]

# ================= SCALING =================

scaler = MinMaxScaler()
scaled = scaler.fit_transform(data)

X = []
y = []

for i in range(WINDOW, len(scaled)):
    X.append(scaled[i-WINDOW:i])
    y.append(scaled[i, FEATURES.index("Close")])

X = np.array(X)
y = np.array(y)

split = int(len(X) * 0.9)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

print(f"\nTraining samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")
print(f"Features: {X.shape[2]}")

# ================= MODEL DEFINITIONS =================

def build_lstm():
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=(WINDOW, X.shape[2])),
        Dropout(0.3),
        LSTM(64),
        Dropout(0.3),
        Dense(1)
    ])
    model.compile(optimizer=Adam(0.0005), loss="mse")
    return model

def build_gru():
    model = Sequential([
        GRU(128, return_sequences=True, input_shape=(WINDOW, X.shape[2])),
        Dropout(0.3),
        GRU(64),
        Dropout(0.3),
        Dense(1)
    ])
    model.compile(optimizer=Adam(0.0005), loss="mse")
    return model

def build_cnn_lstm():
    model = Sequential([
        Conv1D(64, 3, activation="relu", input_shape=(WINDOW, X.shape[2])),
        MaxPooling1D(2),
        LSTM(100),
        Dropout(0.3),
        Dense(1)
    ])
    model.compile(optimizer=Adam(0.0005), loss="mse")
    return model

def build_transformer():
    inputs = Input(shape=(WINDOW, X.shape[2]))
    attention = MultiHeadAttention(num_heads=4, key_dim=32)(inputs, inputs)
    x = LayerNormalization()(attention + inputs)
    x = Dense(128, activation="relu")(x)
    x = Dense(64, activation="relu")(x)
    x = GlobalAveragePooling1D()(x)
    outputs = Dense(1)(x)
    model = Model(inputs, outputs)
    model.compile(optimizer=Adam(0.0005), loss="mse")
    return model

def build_temporal_fusion():
    inputs = Input(shape=(WINDOW, X.shape[2]))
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

# ================= TRAIN MODELS =================

early = EarlyStopping(patience=10, restore_best_weights=True, verbose=1)

print("\n" + "=" * 60)
print("TRAINING MODELS")
print("=" * 60)

print("\n[1/6] Training LSTM...")
lstm = build_lstm()
lstm.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE,
         validation_data=(X_test, y_test), callbacks=[early], verbose=1)

print("\n[2/6] Training GRU...")
gru = build_gru()
gru.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE,
        validation_data=(X_test, y_test), callbacks=[early], verbose=1)

print("\n[3/6] Training CNN-LSTM...")
cnn = build_cnn_lstm()
cnn.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE,
        validation_data=(X_test, y_test), callbacks=[early], verbose=1)

print("\n[4/6] Training Transformer...")
transformer = build_transformer()
transformer.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE,
                validation_data=(X_test, y_test), callbacks=[early], verbose=1)

print("\n[5/6] Training Temporal Fusion...")
fusion = build_temporal_fusion()
fusion.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE,
           validation_data=(X_test, y_test), callbacks=[early], verbose=1)

# ================= XGBOOST =================

print("\n[6/6] Training XGBoost...")
X_flat = X.reshape(X.shape[0], -1)

xgb = XGBRegressor(
    n_estimators=400,
    max_depth=6,
    learning_rate=0.03,
    random_state=42
)

xgb.fit(X_flat[:split], y_train)

# ================= STACKING WITH SENTIMENT =================

print("\nTraining Meta Model...")

lstm_pred = lstm.predict(X_test, verbose=0).flatten()
gru_pred = gru.predict(X_test, verbose=0).flatten()
cnn_pred = cnn.predict(X_test, verbose=0).flatten()
transformer_pred = transformer.predict(X_test, verbose=0).flatten()
fusion_pred = fusion.predict(X_test, verbose=0).flatten()
xgb_pred = xgb.predict(X_flat[split:])

test_sentiment = np.full(len(X_test), sentiment_data['score'])

meta_X = np.column_stack((
    lstm_pred, gru_pred, cnn_pred,
    transformer_pred, fusion_pred, xgb_pred,
    test_sentiment
))

meta_model = XGBRegressor(
    n_estimators=200,
    learning_rate=0.03,
    max_depth=4,
    random_state=42
)

meta_model.fit(meta_X, y_test)
predictions = meta_model.predict(meta_X)

# ================= EVALUATION =================

rmse = math.sqrt(mean_squared_error(y_test, predictions))
mae = mean_absolute_error(y_test, predictions)
mape = mean_absolute_percentage_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

actual_direction = np.sign(np.diff(y_test))
pred_direction = np.sign(np.diff(predictions))
directional_accuracy = np.mean(actual_direction == pred_direction) if len(actual_direction) > 0 else 0

actual_class = (actual_direction > 0).astype(int)
pred_class = (pred_direction > 0).astype(int)
f1 = f1_score(actual_class, pred_class) if len(actual_class) > 0 else 0

print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)
print(f"RMSE : {rmse:.6f}")
print(f"MAE  : {mae:.6f}")
print(f"MAPE : {mape:.6f} ({mape*100:.2f}%)")
print(f"R2   : {r2:.6f} ({r2*100:.2f}%)")
print(f"Directional Accuracy : {directional_accuracy*100:.2f}%")
print(f"F1 Score : {f1*100:.2f}%")
print("=" * 60)

# ================= SAVE MODELS =================

print("\nSaving models...")

lstm.save(MODEL_PATHS['lstm'])
gru.save(MODEL_PATHS['gru'])
cnn.save(MODEL_PATHS['cnn'])
transformer.save(MODEL_PATHS['transformer'])
fusion.save(MODEL_PATHS['fusion'])

joblib.dump(xgb, MODEL_PATHS['xgb'])
joblib.dump(meta_model, MODEL_PATHS['meta'])
joblib.dump(scaler, MODEL_PATHS['scaler'])

config = {
    'features': FEATURES,
    'window': WINDOW,
    'sentiment_training': sentiment_data['score']
}
joblib.dump(config, MODEL_PATHS['config'])

print("\n" + "=" * 60)
print("ALL MODELS SAVED SUCCESSFULLY")
print("=" * 60)
print(f"\nModels location: {MODELS_DIR}")
print(f"Total models: 6 neural networks + XGBoost + Meta-ensemble")