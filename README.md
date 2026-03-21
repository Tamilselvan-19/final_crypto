# 🚀 A Novel AI based Approach for Cryptocurrency Price Forecasting

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-2.x-000000?style=for-the-badge&logo=flask&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Ensemble-189AB4?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
![API Keys](https://img.shields.io/badge/API%20Keys-None%20Required-brightgreen?style=for-the-badge)

**A production-grade cryptocurrency price prediction system powered by a 7-model ensemble (LSTM · GRU · CNN-LSTM · Transformer · Temporal Fusion · XGBoost · Meta-Learner), free sentiment analysis, and an immutable blockchain prediction ledger.**

[Features](#-features) · [Architecture](#-model-architecture) · [Quick Start](#-quick-start) · [API Reference](#-api-reference) · [Blockchain](#-blockchain-ledger)

</div>

---

## 📌 Overview

CryptoSage AI is a no-API-key-required system that predicts short-term cryptocurrency prices by combining:

- **Deep Learning ensemble** — 5 neural network architectures trained on multi-year OHLCV data
- **Gradient Boosting** — XGBoost as a fast, tree-based complementary model
- **Stacked Meta-Learner** — A second XGBoost that learns to weight all 6 base models + sentiment
- **Free Sentiment Fusion** — CoinGecko community votes + Reddit keyword scoring
- **Enhanced Technical Sentiment** — RSI, MACD, EMA alignment, 20-day price position
- **Blockchain Ledger** — Every prediction is cryptographically logged in a local SHA-256 chain

The system requires **zero paid API keys** and runs entirely on publicly available free data.

---

## ✨ Features

| Feature | Details |
|---|---|
| 🧠 **7-Model Ensemble** | LSTM, GRU, CNN-LSTM, Transformer, Temporal Fusion, XGBoost, Meta-Learner |
| 📊 **18 Input Features** | OHLCV + EMA, RSI, MACD, Bollinger Bands, ATR, Momentum, ROC, CCI, ADX + Sentiment |
| 💬 **Free Sentiment Analysis** | CoinGecko community data + Reddit hot posts (no API key needed) |
| 📈 **Technical Sentiment** | Multi-timeframe RSI, MACD histogram, EMA trend alignment |
| ⛓️ **Blockchain Audit Trail** | Immutable SHA-256 linked prediction history |
| 🔮 **Multi-Day Forecasting** | 1–30 day future price projections with sentiment-biased simulation |
| 🌐 **REST API** | JSON endpoints for predictions, blockchain stats, and per-symbol history |
| 🖥️ **Web Dashboard** | Flask-rendered UI with real-time charts |
| ⚡ **5-Minute Caching** | Sentiment sources are cached to avoid rate limits |

---

## 🏗️ Model Architecture

```
Raw Data (yfinance: 5 years OHLCV)
         │
         ▼
Technical Indicators (ta library)
EMA-10, EMA-30, RSI, MACD, BB High/Low, ATR, Momentum, ROC, CCI, ADX
         │
         ▼
Free Sentiment Sources
 ├─ CoinGecko Community Votes (weighted 60%)
 └─ Reddit Hot Posts Keyword Scoring (weighted 40%)
         │
         ▼
18-Feature DataFrame  →  MinMaxScaler  →  90-Step Sliding Windows
         │
         ├──► LSTM (128 → 64 → Dense)
         ├──► GRU  (128 → 64 → Dense)
         ├──► CNN-LSTM (Conv1D → MaxPool → LSTM → Dense)
         ├──► Transformer (MultiHeadAttention × 4 heads → LayerNorm → Dense)
         ├──► Temporal Fusion (LSTM + GRU + Attention → Dense)
         └──► XGBoost (flattened window features)
                        │
                        ▼
           Meta-Learner (XGBoost)
       [6 base predictions + combined sentiment]
                        │
                        ▼
              Final Predicted Price
                        │
                        ▼
          Blockchain Prediction Log (SHA-256)
```

---

## ⚡ Quick Start

### Prerequisites

- Python 3.9+
- pip

### 1. Clone the repository

```bash
git clone https://github.com/Tamilselvan-19/final_crypto.git
cd final_crypto
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

<details>
<summary>Core dependencies</summary>

```
flask
yfinance
pandas
numpy
tensorflow>=2.10
xgboost
scikit-learn
joblib
ta
requests
```

</details>

### 3. Train the models

> ⚠️ This step downloads ~5 years of BTC-USD data and trains 6 models. Allow 10–30 minutes depending on your hardware.

```bash
python train_models.py
```

Trained models are saved to `models/`:

```
models/
├── model_lstm.keras
├── model_gru.keras
├── model_cnn_lstm.keras
├── model_transformer.keras
├── model_temporal_fusion.keras
├── xgb_model.pkl
├── meta_model.pkl
├── scaler.save
└── model_config.pkl
```

### 4. Run the web app

```bash
python app.py
```

Open your browser at **[http://localhost:5000](http://localhost:5000)**

---

## 🖥️ Web Interface

Enter a crypto symbol (e.g. `BTC-USD`, `ETH-USD`, `SOL-USD`) and the number of forecast days (1–30). The dashboard displays:

- Current price vs. predicted price
- 60-day historical price chart with prediction overlay
- Multi-day future price forecast
- CoinGecko + Reddit sentiment scores
- Technical sentiment breakdown (RSI, MACD, EMA trend)
- Individual model predictions from all 6 base models

---

## 🌐 API Reference

All endpoints return JSON.

### `GET /api/predict/<symbol>`

Run a prediction for a given symbol.

| Parameter | Type | Description |
|---|---|---|
| `symbol` | path | Ticker symbol, e.g. `BTC-USD` |
| `days` | query | Forecast horizon (default: `7`, max: `30`) |

**Example:**
```bash
curl "http://localhost:5000/api/predict/ETH-USD?days=14"
```

**Response fields:**
```json
{
  "symbol": "ETH-USD",
  "current_price": 3450.12,
  "predicted_price": 3521.88,
  "future_prices": [3480.0, 3495.1, "..."],
  "news_sentiment": { "score": 0.18, "label": "Bullish 📈", "percent": 59 },
  "technical_sentiment": { "score": 0.22, "label": "Bullish 📈" },
  "combined_sentiment": { "score": 0.20, "percent": 60 },
  "individual_predictions": {
    "lstm": 3515.0, "gru": 3510.5, "cnn": 3530.2,
    "transformer": 3498.7, "fusion": 3525.1, "xgb": 3490.3
  }
}
```

---

### `GET /api/blockchain`

Returns global blockchain stats and the 5 most recent BTC-USD predictions.

```bash
curl "http://localhost:5000/api/blockchain"
```

---

### `GET /api/blockchain/<symbol>`

Returns the 10 most recent predictions for a specific symbol.

```bash
curl "http://localhost:5000/api/blockchain/SOL-USD"
```

---

## ⛓️ Blockchain Ledger

Every prediction is stored as a block in a local SHA-256 linked blockchain (`blockchain/prediction_chain.json`). Each block contains:

- Symbol, current price, individual model predictions
- News + technical sentiment scores and labels
- Final ensemble prediction and expected % change
- ISO timestamp and cryptographic hash linking to the previous block

The chain can be verified at any time:

```python
from blockchain import PredictionBlockchain
bc = PredictionBlockchain()
valid, message = bc.verify_chain()
print(message)  # "Chain valid"
```

---

## 📁 Project Structure

```
final_crypto/
├── app.py                  # Flask app, routes, prediction pipeline
├── train_models.py         # Full training script for all 6 models
├── blockchain.py           # SHA-256 prediction blockchain
├── config.py               # Paths, hyperparameters, feature list
├── templates/
│   └── index.html          # Frontend dashboard
├── models/                 # Saved model files (auto-generated after training)
├── blockchain/             # Prediction chain JSON (auto-generated)
└── requirements.txt
```

---

## 🎯 Supported Cryptocurrencies

| Symbol | CoinGecko ID | Reddit Subreddit |
|---|---|---|
| `BTC-USD` | bitcoin | r/bitcoin |
| `ETH-USD` | ethereum | r/ethereum |
| `SOL-USD` | solana | r/solana |
| `ADA-USD` | cardano | r/cardano |
| `XRP-USD` | ripple | r/ripple |
| `BNB-USD` | binancecoin | r/binance |
| `LTC-USD` | litecoin | r/litecoin |
| `DOT-USD` | polkadot | r/polkadot |

Any `yfinance`-supported ticker (e.g. `DOGE-USD`, `MATIC-USD`) can also be used; sentiment will fall back to Bitcoin data.

---

## ⚙️ Configuration

Edit `config.py` to adjust training behaviour:

```python
WINDOW     = 90   # Lookback window (days) for sequence input
EPOCHS     = 1    # Training epochs (increase for better accuracy)
BATCH_SIZE = 32   # Mini-batch size
```

> 💡 Setting `EPOCHS = 50` with early stopping (`patience=10`) typically yields the best results.

---

## 📊 Model Evaluation Metrics

After training, the console outputs:

| Metric | Description |
|---|---|
| **RMSE** | Root Mean Squared Error (scaled) |
| **MAE** | Mean Absolute Error |
| **MAPE** | Mean Absolute Percentage Error |
| **R²** | Coefficient of determination |
| **Directional Accuracy** | % of correctly predicted up/down moves |
| **F1 Score** | Balance of precision/recall on direction classification |

---

## ⚠️ Disclaimer

> This project is for **educational and research purposes only**. Cryptocurrency markets are highly volatile and unpredictable. **Do not use these predictions as financial advice or to make real trading decisions.** Past model performance does not guarantee future results.

---

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m 'Add your feature'`
4. Push and open a Pull Request

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Tamilselvan** — [@Tamilselvan-19](https://github.com/Tamilselvan-19)

---

<div align="center">
  <sub>Built with ❤️ using TensorFlow · XGBoost · Flask · CoinGecko · yfinance</sub>
</div>
