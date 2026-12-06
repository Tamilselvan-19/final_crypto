# 🚀 A Novel AI based Approach for Cryptocurrency Price Forecasting
**Live:** https://cryptocurrency-price-forecasting-final.onrender.com/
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

- Python 3.10+ (tested on **Python 3.13** with **TensorFlow 2.20**)
- pip

### 1. Clone the repository

```bash
git clone https://github.com/Tamilselvan-19/Cryptocurrency_price_forecasting_final.git
cd Cryptocurrency_price_forecasting_final
```

### 2. Install dependencies

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

> **Windows note:** TensorFlow contains very long paths. If `pip install` fails
> with an `OSError` mentioning Windows Long Path support, create the virtual
> environment at a short path instead (for example
> `py -3.13 -m venv C:\crypto-venv`) or enable long-path support in Windows.

<details>
<summary>Core dependencies</summary>

```
flask
yfinance
pandas
numpy
tensorflow>=2.20
xgboost
scikit-learn
joblib
ta
requests
waitress
```

</details>

### 3. Train the models

> ⚠️ This step downloads BTC-USD history and trains 5 neural networks + XGBoost + a meta-learner. Allow 10–30 minutes on a CPU.

```bash
python train_models.py --epochs 12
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
├── model_config.pkl
├── metrics.json          # Held-out test metrics shown in the dashboard
└── training.log          # Output of the most recent training run
```

### 4. Run the web app

Development server:

```bash
python app.py
```

Production-style server (Waitress):

```bash
python serve.py
```

Open your browser at **[http://localhost:5000](http://localhost:5000)**

---

## 🧠 Train From the Dashboard

The dashboard has a **🚀 Train Models** button. Click it to retrain the whole
ensemble with fresh data, without touching the terminal:

1. Pick the number of epochs (default `12`, max `50`).
2. Click **Train Models**. The Flask app launches `train_models.py` in a
   separate process, so the web server stays responsive.
3. Watch live progress, the current stage/model, and the full training log in
   the panel.
4. On success, the new weights are **hot-reloaded** into the running app and
   the held-out test metrics (R², MAPE, MAE, RMSE, directional accuracy, F1)
   appear above the log.
5. A page reload reconnects to a training run that is already in progress.

> The models are evaluated on a chronological **80 / 10 / 10** train / meta /
> test split. The meta-learner is trained on out-of-sample base predictions,
> and the reported metrics come from the untouched final 10%. After evaluation,
> the meta-learner is **refit on the most recent out-of-sample windows** for
> deployment (reported metrics remain from the pre-refit evaluation).

### Fast meta-only refresh

When new candles arrive, you can refresh just the meta-learner without
retraining the five neural networks:

```bash
python train_models.py --refit-meta-only
```

---

## 🖥️ Web Interface

Enter the symbol the models were trained on (`BTC-USD` in the shipped build) and the number of forecast days (1–30). Bare tickers are expanded automatically, so `BTC` and `BTCUSD` both become `BTC-USD`. The dashboard refuses other symbols with a clear error, because a model trained on one coin produces meaningless prices for another. The dashboard displays:

- Current price vs. predicted price
- 60-day historical price chart with prediction overlay
- Multi-day future price forecast
- CoinGecko + Reddit sentiment scores
- Technical sentiment breakdown (RSI, MACD, EMA trend)
- Individual model predictions from all 6 base models

The **🧠 Model Training** panel below the prediction form lets you retrain the
ensemble on demand and watch the output live.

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
curl "http://localhost:5000/api/predict/BTC-USD?days=14"
```

Requesting a symbol other than the trained one (currently `BTC-USD`) returns
`400` with an explanatory message. To serve another coin, retrain and restart:

```bash
python train_models.py --symbol ETH-USD --epochs 12
python serve.py
```

**Response fields:**
```json
{
  "symbol": "BTC-USD",
  "current_price": 46674.12,
  "predicted_price": 49167.88,
  "future_prices": [49200.0, 49350.5, "..."],
  "news_sentiment": { "score": 0.18, "label": "Bullish 📈", "percent": 59 },
  "technical_sentiment": { "score": 0.22, "label": "Bullish 📈" },
  "combined_sentiment": { "score": 0.20, "percent": 60 },
  "individual_predictions": {
    "lstm": 49015.0, "gru": 48850.5, "cnn": 49330.2,
    "transformer": 48798.7, "fusion": 49225.1, "xgb": 48690.3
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

### `POST /api/train`

Starts a background training run (BTC-USD) and returns immediately.

```bash
curl -X POST "http://localhost:5000/api/train" \
  -H "Content-Type: application/json" \
  -d '{"epochs": 12}'
```

Returns `202 Accepted` with `{"status": "started", "epochs": 12}`.
Returns `409 Conflict` if a run is already in progress, and `400` if
`epochs` is outside `1–50`.

---

### `GET /api/train/status`

Live training state used by the dashboard.

```bash
curl "http://localhost:5000/api/train/status"
```

**Response fields:**

```json
{
  "status": "running",
  "progress": 47.5,
  "stage": "CNN-LSTM",
  "message": "CNN-LSTM epoch 4/12",
  "epochs": 12,
  "started_at": "2026-12-06T10:00:00",
  "finished_at": null,
  "error": null,
  "metrics": null,
  "logs": ["...", "..."],
  "log_count": 132,
  "models_loaded": true
}
```

When `status` becomes `success`, `metrics` contains the held-out test results
(R², MAPE, MAE, RMSE, directional accuracy, F1, duration, sample counts).

---

### `GET /api/health`

Readiness probe for deployment platforms.

```bash
curl "http://localhost:5000/api/health"
```

```json
{"status": "ok", "models_loaded": true, "training": "idle", "chain_valid": true}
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
├── app.py                  # Flask app, routes, prediction pipeline, training API
├── train_models.py         # Full training script for all models
├── serve.py                # Waitress production entry point
├── blockchain.py           # SHA-256 prediction blockchain
├── config.py               # Paths, hyperparameters, feature list
├── templates/
│   └── index.html          # Frontend dashboard (predict + Train button + live log)
├── models/                 # Saved model files (auto-generated after training)
├── blockchain/             # Prediction chain JSON (auto-generated)
├── Dockerfile              # Container deployment
├── Procfile                # Render / Railway / Heroku process definition
└── requirements.txt
```

---

## 🎯 Supported Cryptocurrencies

The shipped models are trained on **BTC-USD only**. A model learns the price
scale and dynamics of the coin it was trained on, so the dashboard and
`/api/predict` reject other symbols instead of returning a misleading price.

To forecast a different coin, retrain with the CLI (the dashboard Train button
always retrains BTC-USD):

```bash
python train_models.py --symbol ETH-USD --epochs 12
```

Then restart the app (`python serve.py`); it picks up the symbol stored in
`models/model_config.pkl`. The table below lists the sentiment mappings used for
each supported ticker:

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

Any `yfinance`-supported ticker (e.g. `DOGE-USD`, `MATIC-USD`) can also be
trained; sentiment will fall back to Bitcoin data.

---

## ⚙️ Configuration

Edit `config.py` to adjust training behaviour:

```python
WINDOW     = 90   # Lookback window (days) for sequence input
EPOCHS     = 12   # Default epochs for the dashboard Train button
MAX_EPOCHS = 50   # Upper bound accepted by the UI / API
BATCH_SIZE = 32   # Mini-batch size
```

> 💡 The dashboard lets you override epochs per run (1–50). Early stopping with
> `patience=4` stops a model when validation loss stops improving.

---

## 📊 Model Evaluation Metrics

After training, the console and the dashboard show metrics from the untouched
held-out test split:

| Metric | Description |
|---|---|
| **RMSE** | Root Mean Squared Error in USD |
| **MAE** | Mean Absolute Error in USD |
| **MAPE** | Mean Absolute Percentage Error |
| **R²** | Coefficient of determination |
| **Directional Accuracy** | % of correctly predicted up/down moves |
| **F1 Score** | Balance of precision/recall on direction classification |

---

## 🚀 Deployment

### Local production server

```bash
python serve.py
```

This uses [Waitress](https://docs.pylonsproject.org/projects/waitress/) and
respects `HOST`, `PORT`, and `WEB_THREADS` environment variables.

### Docker

```bash
docker build -t crypto-forecaster .
docker run -p 5000:5000 -v "$PWD/models:/app/models" crypto-forecaster
```

Mounting `models/` keeps trained weights (and models produced by the dashboard
Train button) across container restarts.

### Render / Railway / Heroku

The included `Procfile` runs `python serve.py`. Set the start command to that
if the platform does not read Procfiles automatically. TensorFlow needs at
least ~1 GB of RAM, so choose a plan that provides it.

> ⚠️ Deployment filesystems are often ephemeral. Train once from the dashboard,
> then either mount a persistent volume for `models/` or bake trained models
> into the image.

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

## 👤 Author

**Tamilselvan** — [@Tamilselvan-19](https://github.com/Tamilselvan-19)

---

<div align="center">
  <sub>Built with ❤️ using TensorFlow · XGBoost · Flask · CoinGecko · yfinance</sub>
</div>
