# ==========================================
# CONFIGURATION - NO EXTERNAL API KEYS NEEDED
# Uses free sources: CoinGecko, Reddit, Technicals
# ==========================================

import os
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
BLOCKCHAIN_DIR = BASE_DIR / "blockchain"

# Create directories if they don't exist
MODELS_DIR.mkdir(exist_ok=True)
BLOCKCHAIN_DIR.mkdir(exist_ok=True)

# No API keys required - using free public sources
NEWS_API_KEY = None

# Model file paths
MODEL_PATHS = {
    'lstm': MODELS_DIR / "model_lstm.keras",
    'gru': MODELS_DIR / "model_gru.keras",
    'cnn': MODELS_DIR / "model_cnn_lstm.keras",
    'transformer': MODELS_DIR / "model_transformer.keras",
    'fusion': MODELS_DIR / "model_temporal_fusion.keras",
    'xgb': MODELS_DIR / "xgb_model.pkl",
    'meta': MODELS_DIR / "meta_model.pkl",
    'scaler': MODELS_DIR / "scaler.save",
    'config': MODELS_DIR / "model_config.pkl",
    'metrics': MODELS_DIR / "metrics.json"
}

BLOCKCHAIN_FILE = BLOCKCHAIN_DIR / "prediction_chain.json"

# Training configuration
WINDOW = 90
EPOCHS = 12          # Default epochs used by the dashboard "Train" button
MAX_EPOCHS = 50      # Upper bound accepted from the dashboard/API
BATCH_SIZE = 32
