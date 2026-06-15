# Chess.com Churn Predictor

A machine learning application that predicts whether a Chess.com player will churn (stop playing) based on their game history and behavioral patterns.

## Overview

This project uses a **Random Forest Classifier** trained on Chess.com player data to identify players at risk of churning. It scrapes live data from the Chess.com API, engineers behavioral features, and provides predictions via a REST API built with FastAPI.

## Features

- **Live Data Scraping**: Fetches player profiles, stats, and game archives from Chess.com
- **Feature Engineering**: Computes 11 behavioral features including:
  - Games per month
  - Win/draw rates
  - Rating trends
  - Account age
  - Follower count
  - Multi-format play
  - Streamer status
- **ML Model**: Random Forest with class balancing for imbalanced churn data
- **REST API**: FastAPI endpoints for predictions, feature inspection, and model retraining
- **Docker Support**: Containerized deployment with Docker Compose

## Project Structure

```
churn-predictor/
├── app/
│   ├── main.py          # FastAPI application & endpoints
│   ├── model.py         # Model training, loading, prediction
│   ├── features.py      # Feature engineering pipeline
│   ├── scraper.py       # Chess.com API scraper
│   └── model.pkl        # Trained model artifact
├── notebooks/
│   └── eda_and_selection.ipynb  # Exploratory analysis
├── data/
│   └── raw/
│       ├── players_data.csv
│       └── checkpoint.csv
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .gitignore
```

## Installation

### Local Setup

```bash
# Clone the repository
git clone <repository-url>
cd churn-predictor

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

### Docker Setup

```bash
docker-compose up --build
```

## Usage

### 1. Scrape Training Data

```bash
python app/scraper.py
```

This fetches data from Chess.com clubs and top players (up to 500 players).

### 2. Train the Model

```python
from app.features import load_raw_data, add_churn_label, generate_features, prepare_training_data
from app.model import train_model

df = load_raw_data()
df = add_churn_label(df, threshold_days=30)
features = generate_features(df)
X, y = prepare_training_data(features)
metrics = train_model(X, y)
print(metrics)
```

### 3. Run the API

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check |
| `GET` | `/features` | List feature names |
| `POST` | `/predict` | Predict from raw features |
| `GET` | `/predict/{username}` | Predict by Chess.com username |
| `GET` | `/player/{username}/features` | Get computed features for a player |
| `POST` | `/retrain` | Trigger background model retraining |
| `GET` | `/retrain/status` | Check retraining status |

### Example: Predict by Username

```bash
curl http://localhost:8000/predict/hikaru
```

Response:
```json
{
  "churned": false,
  "churn_probability": 0.12,
  "username": "hikaru",
  "player_data": {
    "total_games": 15000,
    "wins": 9500,
    "losses": 4800,
    "draws": 700,
    "followers": 500000
  }
}
```

### Example: Predict with Raw Features

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "games_per_month": 45.0,
    "account_age_days": 365,
    "win_rate": 0.62,
    "draw_rate": 0.08,
    "rating_trend": -150,
    "total_games_played": 540,
    "total_wins": 335,
    "follower_count": 12,
    "highest_rating": 1850,
    "plays_multiple_formats": 1,
    "is_streamer": 0
  }'
```

## Model Details

- **Algorithm**: Random Forest Classifier (100 trees, max_depth=10)
- **Class Balancing**: `class_weight="balanced"` to handle imbalanced churn labels
- **Validation**: 5-fold cross-validation with F1 scoring
- **Churn Definition**: No games played in the last 30 days

### Key Metrics

| Metric | Description |
|--------|-------------|
| Accuracy | Overall prediction accuracy |
| Precision | True churn / (True churn + False churn) |
| Recall | True churn / (True churn + Missed churn) |
| F1 Score | Harmonic mean of precision and recall |
| CV F1 Mean | Cross-validation F1 average |

## Retraining

Trigger a background retraining job that scrapes fresh data and trains a new model:

```bash
# Start retraining
curl -X POST http://localhost:8000/retrain

# Check status
curl http://localhost:8000/retrain/status
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| - | - | No required env vars; Chess.com API is public |

## License

Academic project - UPTP 5th Semester Data Science Final Project
