from fastapi import FastAPI, BackgroundTasks
from pydantic import BaseModel
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from model import load_model, predict, train_model
from scraper import fetch_single_player, fetch_all_data
from features import generate_features, add_churn_label, get_feature_columns, prepare_training_data

app = FastAPI(
    title="Chess.com Churn Predictor API",
    description="Predicts whether a Chess.com player will churn (stop playing) based on their game history and behavior.",
    version="1.0.0",
)

try:
    model = load_model()
except FileNotFoundError:
    model = None

METRICS_PATH = os.path.join(os.path.dirname(__file__), "metrics.json")


def load_metrics() -> dict:
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            return json.load(f)
    return {"running": False, "last_result": None}


def save_metrics(data: dict):
    with open(METRICS_PATH, "w") as f:
        json.dump(data, f, indent=2)


retrain_status = load_metrics()


class PlayerFeatures(BaseModel):
    games_per_month: float
    account_age_days: int
    win_rate: float
    draw_rate: float
    rating_trend: float
    total_games_played: int
    total_wins: int
    follower_count: int
    highest_rating: int
    plays_multiple_formats: int
    is_streamer: int


class PredictionResponse(BaseModel):
    churned: bool
    churn_probability: float
    username: str | None = None
    player_data: dict | None = None


class ErrorResponse(BaseModel):
    error: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class FeaturesResponse(BaseModel):
    features: list[str]


class PlayerFeaturesResponse(BaseModel):
    username: str
    features: dict


class RetrainResponse(BaseModel):
    message: str | None = None
    error: str | None = None


class RetrainStatusResponse(BaseModel):
    running: bool
    last_result: dict | None = None


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    tags=["System"],
)
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.get(
    "/features",
    response_model=FeaturesResponse,
    summary="List feature names",
    description="Returns the 13 feature names the model expects as input.",
    tags=["Features"],
)
def features():
    return {
        "features": [
            "games_per_month",
            "account_age_days",
            "win_rate",
            "draw_rate",
            "rating_trend",
            "total_games_played",
            "total_wins",
            "follower_count",
            "highest_rating",
            "plays_multiple_formats",
            "is_streamer",
        ]
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Predict churn from raw features",
    description="Accepts a JSON body with all 13 player features and returns a churn prediction.",
    response_model_exclude_defaults=True,
    tags=["Prediction"],
)
def predict_churn(player: PlayerFeatures):
    if model is None:
        return {"error": "Model not loaded. Train the model first."}
    result = predict(model, player.model_dump())
    return result


@app.get(
    "/predict/{username}",
    response_model=PredictionResponse,
    summary="Predict churn by username",
    description="Fetches live data from Chess.com for the given username, generates features, and returns a churn prediction.",
    response_model_exclude_defaults=True,
    tags=["Prediction"],
)
def predict_by_username(username: str):
    if model is None:
        return {"error": "Model not loaded. Train the model first."}

    player_data = fetch_single_player(username)
    if not player_data:
        return {"error": f"Player '{username}' not found or has no games."}

    import pandas as pd
    df = pd.DataFrame([player_data])
    df = add_churn_label(df, threshold_days=30)
    features_df = generate_features(df)

    feature_cols = get_feature_columns()
    features_dict = features_df[feature_cols].iloc[0].to_dict()

    result = predict(model, features_dict)
    result["username"] = username
    result["player_data"] = {
        "total_games": player_data.get("total_games", 0),
        "wins": player_data.get("wins", 0),
        "losses": player_data.get("losses", 0),
        "draws": player_data.get("draws", 0),
        "followers": player_data.get("followers", 0),
    }

    return result


@app.get(
    "/player/{username}/features",
    response_model=PlayerFeaturesResponse,
    summary="Get player features",
    description="Fetches live data from Chess.com and returns the 13 computed features for the given username.",
    tags=["Player"],
)
def player_features(username: str):
    player_data = fetch_single_player(username)
    if not player_data:
        return {"error": f"Player '{username}' not found or has no games."}

    import pandas as pd
    df = pd.DataFrame([player_data])
    df = add_churn_label(df, threshold_days=30)
    features_df = generate_features(df)

    feature_cols = get_feature_columns()
    features_dict = features_df[feature_cols].iloc[0].to_dict()

    return {"username": username, "features": {k: v for k, v in features_dict.items() if k not in ("days_since_last_game", "has_played_recently", "churned")}}


def run_retrain():
    global model, retrain_status
    try:
        retrain_status["running"] = True
        retrain_status["last_result"] = None
        save_metrics(retrain_status)

        df = fetch_all_data(max_players=500)
        df = add_churn_label(df, threshold_days=30)
        features_df = generate_features(df)
        X, y = prepare_training_data(features_df)

        metrics = train_model(X, y)
        model = load_model()

        retrain_status["last_result"] = {"status": "success", "metrics": metrics}
    except Exception as e:
        retrain_status["last_result"] = {"status": "error", "error": str(e)}
    finally:
        retrain_status["running"] = False
        save_metrics(retrain_status)


@app.post(
    "/retrain",
    response_model=RetrainResponse,
    summary="Retrain the model",
    description="Triggers model retraining in the background: scrapes fresh data from Chess.com, engineers features, and trains a new Random Forest. Takes several minutes.",
    tags=["Training"],
)
def retrain(background_tasks: BackgroundTasks):
    if retrain_status["running"]:
        return {"error": "Retraining already in progress."}
    background_tasks.add_task(run_retrain)
    return {"message": "Retraining started in background."}


@app.get(
    "/retrain/status",
    response_model=RetrainStatusResponse,
    summary="Check retraining status",
    description="Returns whether a retraining job is currently running and the metrics from the last completed training.",
    tags=["Training"],
)
def retrain_status_endpoint():
    return retrain_status
