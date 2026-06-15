import pandas as pd
import numpy as np
from datetime import datetime, timezone


def load_raw_data(path: str = "data/raw/players_data.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ["joined", "last_online", "last_game_date"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce", utc=True)
    return df


def add_churn_label(df: pd.DataFrame, threshold_days: int = 30) -> pd.DataFrame:
    now = datetime.now(timezone.utc)
    df["last_game_date"] = pd.to_datetime(df["last_game_date"], errors="coerce")
    if df["last_game_date"].dt.tz is None:
        df["last_game_date"] = df["last_game_date"].dt.tz_localize("UTC")
    df["days_since_last_game"] = (now - df["last_game_date"]).dt.days
    df["churned"] = (df["days_since_last_game"] > threshold_days).astype(int)
    return df


def generate_features(df: pd.DataFrame) -> pd.DataFrame:
    features = pd.DataFrame()

    features["username"] = df["username"]

    features["days_since_last_game"] = df["days_since_last_game"]
    features["games_per_month"] = df["total_games"] / (df["num_archives"] + 1)
    features["account_age_days"] = df["account_age_days"]

    features["win_rate"] = df["wins"] / (df["total_games"] + 1)
    features["rating_trend"] = df["current_rating_blitz"] - df["best_rating_blitz"]

    features["total_games_played"] = df["total_games"]
    features["total_wins"] = df["wins"]
    features["follower_count"] = df["followers"]

    features["draw_rate"] = df["draws"] / (df["total_games"] + 1)
    features["highest_rating"] = df["highest_rating"]
    features["plays_multiple_formats"] = (df["num_formats"] > 1).astype(int)

    features["has_played_recently"] = (df["days_since_last_game"] <= 14).astype(int)
    features["is_streamer"] = df["is_streamer"].astype(int)

    features["churned"] = df["churned"]

    return features


def get_feature_columns() -> list[str]:
    return [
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


def prepare_training_data(df: pd.DataFrame):
    feature_cols = get_feature_columns()
    X = df[feature_cols].copy()
    y = df["churned"].copy()

    X = X.fillna(0)
    X = X.replace([np.inf, -np.inf], 0)

    return X, y


if __name__ == "__main__":
    df = load_raw_data()
    df = add_churn_label(df)
    features = generate_features(df)
    print(f"Generated {len(get_feature_columns())} features for {len(features)} players")
    print(f"Churn distribution:\n{features['churned'].value_counts()}")
    features.to_csv("data/raw/features.csv", index=False)
