import os
import numpy as np
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")


def train_model(X: pd.DataFrame, y: pd.Series) -> dict:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    rf = RandomForestClassifier(
        n_estimators=100, max_depth=10, random_state=42, class_weight="balanced"
    )
    rf.fit(X_train, y_train)

    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:, 1]

    cv_scores = cross_val_score(rf, X, y, cv=5, scoring="f1")

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "cv_f1_mean": round(cv_scores.mean(), 4),
        "cv_f1_std": round(cv_scores.std(), 4),
        "feature_importance": dict(zip(X.columns, rf.feature_importances_)),
    }

    joblib.dump(rf, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    print(f"Accuracy:  {metrics['accuracy']}")
    print(f"Precision: {metrics['precision']}")
    print(f"Recall:    {metrics['recall']}")
    print(f"F1:        {metrics['f1']}")
    print(f"CV F1:     {metrics['cv_f1_mean']} +/- {metrics['cv_f1_std']}")

    return metrics


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run training first.")
    return joblib.load(MODEL_PATH)


def predict(model, features: dict) -> dict:
    feature_cols = [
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
    X = np.array([[features.get(col, 0) for col in feature_cols]])
    pred = model.predict(X)[0]
    prob = model.predict_proba(X)[0][1]
    return {"churned": bool(pred), "churn_probability": round(float(prob), 3)}
