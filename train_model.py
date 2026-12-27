#!/usr/bin/env python3
"""Train the race winner model on 2021-2024 and test it on the seasons after that.

Usage: python train_model.py
"""
import json
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

BACKEND = Path(__file__).resolve().parent / "backend"
sys.path.insert(0, str(BACKEND))

from services.race_history import FEATURE_NAMES, load_features  # noqa: E402

LAST_TRAINING_SEASON = 2024
MODEL_PATH = BACKEND / "model" / "lgbm_model.pkl"
METRICS_PATH = BACKEND / "model" / "metrics.json"


def new_model() -> lgb.LGBMClassifier:
    # Small trees suit about 90 races. The constraints state what is known about each feature:
    # for example, starting further back can never raise the predicted chance of winning.
    return lgb.LGBMClassifier(
        objective="binary",
        n_estimators=150,
        learning_rate=0.05,
        num_leaves=5,
        min_child_samples=30,
        monotone_constraints=[-1, -1, 1, 1, -1],
        random_state=42,
        verbose=-1,
    )


def evaluate(races: pd.DataFrame, scores: np.ndarray) -> dict:
    df = races.assign(score=scores)
    by_race = df.groupby(["season", "round"])["score"]
    df["chance"] = df["score"] / by_race.transform("sum")
    df["rank"] = by_race.rank(ascending=False, method="first")
    n_races = by_race.ngroups
    winners = df[df["finish_position"] == 1]
    podium_hits = ((df["rank"] <= 3) & (df["finish_position"] <= 3)).sum()
    return {
        "races": n_races,
        "winner_correct": int((winners["rank"] == 1).sum()),
        "winner_accuracy": round(float((winners["rank"] == 1).mean()), 3),
        "winner_in_top_3": round(float((winners["rank"] <= 3).mean()), 3),
        "podium_places_correct": round(float(podium_hits / (3 * n_races)), 3),
        "log_loss": round(float(-np.log(winners["chance"]).mean()), 3),
    }


def main():
    data = load_features()
    train = data[data["season"] <= LAST_TRAINING_SEASON]
    test = data[data["season"] > LAST_TRAINING_SEASON]

    model = new_model()
    model.fit(train[FEATURE_NAMES], train["finish_position"] == 1)

    metrics = {"trained_on": f"{train['season'].min()}-{LAST_TRAINING_SEASON}", "model": {}, "pole_position_baseline": {}}
    for label, races in [*((str(s), g) for s, g in test.groupby("season")), ("all_test_races", test)]:
        metrics["model"][label] = evaluate(races, model.predict_proba(races[FEATURE_NAMES])[:, 1])
        baseline = evaluate(races, 1 / races["grid_position"].to_numpy(dtype=float))
        baseline.pop("log_loss")  # the baseline ranks drivers but gives no probabilities
        metrics["pole_position_baseline"][label] = baseline

    importance = model.booster_.feature_importance("gain")
    metrics["feature_importance"] = {
        name: round(float(gain / importance.sum()), 3) for name, gain in zip(FEATURE_NAMES, importance)
    }

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(
        {"model": model, "feature_names": FEATURE_NAMES, "last_training_season": LAST_TRAINING_SEASON}, MODEL_PATH
    )
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
