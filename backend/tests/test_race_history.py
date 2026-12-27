import pandas as pd

from models.predictor import RacePredictor
from services.race_history import FEATURE_NAMES, add_features, race_features, season_races


def _results(rows):
    columns = ["season", "round", "driver", "team", "grid", "qualifying_time", "finish_position", "points"]
    return pd.DataFrame(rows, columns=columns)


def test_features_only_use_earlier_races():
    before = _results([
        (2030, 1, "A", "X", 1, 80.0, 1, 25), (2030, 1, "B", "Y", 2, 80.8, 2, 18),
        (2030, 2, "A", "X", 1, 80.0, 1, 25), (2030, 2, "B", "Y", 0, 80.8, 2, 18),
    ])
    after = before.copy()
    after.loc[after["round"] == 2, ["finish_position", "points"]] = [[2, 18], [1, 25]]  # a different race 2 result
    second = add_features(before).query("round == 2")
    pd.testing.assert_frame_equal(second[FEATURE_NAMES], add_features(after).query("round == 2")[FEATURE_NAMES])
    assert second["driver_points_share"].round(2).tolist() == [1.0, 0.72]
    assert second["grid_position"].tolist() == [1, 2]  # pit lane start counts as last


def test_2025_schedule_order():
    names = [race["name"] for race in season_races(2025)]
    assert names[:4] == ["Australian Grand Prix", "Chinese Grand Prix", "Japanese Grand Prix", "Bahrain Grand Prix"]


def test_trained_model_ranks_a_real_race():
    predictor = RacePredictor("model/lgbm_model.pkl")
    assert predictor.model_loaded
    predictions = predictor.predict(race_features(2026, 1))
    assert abs(sum(p["win_probability"] for p in predictions) - 1) < 1e-6
    assert predictions[0]["grid_position"] <= 3
