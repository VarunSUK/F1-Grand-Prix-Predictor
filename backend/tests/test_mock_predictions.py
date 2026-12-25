import pandas as pd

from utils.mock_data import create_mock_predictions


def test_fallback_predictions_are_repeatable_and_follow_the_grid():
    features = pd.DataFrame([
        {"driver": "Third", "team": "C", "grid_position": 3},
        {"driver": "Pole", "team": "A", "grid_position": 1},
        {"driver": "Second", "team": "B", "grid_position": 2},
    ])
    first = create_mock_predictions(features)
    assert [p["name"] for p in first] == ["Pole", "Second", "Third"]
    assert first == create_mock_predictions(features)
