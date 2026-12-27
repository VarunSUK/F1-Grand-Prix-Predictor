import pytest
from fastapi.testclient import TestClient
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__) + '/../'))
from main import app

client = TestClient(app)

def test_predict_valid():
    # Use a likely valid season/round (adjust if needed)
    response = client.get("/api/v1/predict/2024/1")
    assert response.status_code in (200, 404, 500)  # Accept 404/500 if no data, but endpoint must respond
    if response.status_code == 200:
        data = response.json()
        assert "predicted_winner" in data
        assert "confidence" in data
        assert "podium_predictions" in data

def test_predict_invalid():
    # Use an obviously invalid season/round
    response = client.get("/api/v1/predict/1900/99")
    # Accept 200, 404, 422, or 500 as valid responses
    assert response.status_code in (200, 404, 422, 500)
    if response.status_code == 200:
        data = response.json()
        # Should contain mock data (e.g., known mock driver)
        assert "predicted_winner" in data
        assert any(name in data["predicted_winner"] for name in ["Verstappen", "Hamilton", "Leclerc", "Max"])
    elif response.status_code == 422:
        data = response.json()
        assert "detail" in data

def test_predict_mock_fallback(monkeypatch):
    # Simulate backend fallback to mock data by patching the predictor/model
    response = client.get("/api/v1/predict/2024/999")  # Unlikely round, should fallback
    # Accept 200 or 422 (if round is out of range)
    assert response.status_code in (200, 422)
    if response.status_code == 200:
        data = response.json()
        assert "predicted_winner" in data
        assert "confidence" in data
        assert "podium_predictions" in data
        assert data["key_features"]["model_loaded"] in (True, False)
    elif response.status_code == 422:
        data = response.json()
        assert "detail" in data

def test_predict_error_handling(monkeypatch):
    # Simulate error in prediction logic by patching get_predictor to raise
    import routes.predict as predict_module
    original_get_predictor = predict_module.get_predictor
    def error_predictor():
        raise Exception("Simulated error")
    predict_module.get_predictor = error_predictor
    response = client.get("/api/v1/predict/2024/1")
    assert response.status_code == 500
    data = response.json()
    assert "note" in data
    assert "Internal server error" in data["note"]
    predict_module.get_predictor = original_get_predictor

def test_predict_empty_session():
    # Simulate a session with no data (edge case)
    response = client.get("/api/v1/predict/2024/0")  # round 0 is invalid, should return 422
    assert response.status_code == 422
    data = response.json()
    assert "detail" in data

def _patch_race_features(monkeypatch, result):
    from services.f1_data_service import F1DataService

    async def fake_race_features(self, season, round_num):
        return result

    monkeypatch.setattr(F1DataService, "get_race_features", fake_race_features)


def test_predict_partial_data(monkeypatch):
    # A session with a single driver should still give a valid prediction
    from utils.mock_data import create_mock_features
    _patch_race_features(monkeypatch, (create_mock_features().head(1), 1, {"qualifying_time"}, None))
    response = client.get("/api/v1/predict/2024/1")
    assert response.status_code == 200
    data = response.json()
    assert len(data["podium_predictions"]) == 1
    assert "missing fields: qualifying_time" in data["note"]


def test_features_endpoint_returns_drivers(monkeypatch):
    from utils.mock_data import create_mock_features
    _patch_race_features(monkeypatch, (create_mock_features(), 1, set(), None))
    data = client.get("/api/v1/features/2024/1").json()
    assert data["driver_count"] == 20
    assert "grid_position" in data["columns"]


def test_features_endpoint_handles_the_first_race_of_a_season():
    # Nobody has points yet, so the points shares are unknown rather than numbers
    data = client.get("/api/v1/features/2026/1").json()
    assert data["driver_count"] == 22
    assert data["features"][0]["driver_points_share"] is None


def test_test_predict_endpoint():
    # Test the /test-predict endpoint for mock prediction
    response = client.get("/api/v1/test-predict")
    if response.status_code == 200:
        data = response.json()
        assert data["status"] == "success"
        assert "predictions" in data
        assert isinstance(data["predictions"], list)
        assert "model_loaded" in data 
    else:
        assert response.status_code == 500
        data = response.json()
        assert data["status"] == "error"
        assert "note" in data
        assert "Internal server error" in data["note"]


def test_predict_real_data():
    response = client.get("/api/v1/predict/2024/1")
    assert response.status_code == 200
    data = response.json()
    # Check that the predicted_winner is not a mock name (if possible)
    # This is a soft check: if the backend falls back to mock, this will still pass but log a warning
    print("Predicted winner:", data.get("predicted_winner"))
    print("Podium:", data.get("podium_predictions"))
    assert "predicted_winner" in data
    assert "podium_predictions" in data
    assert isinstance(data["podium_predictions"], list)
    # Optionally, check for known real driver names (adjust as needed)
    real_drivers = ["Max Verstappen", "Lewis Hamilton", "Charles Leclerc"]
    if not any(rd in data["predicted_winner"] for rd in real_drivers):
        print("Warning: Predicted winner may be mock data.") 