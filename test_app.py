
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_valid_prediction():
    customer = {
        "Unnamed: 0": 1,
        "X1": 1, "X2": 2, "X3": 2,
        "X4": 1, "X5": 1, "X6": 1,
        "X7": 1, "X8": 1, "X9": 1,
        "X10": 1, "X11": 1, "X12": 1,
        "X13": 1, "X14": 1, "X15": 1,
        "X16": 1, "X17": 1, "X18": 1,
        "X19": 1, "X20": 1, "X21": 1,
        "X22": 1, "X23": 1
    }

    response = client.post("/predict", json=customer)

    assert response.status_code == 200

    result = response.json()

    assert "prediction" in result
    assert "default_probability" in result
    assert "risk_band" in result

    assert result["prediction"] in [0, 1]
    assert 0 <= result["default_probability"] <= 1
    assert result["risk_band"] in ["Low", "Medium", "High"]

def test_invalid_input():
    customer = {
        "Unnamed: 0": 1,
        "X1": 1
    }

    response = client.post("/predict", json=customer)

    assert response.status_code == 422
