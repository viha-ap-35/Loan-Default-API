
from fastapi import FastAPI
from pydantic import BaseModel, Field, ConfigDict
import joblib
import pandas as pd

app = FastAPI()

artifact = joblib.load("loan_default_model.joblib")
model = artifact["model"]
features = artifact["features"]

class CustomerInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    Unnamed_0: float = Field(alias="Unnamed: 0")
    X1: float
    X2: float
    X3: float
    X4: float
    X5: float
    X6: float
    X7: float
    X8: float
    X9: float
    X10: float
    X11: float
    X12: float
    X13: float
    X14: float
    X15: float
    X16: float
    X17: float
    X18: float
    X19: float
    X20: float
    X21: float
    X22: float
    X23: float

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(customer: CustomerInput):

    data = pd.DataFrame(
        [customer.model_dump(by_alias=True)],
        columns=features
    )

    probability = model.predict_proba(data)[0][1]
    prediction = int(probability >= 0.5)

    if probability < 0.2:
        risk_band = "Low"
    elif probability < 0.5:
        risk_band = "Medium"
    else:
        risk_band = "High"

    return {
        "prediction": prediction,
        "default_probability": round(float(probability), 4),
        "risk_band": risk_band
    }
