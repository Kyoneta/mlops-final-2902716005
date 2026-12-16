import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Machine Failure Prediction API")
model = joblib.load("model.joblib")

FEATURE_COLS = [
    "air_temp_k",
    "process_temp_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]


class MachineFeatures(BaseModel):
    air_temp_k: float
    process_temp_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict")
def predict(features: MachineFeatures):
    data = pd.DataFrame([features.model_dump()])[FEATURE_COLS]
    pred = model.predict(data)[0]
    prob = model.predict_proba(data)[0][1]
    return {
        "prediction": int(pred),
        "probability_of_failure": round(float(prob), 4),
    }
