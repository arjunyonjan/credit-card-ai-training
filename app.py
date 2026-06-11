from fastapi import FastAPI
from pydantic import BaseModel
import torch
import torch.nn as nn
import pickle
import json
import numpy as np

app = FastAPI(title="Credit Default Prediction API")

# MLP definition (must match training)
class MLP(nn.Module):
    def __init__(self, input_size, hidden_layers, dropout, use_batchnorm):
        super().__init__()
        layers = []; prev = input_size
        for units in hidden_layers:
            layers.append(nn.Linear(prev, units))
            if use_batchnorm: layers.append(nn.BatchNorm1d(units))
            layers.append(nn.ReLU())
            if dropout > 0: layers.append(nn.Dropout(dropout))
            prev = units
        layers.append(nn.Linear(prev, 1)); layers.append(nn.Sigmoid())
        self.network = nn.Sequential(*layers)
    def forward(self, x): return self.network(x)

# Load artifacts
with open("model_config.json") as f:
    config = json.load(f)

model = MLP(config["input_size"], config["hidden_layers"],
            config["dropout"], config["use_batchnorm"])
model.load_state_dict(torch.load("model.pth", map_location="cpu"))
model.eval()

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

class CustomerData(BaseModel):
    LIMIT_BAL: float; SEX: int; EDUCATION: int; MARRIAGE: int; AGE: int
    PAY_0: int; PAY_2: int; PAY_3: int; PAY_4: int; PAY_5: int; PAY_6: int
    BILL_AMT1: float; BILL_AMT2: float; BILL_AMT3: float
    BILL_AMT4: float; BILL_AMT5: float; BILL_AMT6: float
    PAY_AMT1: float; PAY_AMT2: float; PAY_AMT3: float
    PAY_AMT4: float; PAY_AMT5: float; PAY_AMT6: float

@app.post("/predict")
def predict(data: CustomerData):
    features = np.array([[data.LIMIT_BAL, data.SEX, data.EDUCATION, data.MARRIAGE,
        data.AGE, data.PAY_0, data.PAY_2, data.PAY_3, data.PAY_4,
        data.PAY_5, data.PAY_6, data.BILL_AMT1, data.BILL_AMT2,
        data.BILL_AMT3, data.BILL_AMT4, data.BILL_AMT5, data.BILL_AMT6,
        data.PAY_AMT1, data.PAY_AMT2, data.PAY_AMT3, data.PAY_AMT4,
        data.PAY_AMT5, data.PAY_AMT6]])
    features_scaled = scaler.transform(features)
    with torch.no_grad():
        prob = model(torch.tensor(features_scaled, dtype=torch.float32)).item()
    return {"probability": round(prob, 4), "class": int(prob >= 0.5)}
