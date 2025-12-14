# backend.py
from fastapi import FastAPI, HTTPException
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pickle
import json
import os

app = FastAPI(title="Store Sales Forecasting API")

# --- 1. Define the Model Class (Must match training exactly) ---
class TCNModel(nn.Module):
    def __init__(self):
        super().__init__()
        # 33 families * 54 stores = 1782 input features
        self.conv1 = nn.Conv1d(1782, 64, kernel_size=3, padding=2, dilation=1)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=3, padding=4, dilation=2)
        self.conv3 = nn.Conv1d(64, 64, kernel_size=3, padding=8, dilation=4)
        self.fc = nn.Linear(64, 1782 * 16) # Output: features * 16 days

    def forward(self, x):
        x = x.transpose(1, 2) 
        x = F.relu(self.conv1(x)[:, :, :-2])
        x = F.relu(self.conv2(x)[:, :, :-4])
        x = F.relu(self.conv3(x)[:, :, :-8])
        return self.fc(x[:,:,-1]).view(-1, 16, 1782)

# --- 2. Load Artifacts ---
MODEL_PATH = "model_assets/tcn_model.pth"
SCALER_PATH = "model_assets/scaler.pkl"
COLS_PATH = "model_assets/columns.json"
SEQ_PATH = "model_assets/last_sequence.npy"

model = TCNModel()
# Load weights (map_location ensures it works even if you don't have a GPU on the server)
model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
model.eval()

with open(SCALER_PATH, 'rb') as f:
    scaler = pickle.load(f)

with open(COLS_PATH, 'r') as f:
    column_names = json.load(f)

# Load the historical context (last 120 days)
last_sequence = np.load(SEQ_PATH)

@app.get("/")
def home():
    return {"message": "Sales Forecasting API is running"}

@app.get("/predict")
def predict_forecast():
    """
    Generates sales forecast for the next 16 days based on the last known 120 days.
    """
    try:
        # Prepare input tensor
        input_tensor = torch.FloatTensor(last_sequence).unsqueeze(0) # Add batch dim

        # Inference
        with torch.no_grad():
            prediction_tensor = model(input_tensor)
        
        # Post-processing
        prediction_np = prediction_tensor.cpu().numpy().squeeze(0)
        
        # Inverse Transform (Un-scale data)
        prediction_real = scaler.inverse_transform(prediction_np)
        
        # Clip negatives (Sales can't be negative)
        prediction_real = np.maximum(prediction_real, 0)

        # Format output as JSON
        # Structure: { "Day 1": {"Store_Family_X": 120.5, ...}, ... }
        results = []
        for day_idx in range(16):
            day_data = {}
            for col_idx, col_name in enumerate(column_names):
                # Using simple float conversion for JSON serialization
                day_data[col_name] = float(prediction_real[day_idx][col_idx])
            results.append({"day": day_idx + 1, "forecast": day_data})

        return {"status": "success", "data": results}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)