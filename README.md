# Store Sales Time Series Forecasting

End-to-end time series forecasting project predicting daily store sales using the Kaggle **Store Sales - Time Series Forecasting** dataset. The project combines a PyTorch Temporal Convolutional Network (TCN) model, a FastAPI backend for serving forecasts, and a Streamlit frontend for interactive visualisation.

## Project Overview

- **Goal**: Forecast the next 16 days of sales for each store–product family combination.
- **Dataset**: Store-level daily sales data with related information such as holidays and oil prices (Kaggle Store Sales Time Series Forecasting).
- **Model**: Temporal Convolutional Network (TCN) trained on the last 120 days of history to predict a 16‑day horizon.
- **Serving**: FastAPI exposes a `/predict` endpoint that returns forecasts for all stores and product families.
- **UI**: Streamlit dashboard lets you choose a product family and store, and see forecast metrics and line plots.

This project is designed to be a strong portfolio piece showing skills in time series modelling, MLOps-style serving, and building simple data apps.

## Tech Stack

- **Python**
- **PyTorch** for the TCN forecasting model
- **FastAPI** + **Uvicorn** for the REST API
- **Streamlit** for the web UI
- **Pandas** / **NumPy** for data manipulation
- **Plotly Express** for interactive charts

## Repository Structure

- `main.ipynb` – Notebook used for exploration / model training (not shown in detail here).
- `project/`
  - `backend.py` – FastAPI app that loads the TCN model and exposes the `/predict` endpoint.
  - `frontend.py` – Streamlit app that calls the backend and visualises forecasts.
  - `model_assets/`
    - `tcn_model.pth` – Trained PyTorch model weights.
    - `last_sequence.npy` – Last 120-day historical sequence used as model input.
    - `columns.json` – Feature names (store–family combinations) for shaping model output.
- `store-sales-time-series-forecasting/` – Raw CSV data from the Kaggle competition (train, test, stores, etc.).
- `myenv/` – Local Python virtual environment (ignored by git).

## How It Works

1. **Model**
   - `TCNModel` in `project/backend.py` defines a 1D convolutional network over time.
   - Input: last 120 days of features for all store–family combinations.
   - Output: 16‑day forecast for each feature (store × family).

2. **Backend API (FastAPI)**
   - Loads `tcn_model.pth`, `last_sequence.npy`, and a scaler plus column metadata.
   - `/` – Health check endpoint.
   - `/predict` – Returns a JSON object containing 16 days of forecasts.
   - Predictions are inverse‑scaled, negative values are clipped to zero, and the response is structured as a list of days with a forecast dictionary for each store–family pair.

3. **Frontend (Streamlit)**
   - Calls the FastAPI `/predict` endpoint.
   - Transforms the JSON into a tidy Pandas DataFrame.
   - Lets the user select a **product family** and **store ID**.
   - Displays:
     - 16‑day line chart of forecasted sales.
     - KPI cards for total and average forecasted sales.
     - Expandable table of the raw forecast data.

## Running the Project Locally

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/store-sales-prediction-timeseries.git
cd store-sales-prediction-timeseries
```

### 2. Create and Activate a Virtual Environment (Optional but Recommended)

```bash
python -m venv myenv
myenv\Scripts\activate  # Windows
```

### 3. Install Dependencies

Create a `requirements.txt` (or install manually) with packages such as:

```bash
pip install fastapi "uvicorn[standard]" streamlit torch pandas numpy scikit-learn plotly
```

> Note: You may also need additional packages (e.g. for training notebooks) depending on your exact environment.

### 4. Start the Backend API

From the project root:

```bash
cd project
uvicorn backend:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at `http://localhost:8000`.

### 5. Start the Streamlit Frontend

In a new terminal (with the same environment activated):

```bash
cd project
streamlit run frontend.py
```

The Streamlit app will open in your browser (e.g. `http://localhost:8501`). Make sure the API URL in `frontend.py` (`API_URL`) points to the correct backend address.

## Using This in Your Portfolio

- **Highlight Skills**: Time series forecasting, deep learning (TCN), FastAPI, Streamlit, data visualisation, and deployment‑style thinking.
- **Screenshots**: Include screenshots of the Streamlit dashboard with example forecasts.
- **Write‑Up**: In your portfolio or CV, mention how you:
  - Processed and modelled multi‑store, multi‑product time series data.
  - Designed and trained a TCN to predict a multi‑step horizon.
  - Built an API layer to serve forecasts programmatically.
  - Created an interactive UI that lets stakeholders explore predictions.

## Possible Extensions

- Add authentication and user‑specific views.
- Implement additional forecast horizons or models (e.g. Prophet, LightGBM).
- Log predictions and create monitoring dashboards.
- Containerise with Docker and deploy to a cloud platform.

---

If you have any questions or want to adapt this project for a specific portfolio or interview target, you can adjust the README sections above to emphasise the skills and tools most relevant to that role.