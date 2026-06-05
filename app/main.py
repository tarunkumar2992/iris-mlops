# FastAPI framework used to build REST APIs
from fastapi import FastAPI

# Pydantic validates incoming JSON data automatically
from pydantic import BaseModel

# Used to return plain text instead of JSON
from fastapi.responses import PlainTextResponse

# Numerical array handling
import numpy as np

# Load saved machine learning model
import joblib

# Prometheus monitoring tools
from prometheus_client import Counter, generate_latest


# ==========================================================
# LOAD TRAINED MODEL
# ==========================================================
# Loads the Random Forest model saved during training
#
# train.py
#    ↓
# model.pkl
#    ↓
# FastAPI loads it at startup
#
model = joblib.load("app/model.pkl")


# ==========================================================
# CREATE FASTAPI APPLICATION
# ==========================================================
# Creates the API server object
#
# FastAPI
#    ↓
# Routes
#    ↓
# Swagger UI
#
app = FastAPI()


# ==========================================================
# PROMETHEUS METRIC
# ==========================================================
#
# Counter tracks total number of predictions
#
# Example:
#
# prediction_requests_total = 0
#
# User calls /predict
# prediction_requests_total = 1
#
# Another request
# prediction_requests_total = 2
#
prediction_counter = Counter(
    "prediction_requests_total",
    "Total prediction requests"
)


# ==========================================================
# INPUT SCHEMA
# ==========================================================
#
# Defines expected JSON format
#
# Example:
#
# {
#   "sepal_length": 5.1,
#   "sepal_width": 3.5,
#   "petal_length": 1.4,
#   "petal_width": 0.2
# }
#
# FastAPI automatically validates:
#
# - Missing fields
# - Wrong data types
# - Invalid JSON
#
class IrisInput(BaseModel):

    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


# ==========================================================
# ROOT ENDPOINT
# ==========================================================
#
# URL:
#
# GET /
#
# Used for:
#
# - Health checks
# - Kubernetes readiness probe
# - Kubernetes liveness probe
#
# Response:
#
# {
#   "status": "running"
# }
#
@app.get("/")
def root():

    return {
        "status": "running"
    }


# ==========================================================
# PREDICTION ENDPOINT
# ==========================================================
#
# URL:
#
# POST /predict
#
# Receives:
#
# {
#   "sepal_length": 5.1,
#   "sepal_width": 3.5,
#   "petal_length": 1.4,
#   "petal_width": 0.2
# }
#
# Returns:
#
# {
#   "class": 0
# }
#
@app.post("/predict")
def predict(data: IrisInput):

    # ------------------------------------------------------
    # PROMETHEUS COUNTER
    # ------------------------------------------------------
    #
    # Increase counter every time API is called
    #
    # Request 1 -> counter = 1
    # Request 2 -> counter = 2
    # Request 3 -> counter = 3
    #
    prediction_counter.inc()

    # ------------------------------------------------------
    # CONVERT INPUT TO NUMPY ARRAY
    # ------------------------------------------------------
    #
    # Input:
    #
    # 5.1, 3.5, 1.4, 0.2
    #
    # Converted to:
    #
    # [[5.1, 3.5, 1.4, 0.2]]
    #
    # Shape = (1,4)
    #
    features = np.array([[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width
    ]])

    # ------------------------------------------------------
    # MODEL PREDICTION
    # ------------------------------------------------------
    #
    # Random Forest predicts:
    #
    # [0]
    #
    # Possible classes:
    #
    # 0 -> Setosa
    # 1 -> Versicolor
    # 2 -> Virginica
    #
    prediction = model.predict(features)

    # ------------------------------------------------------
    # RETURN RESULT
    # ------------------------------------------------------
    #
    # prediction = [0]
    #
    # Return:
    #
    # {
    #   "class": 0
    # }
    #
    return {
        "class": int(prediction[0])
    }


# ==========================================================
# PROMETHEUS METRICS ENDPOINT
# ==========================================================
#
# URL:
#
# GET /metrics
#
# Used by Prometheus
#
# Prometheus Server
#        ↓
# GET /metrics
#        ↓
# Stores metrics
#
# Example output:
#
# prediction_requests_total 17
#
@app.get("/metrics")
def metrics():

    return PlainTextResponse(
        generate_latest().decode("utf-8")
    )