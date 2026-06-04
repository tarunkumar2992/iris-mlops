from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import joblib

model = joblib.load("app/model.pkl")

app = FastAPI()

class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

@app.get("/")
def root():
    return {"status": "running"}

@app.post("/predict")
def predict(data: IrisInput):

    features = np.array([[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width
    ]])

    prediction = model.predict(features)

    return {
        "class": int(prediction[0])
    }