from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI(title="Customer Sentiment API")
model = joblib.load("sentiment_model.pkl")

class Feedback (BaseModel):
    text: str

@app.post("/predict")
def predict (feedback:Feedback):
    sentiment = model(feedback.text)
    return {"sentiment":sentiment}
