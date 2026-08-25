from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

MODEL_DIR = "./artifacts/model"

app = FastAPI(title="IMDb Sentiment API")
classifier = pipeline("text-classification", model=MODEL_DIR, tokenizer=MODEL_DIR)

class Review(BaseModel):
    text: str

@app.get("/")
def root():
    return {"service": "IMDb sentiment classifier", "status": "ok"}

@app.post("/predict")
def predict(review: Review):
    result = classifier(review.text, truncation=True, max_length=256)[0]
    return {
        "label": result["label"],
        "score": round(float(result["score"]), 4)
    }
