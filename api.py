"""
FastAPI REST API for the phishing detector.

Run:   uvicorn api:app --reload
Open:  http://127.0.0.1:8000/docs   (interactive Swagger page - screenshot this for README)
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from explain import explain, get_model

app = FastAPI(title="Explainable Phishing Email Detector",
              description="TF-IDF + Logistic Regression with word-level explanations")


class EmailIn(BaseModel):
    text: str


@app.on_event("startup")
def load():
    get_model()


@app.get("/")
def health():
    return {"status": "ok", "docs": "/docs"}


@app.post("/predict")
def predict(email: EmailIn):
    if not email.text.strip():
        raise HTTPException(status_code=400, detail="Email text is empty")
    return explain(email.text)
