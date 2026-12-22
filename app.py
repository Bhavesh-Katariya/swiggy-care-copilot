import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, predict_one
from src.text import classify_ticket

app = FastAPI(title="Swiggy Care Copilot API")
sessions = {}


class OrderInput(BaseModel):
    order_id: str = "ORD000000"
    customer_id: str = Field(..., min_length=1)
    order_date: str = Field(..., min_length=1)
    order_hour: int = Field(..., ge=0, le=23)
    city: str = Field(..., min_length=1)
    city_tier: str = Field(..., min_length=1)
    cuisine_category: str = Field(..., min_length=1)
    membership_level: str = Field(..., min_length=1)
    payment_mode: str = Field(..., min_length=1)
    weather: str = Field(..., min_length=1)
    items_count: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    delivery_distance_km: float = Field(..., ge=0)
    promised_eta_min: int = Field(..., gt=0)
    actual_delivery_min: int = Field(..., ge=0)
    restaurant_rating: float = Field(..., ge=1.0, le=5.0)
    customer_age: float = Field(..., gt=0)
    customer_tenure_days: int = Field(..., ge=0)
    orders_last_90d: int = Field(..., ge=0)
    avg_order_value_inr: float = Field(..., gt=0)
    is_high_value_order: bool = False


class TriageInput(BaseModel):
    text: str


class AskInput(BaseModel):
    message: str
    session_id: str


@app.get("/health")
def health():
    return {"status": "ok", "model_version": "v2"}


@app.post("/predict-risk")
def predict_risk(order: OrderInput):
    if order.membership_level not in ("Basic", "Silver", "Gold"):
        raise HTTPException(status_code=400, detail="membership_level must be Basic, Silver, or Gold.")
    try:
        pd.to_datetime(order.order_date)
        prob = predict_one(order.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid order input: {exc}")

    return {
        "risk_probability": prob,
        "risk_threshold": RISK_THRESHOLD,
        "is_high_risk": prob >= RISK_THRESHOLD,
    }


@app.post("/triage")
def triage(payload: TriageInput):
    if payload.text.strip() == "":
        raise HTTPException(status_code=400, detail="Ticket text must not be empty.")
    category, confidence = classify_ticket(payload.text)
    return {"category": category, "confidence": confidence}


@app.post("/ask")
def ask(payload: AskInput):
    if payload.message.strip() == "" or payload.session_id.strip() == "":
        raise HTTPException(status_code=400, detail="message and session_id must not be empty.")
    if payload.session_id not in sessions:
        sessions[payload.session_id] = Memory()
    result = run_agent(payload.message, sessions[payload.session_id])
    return {"answer": result["answer"], "trace": result["trace"]}
