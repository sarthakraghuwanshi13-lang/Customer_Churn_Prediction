"""Tests for Random Forest counterfactual drivers and GenAI retention service."""

import os
import pickle
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

from genai_service import GenAIRetentionService, compute_counterfactual_drivers


BASE_DIR = os.path.dirname(__file__)
with open(os.path.join(BASE_DIR, "customer_churn_model.pkl"), "rb") as f:
    MODEL_DATA = pickle.load(f)
with open(os.path.join(BASE_DIR, "encoders.pkl"), "rb") as f:
    ENCODERS = pickle.load(f)

LOADED_MODEL = MODEL_DATA["model"]
FEATURE_NAMES = MODEL_DATA["features_names"]

FEATURE_SCHEMA = {
    "gender": {"type": "categorical", "options": ["Female", "Male"]},
    "SeniorCitizen": {"type": "numerical", "options": [0, 1]},
    "Partner": {"type": "categorical", "options": ["No", "Yes"]},
    "Dependents": {"type": "categorical", "options": ["No", "Yes"]},
    "tenure": {"type": "numerical", "min": 0, "max": 72},
    "PhoneService": {"type": "categorical", "options": ["No", "Yes"]},
    "MultipleLines": {"type": "categorical", "options": ["No", "No phone service", "Yes"]},
    "InternetService": {"type": "categorical", "options": ["DSL", "Fiber optic", "No"]},
    "OnlineSecurity": {"type": "categorical", "options": ["No", "No internet service", "Yes"]},
    "OnlineBackup": {"type": "categorical", "options": ["No", "No internet service", "Yes"]},
    "DeviceProtection": {"type": "categorical", "options": ["No", "No internet service", "Yes"]},
    "TechSupport": {"type": "categorical", "options": ["No", "No internet service", "Yes"]},
    "StreamingTV": {"type": "categorical", "options": ["No", "No internet service", "Yes"]},
    "StreamingMovies": {"type": "categorical", "options": ["No", "No internet service", "Yes"]},
    "Contract": {"type": "categorical", "options": ["Month-to-month", "One year", "Two year"]},
    "PaperlessBilling": {"type": "categorical", "options": ["No", "Yes"]},
    "PaymentMethod": {
        "type": "categorical",
        "options": [
            "Bank transfer (automatic)",
            "Credit card (automatic)",
            "Electronic check",
            "Mailed check",
        ],
    },
    "MonthlyCharges": {"type": "numerical", "min": 18.25, "max": 118.75},
    "TotalCharges": {"type": "numerical", "min": 0, "max": 8684.80},
}

HIGH_RISK_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 1,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 94.5,
    "TotalCharges": 189.0,
}


def predict_customer(data: dict) -> dict:
    df = pd.DataFrame([data])
    for col in ["tenure", "SeniorCitizen"]:
        df[col] = df[col].astype(int)
    for col in ["MonthlyCharges", "TotalCharges"]:
        df[col] = df[col].astype(float)
    for col, enc in ENCODERS.items():
        df[col] = enc.transform(df[col])
    df = df[FEATURE_NAMES]
    pred = LOADED_MODEL.predict(df)
    prob = LOADED_MODEL.predict_proba(df)
    return {
        "prediction": int(pred[0]),
        "churn": bool(pred[0] == 1),
        "label": "Churn" if pred[0] == 1 else "No Churn",
        "probability": {
            "no_churn": round(float(prob[0][0]), 4),
            "churn": round(float(prob[0][1]), 4),
        },
        "confidence": round(float(max(prob[0])) * 100, 2),
    }


def test_counterfactual_drivers_and_retention_plan(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("GENAI_PROVIDER", raising=False)

    service = GenAIRetentionService()
    pred = predict_customer(HIGH_RISK_CUSTOMER)
    drivers = compute_counterfactual_drivers(
        HIGH_RISK_CUSTOMER,
        pred["probability"]["churn"],
        lambda candidate: predict_customer(candidate)["probability"]["churn"],
    )

    assert len(drivers) > 0
    plan = service.generate_retention_plan(HIGH_RISK_CUSTOMER, pred, drivers)
    assert plan["summary"]
    assert len(plan["key_drivers"]) > 0
    assert len(plan["recommended_actions"]) > 0
    assert plan["outreach_email"]["subject"]
    assert plan["outreach_email"]["body"]
    assert len(plan["call_script"]) == 3


def test_parse_customer_description(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("GENAI_PROVIDER", raising=False)

    service = GenAIRetentionService()
    result = service.parse_customer_description(
        "Female senior citizen, 3 months tenure on Fiber optic, $95/mo, Month-to-month contract via Electronic check",
        FEATURE_SCHEMA,
    )
    customer = result["customer"]
    assert set(customer.keys()) == set(FEATURE_NAMES)
    assert customer["gender"] == "Female"
    assert customer["SeniorCitizen"] == 1
    assert customer["tenure"] == 3
    assert customer["InternetService"] == "Fiber optic"
    assert customer["Contract"] == "Month-to-month"
    assert customer["PaymentMethod"] == "Electronic check"


def test_copilot_what_if_simulation(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("GENAI_PROVIDER", raising=False)

    service = GenAIRetentionService()
    base_pred = predict_customer(HIGH_RISK_CUSTOMER)
    reply = service.answer_copilot_question(
        "What if we switch them to a Two year contract and add Tech Support?",
        HIGH_RISK_CUSTOMER,
        base_pred,
        FEATURE_SCHEMA,
        predict_customer,
    )
    assert reply["simulation"] is not None
    assert reply["simulation"]["changes"]["Contract"] == "Two year"
    assert reply["simulation"]["changes"]["TechSupport"] == "Yes"
    assert reply["simulation"]["new_churn_pct"] < reply["simulation"]["original_churn_pct"]
