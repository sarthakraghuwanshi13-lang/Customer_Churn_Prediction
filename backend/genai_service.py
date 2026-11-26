"""
Generative AI & Grounded Explainability Service for ChurnSense AI.

Supports:
- Google Gemini API (GEMINI_API_KEY)
- OpenAI / OpenAI-compatible APIs (OPENAI_API_KEY, optional OPENAI_BASE_URL)
- Local Ollama (GENAI_PROVIDER=ollama, OLLAMA_BASE_URL)
- Deterministic grounded fallback when no LLM provider is configured.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Callable, Dict, List, Optional

import requests

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
    load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
except ImportError:
    pass


# Grounded telecom retention offers so LLM recommendations stay realistic and policy-aligned.
RETENTION_PLAYBOOK: List[Dict[str, str]] = [
    {
        "trigger": "Contract == 'Month-to-month'",
        "offer_id": "CONTRACT_STEP_UP",
        "title": "1-Year Loyalty Lock-In (15% Monthly Discount)",
        "details": "Offer 15% off MonthlyCharges for 12 months plus waived early-upgrade fee when moving from Month-to-month to a 1-year contract.",
    },
    {
        "trigger": "PaymentMethod == 'Electronic check'",
        "offer_id": "AUTOPAY_BONUS",
        "title": "Autopay Migration Credit ($10/mo for 3 months)",
        "details": "Provide a $10/month bill credit for 3 months if the customer switches from Electronic check to automatic bank transfer or credit card.",
    },
    {
        "trigger": "OnlineSecurity == 'No' or TechSupport == 'No'",
        "offer_id": "PROTECTION_BUNDLE",
        "title": "Complimentary 3-Month Security & Priority Support",
        "details": "Include OnlineSecurity and TechSupport free for 90 days ($0 trial, no auto-charge) to improve service stickiness.",
    },
    {
        "trigger": "InternetService == 'Fiber optic' and MonthlyCharges >= 70",
        "offer_id": "FIBER_VALUE_REVIEW",
        "title": "Fiber Plan Optimization & Speed-Tier Loyalty Rebate",
        "details": "Run a complimentary bill audit and apply a $10/mo loyalty credit for 6 months or match promotional fiber pricing.",
    },
    {
        "trigger": "tenure <= 6",
        "offer_id": "NEW_CUSTOMER_CONCIERGE",
        "title": "90-Day Onboarding Check-In & Setup Concierge",
        "details": "Assign a dedicated onboarding check-in call to verify Wi-Fi/service quality and resolve early billing friction.",
    },
]

# Reference "lower-risk" counterfactual values used to measure how each customer attribute
# affects the Random Forest's predicted churn probability.
SAFE_COUNTERFACTUALS: Dict[str, Any] = {
    "Contract": "Two year",
    "OnlineSecurity": "Yes",
    "TechSupport": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "Yes",
    "PaymentMethod": "Credit card (automatic)",
    "PaperlessBilling": "No",
    "tenure": 36,
    "InternetService": "DSL",
}

DEFAULT_CUSTOMER_PROFILE: Dict[str, Any] = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 50.0,
    "TotalCharges": 600.0,
}


def compute_counterfactual_drivers(
    customer_data: Dict[str, Any],
    base_churn_prob: float,
    predict_fn: Callable[[Dict[str, Any]], float],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """
    Measure per-feature churn impact directly from the trained Random Forest model
    using single-feature counterfactual perturbations.
    """
    drivers: List[Dict[str, Any]] = []

    for feature, target_value in SAFE_COUNTERFACTUALS.items():
        current_value = customer_data.get(feature)
        if current_value is None or current_value == target_value:
            continue

        # Skip internet add-on perturbations if the customer has no internet service.
        if (
            customer_data.get("InternetService") == "No"
            and feature in {"OnlineSecurity", "TechSupport", "OnlineBackup", "DeviceProtection"}
        ):
            continue

        if feature == "tenure" and int(current_value) >= int(target_value):
            continue

        candidate = dict(customer_data)
        candidate[feature] = target_value
        if feature == "tenure" and "MonthlyCharges" in candidate:
            # Keep TotalCharges consistent with simulated higher tenure.
            candidate["TotalCharges"] = round(float(candidate["MonthlyCharges"]) * int(target_value), 2)

        try:
            new_prob = predict_fn(candidate)
        except Exception:
            continue

        delta = round((base_churn_prob - new_prob) * 100, 2)
        if abs(delta) >= 0.5:
            drivers.append({
                "feature": feature,
                "current_value": current_value,
                "counterfactual_value": target_value,
                "risk_reduction_pct": delta,
                "direction": "increases_risk" if delta > 0 else "reduces_risk",
            })

    drivers.sort(key=lambda item: abs(item["risk_reduction_pct"]), reverse=True)
    return drivers[:top_k]


def _extract_json_block(text: str) -> Dict[str, Any]:
    """Parse JSON from an LLM response, stripping optional markdown code fences."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return json.loads(cleaned)


class GenAIRetentionService:
    """Unified GenAI wrapper supporting Gemini, OpenAI-compatible APIs, Ollama, and safe fallback."""

    def __init__(self) -> None:
        self.timeout_sec = int(os.getenv("GENAI_TIMEOUT_SECONDS", "25"))

    def get_status(self) -> Dict[str, Any]:
        """Return active GenAI provider configuration without leaking secrets."""
        provider, model = self._resolve_provider()
        return {
            "configured": provider != "fallback",
            "provider": provider,
            "model": model,
        }

    def _resolve_provider(self) -> tuple[str, str]:
        forced = os.getenv("GENAI_PROVIDER", "").strip().lower()
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        openai_key = os.getenv("OPENAI_API_KEY", "").strip()
        ollama_url = os.getenv("OLLAMA_BASE_URL", "").strip()

        if forced == "gemini" and gemini_key:
            return "gemini", os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        if forced == "openai" and openai_key:
            return "openai", os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        if forced == "ollama":
            return "ollama", os.getenv("OLLAMA_MODEL", "llama3.2")

        if gemini_key:
            return "gemini", os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        if openai_key:
            return "openai", os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        if ollama_url:
            return "ollama", os.getenv("OLLAMA_MODEL", "llama3.2")
        return "fallback", "grounded-playbook-v1"

    def _call_llm(self, system_prompt: str, user_prompt: str, expect_json: bool = True) -> str:
        provider, model = self._resolve_provider()
        if provider == "gemini":
            return self._call_gemini(model, system_prompt, user_prompt, expect_json)
        if provider == "openai":
            return self._call_openai(model, system_prompt, user_prompt, expect_json)
        if provider == "ollama":
            return self._call_ollama(model, system_prompt, user_prompt, expect_json)
        raise RuntimeError("No live LLM provider configured")

    def _call_gemini(self, model: str, system_prompt: str, user_prompt: str, expect_json: bool) -> str:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        generation_config: Dict[str, Any] = {"temperature": 0.3}
        if expect_json:
            generation_config["responseMimeType"] = "application/json"

        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": generation_config,
        }
        resp = requests.post(url, params={"key": api_key}, json=payload, timeout=self.timeout_sec)
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]

    def _call_openai(self, model: str, system_prompt: str, user_prompt: str, expect_json: bool) -> str:
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        payload: Dict[str, Any] = {
            "model": model,
            "temperature": 0.3,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if expect_json:
            payload["response_format"] = {"type": "json_object"}

        resp = requests.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=self.timeout_sec,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    def _call_ollama(self, model: str, system_prompt: str, user_prompt: str, expect_json: bool) -> str:
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        payload: Dict[str, Any] = {
            "model": model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if expect_json:
            payload["format"] = "json"

        resp = requests.post(f"{base_url}/api/chat", json=payload, timeout=self.timeout_sec)
        resp.raise_for_status()
        return resp.json()["message"]["content"]

    # ─── 1. Retention Plan & Risk Explainer ──────────────────────────────────
    def generate_retention_plan(
        self,
        customer_data: Dict[str, Any],
        prediction: Dict[str, Any],
        drivers: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        provider, model = self._resolve_provider()
        applicable_offers = self._match_playbook_offers(customer_data)

        if provider != "fallback":
            try:
                system_prompt = (
                    "You are a senior telecom customer retention strategist. "
                    "Explain the Random Forest churn prediction strictly using the provided customer profile, "
                    "model counterfactual drivers, and approved retention playbook offers. "
                    "Do not invent discounts outside the approved offers. Return valid JSON only with keys: "
                    "summary (string), key_drivers (list of strings), recommended_actions (list of {title, impact, rationale}), "
                    "outreach_email ({subject, body}), call_script (list of 3 short bullet strings)."
                )
                user_prompt = json.dumps(
                    {
                        "customer_profile": customer_data,
                        "ml_prediction": prediction,
                        "rf_counterfactual_drivers": drivers,
                        "approved_playbook_offers": applicable_offers,
                    },
                    indent=2,
                )
                raw = self._call_llm(system_prompt, user_prompt, expect_json=True)
                parsed = _extract_json_block(raw)
                parsed["mode"] = "llm"
                parsed["provider"] = provider
                parsed["model"] = model
                parsed["ml_drivers"] = drivers
                return parsed
            except Exception as exc:
                fallback = self._fallback_retention_plan(customer_data, prediction, drivers, applicable_offers)
                fallback["fallback_reason"] = f"{provider} call failed ({exc}); used grounded playbook fallback."
                return fallback

        return self._fallback_retention_plan(customer_data, prediction, drivers, applicable_offers)

    def _match_playbook_offers(self, customer_data: Dict[str, Any]) -> List[Dict[str, str]]:
        matched: List[Dict[str, str]] = []
        if customer_data.get("Contract") == "Month-to-month":
            matched.append(RETENTION_PLAYBOOK[0])
        if customer_data.get("PaymentMethod") == "Electronic check":
            matched.append(RETENTION_PLAYBOOK[1])
        if customer_data.get("OnlineSecurity") == "No" or customer_data.get("TechSupport") == "No":
            matched.append(RETENTION_PLAYBOOK[2])
        if customer_data.get("InternetService") == "Fiber optic" and float(customer_data.get("MonthlyCharges", 0)) >= 70:
            matched.append(RETENTION_PLAYBOOK[3])
        if int(customer_data.get("tenure", 0)) <= 6:
            matched.append(RETENTION_PLAYBOOK[4])
        return matched or [RETENTION_PLAYBOOK[2]]

    def _fallback_retention_plan(
        self,
        customer_data: Dict[str, Any],
        prediction: Dict[str, Any],
        drivers: List[Dict[str, Any]],
        offers: List[Dict[str, str]],
    ) -> Dict[str, Any]:
        churn_pct = round(prediction["probability"]["churn"] * 100, 1)
        is_churn = prediction["churn"]
        tenure = customer_data.get("tenure", 0)
        contract = customer_data.get("Contract", "Month-to-month")
        monthly = customer_data.get("MonthlyCharges", 0)

        top_driver_lines = []
        for drv in drivers[:4]:
            sign = "increases" if drv["risk_reduction_pct"] > 0 else "lowers"
            top_driver_lines.append(
                f"{drv['feature']} = '{drv['current_value']}' ({sign} churn risk by {abs(drv['risk_reduction_pct']):.1f}% vs '{drv['counterfactual_value']}')"
            )
        if not top_driver_lines:
            top_driver_lines.append(f"Contract = '{contract}', Tenure = {tenure} months, MonthlyCharges = ${monthly}")

        if is_churn:
            summary = (
                f"This customer is flagged at High Churn Risk ({churn_pct}% probability). "
                f"With {tenure} months of tenure on a {contract} plan (${monthly}/mo), the Random Forest model "
                "identifies flexibility/billing friction and missing protective add-ons as primary churn signals."
            )
        else:
            summary = (
                f"This customer is currently predicted as Safe ({churn_pct}% churn probability). "
                f"Their {tenure}-month tenure and {contract} profile show lower attrition pressure; focus on proactive loyalty reinforcement."
            )

        actions = [
            {
                "title": offer["title"],
                "impact": "High" if is_churn else "Medium",
                "rationale": offer["details"],
            }
            for offer in offers[:3]
        ]

        primary_offer = offers[0]["title"]
        email_subject = (
            "A special loyalty offer to thank you for staying with us"
            if is_churn
            else "Thank you for being a valued customer — your exclusive account perk"
        )
        email_body = (
            f"Hi there,\n\n"
            f"Thank you for being with us over the past {tenure} months. We regularly review accounts to make sure "
            f"you are getting the best possible value from your {customer_data.get('InternetService', 'service')} plan.\n\n"
            f"We'd love to offer you our {primary_offer} — {offers[0]['details']}\n\n"
            f"Reply to this email or call our retention team anytime and we'll activate this for you right away.\n\n"
            f"Best regards,\nCustomer Care Team"
        )

        call_script = [
            f"Acknowledge their {tenure}-month relationship and verify satisfaction with {customer_data.get('InternetService', 'current')} service.",
            f"Address top value opportunity: {offers[0]['title']}.",
            "Confirm whether automatic billing or complimentary OnlineSecurity/TechSupport would simplify their monthly experience.",
        ]

        return {
            "mode": "grounded-fallback",
            "provider": "fallback",
            "model": "grounded-playbook-v1",
            "summary": summary,
            "key_drivers": top_driver_lines,
            "recommended_actions": actions,
            "outreach_email": {"subject": email_subject, "body": email_body},
            "call_script": call_script,
            "ml_drivers": drivers,
            "notice": "Running in grounded playbook mode. Add GEMINI_API_KEY, OPENAI_API_KEY, or OLLAMA_BASE_URL in .env to enable live LLM generation.",
        }

    # ─── 2. Natural-Language Customer Intake ─────────────────────────────────
    def parse_customer_description(
        self,
        description: str,
        feature_schema: Dict[str, Any],
    ) -> Dict[str, Any]:
        provider, model = self._resolve_provider()

        if provider != "fallback":
            try:
                system_prompt = (
                    "Extract Telco customer fields from the user's description into strict JSON matching the provided schema. "
                    "Only use exact allowed option values from the schema. For any field not mentioned, use the provided defaults. "
                    "Return JSON with keys: customer (object of all 19 features), extracted_fields (list of field names explicitly mentioned)."
                )
                user_prompt = json.dumps(
                    {
                        "description": description,
                        "schema": feature_schema,
                        "defaults": DEFAULT_CUSTOMER_PROFILE,
                    }
                )
                raw = self._call_llm(system_prompt, user_prompt, expect_json=True)
                parsed = _extract_json_block(raw)
                customer = self._sanitize_customer_profile(parsed.get("customer", {}), feature_schema)
                return {
                    "mode": "llm",
                    "provider": provider,
                    "model": model,
                    "customer": customer,
                    "extracted_fields": parsed.get("extracted_fields", []),
                }
            except Exception:
                pass

        customer, extracted = self._regex_parse_customer(description)
        return {
            "mode": "rule-based-parser",
            "provider": "fallback",
            "model": "schema-extractor-v1",
            "customer": self._sanitize_customer_profile(customer, feature_schema),
            "extracted_fields": extracted,
        }

    def _sanitize_customer_profile(
        self,
        raw_customer: Dict[str, Any],
        feature_schema: Dict[str, Any],
    ) -> Dict[str, Any]:
        clean = dict(DEFAULT_CUSTOMER_PROFILE)
        for key, spec in feature_schema.items():
            if key not in raw_customer:
                continue
            val = raw_customer[key]
            if spec["type"] == "categorical":
                if val in spec["options"]:
                    clean[key] = val
            else:
                if key in {"tenure", "SeniorCitizen"}:
                    try:
                        int_val = int(float(val))
                        if "options" in spec and int_val in spec["options"]:
                            clean[key] = int_val
                        elif "min" in spec and "max" in spec:
                            clean[key] = max(spec["min"], min(spec["max"], int_val))
                    except (TypeError, ValueError):
                        pass
                else:
                    try:
                        flt_val = float(val)
                        if "min" in spec and "max" in spec:
                            clean[key] = round(max(spec["min"], min(spec["max"], flt_val)), 2)
                    except (TypeError, ValueError):
                        pass

        # Enforce dataset consistency when PhoneService or InternetService is 'No'
        if clean["PhoneService"] == "No":
            clean["MultipleLines"] = "No phone service"
        elif clean["MultipleLines"] == "No phone service":
            clean["MultipleLines"] = "No"

        internet_addons = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
        if clean["InternetService"] == "No":
            for addon in internet_addons:
                clean[addon] = "No internet service"
        else:
            for addon in internet_addons:
                if clean[addon] == "No internet service":
                    clean[addon] = "No"

        return clean

    def _regex_parse_customer(self, text: str) -> tuple[Dict[str, Any], List[str]]:
        lower = text.lower()
        profile = dict(DEFAULT_CUSTOMER_PROFILE)
        extracted: List[str] = []

        if re.search(r"\bmale\b", lower) and not re.search(r"\bfemale\b", lower):
            profile["gender"] = "Male"
            extracted.append("gender")
        elif "female" in lower or "woman" in lower:
            profile["gender"] = "Female"
            extracted.append("gender")

        if "senior" in lower or "elderly" in lower or "retired" in lower:
            profile["SeniorCitizen"] = 1
            extracted.append("SeniorCitizen")

        if "married" in lower or "partner" in lower:
            profile["Partner"] = "Yes"
            extracted.append("Partner")

        if "dependent" in lower or "kids" in lower or "children" in lower or "family" in lower:
            profile["Dependents"] = "Yes"
            extracted.append("Dependents")

        tenure_match = re.search(r"(\d+)\s*(?:months?|mos?|mo)\b", lower)
        year_tenure_match = re.search(r"(\d+)\s*years?\s*(?:tenure|customer|with us)?", lower)
        if tenure_match:
            profile["tenure"] = min(72, int(tenure_match.group(1)))
            extracted.append("tenure")
        elif year_tenure_match and "contract" not in lower[max(0, year_tenure_match.start() - 10):year_tenure_match.end() + 12]:
            profile["tenure"] = min(72, int(year_tenure_match.group(1)) * 12)
            extracted.append("tenure")

        if "fiber" in lower:
            profile["InternetService"] = "Fiber optic"
            extracted.append("InternetService")
        elif "dsl" in lower:
            profile["InternetService"] = "DSL"
            extracted.append("InternetService")
        elif "no internet" in lower:
            profile["InternetService"] = "No"
            extracted.append("InternetService")

        if "two year" in lower or "2 year" in lower or "2-year" in lower:
            profile["Contract"] = "Two year"
            extracted.append("Contract")
        elif "one year" in lower or "1 year" in lower or "1-year" in lower:
            profile["Contract"] = "One year"
            extracted.append("Contract")
        elif "month-to-month" in lower or "month to month" in lower or "monthly contract" in lower:
            profile["Contract"] = "Month-to-month"
            extracted.append("Contract")

        if "electronic check" in lower or "e-check" in lower:
            profile["PaymentMethod"] = "Electronic check"
            extracted.append("PaymentMethod")
        elif "mailed check" in lower:
            profile["PaymentMethod"] = "Mailed check"
            extracted.append("PaymentMethod")
        elif "credit card" in lower:
            profile["PaymentMethod"] = "Credit card (automatic)"
            extracted.append("PaymentMethod")
        elif "bank transfer" in lower or "autopay" in lower:
            profile["PaymentMethod"] = "Bank transfer (automatic)"
            extracted.append("PaymentMethod")

        if "no online security" in lower or "without security" in lower or "no security" in lower:
            profile["OnlineSecurity"] = "No"
            extracted.append("OnlineSecurity")
        elif "online security" in lower:
            profile["OnlineSecurity"] = "Yes"
            extracted.append("OnlineSecurity")

        if "no tech support" in lower or "without tech support" in lower:
            profile["TechSupport"] = "No"
            extracted.append("TechSupport")
        elif "tech support" in lower:
            profile["TechSupport"] = "Yes"
            extracted.append("TechSupport")

        if "streaming" in lower:
            profile["StreamingTV"] = "Yes"
            profile["StreamingMovies"] = "Yes"
            extracted.extend(["StreamingTV", "StreamingMovies"])

        charge_match = re.search(r"\$\s*(\d+(?:\.\d{1,2})?)", lower)
        if charge_match:
            monthly = float(charge_match.group(1))
            profile["MonthlyCharges"] = round(max(18.25, min(118.75, monthly)), 2)
            profile["TotalCharges"] = round(profile["MonthlyCharges"] * max(1, profile["tenure"]), 2)
            extracted.extend(["MonthlyCharges", "TotalCharges"])

        return profile, list(dict.fromkeys(extracted))

    # ─── 3. "What-If" Retention Copilot ──────────────────────────────────────
    def answer_copilot_question(
        self,
        question: str,
        customer_data: Dict[str, Any],
        base_prediction: Dict[str, Any],
        feature_schema: Dict[str, Any],
        predict_full_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
    ) -> Dict[str, Any]:
        provider, model = self._resolve_provider()
        proposed_changes = self._extract_what_if_changes(question, customer_data, feature_schema, provider)

        simulation: Optional[Dict[str, Any]] = None
        if proposed_changes:
            updated_profile = dict(customer_data)
            updated_profile.update(proposed_changes)
            updated_profile = self._sanitize_customer_profile(updated_profile, feature_schema)
            new_pred = predict_full_fn(updated_profile)
            old_pct = round(base_prediction["probability"]["churn"] * 100, 1)
            new_pct = round(new_pred["probability"]["churn"] * 100, 1)
            simulation = {
                "changes": proposed_changes,
                "original_churn_pct": old_pct,
                "new_churn_pct": new_pct,
                "delta_pct": round(new_pct - old_pct, 1),
                "new_label": new_pred["label"],
                "updated_customer": updated_profile,
            }

        if provider != "fallback":
            try:
                system_prompt = (
                    "You are ChurnSense Copilot, an AI assistant for telecom retention analysts. "
                    "Answer concisely and accurately based ONLY on the customer profile, ML prediction, "
                    "and what-if simulation results provided (if any). Do not fabricate model scores."
                )
                user_prompt = json.dumps(
                    {
                        "question": question,
                        "customer_profile": customer_data,
                        "original_prediction": base_prediction,
                        "what_if_simulation": simulation,
                    },
                    indent=2,
                )
                reply = self._call_llm(system_prompt, user_prompt, expect_json=False)
                return {
                    "mode": "llm",
                    "provider": provider,
                    "model": model,
                    "answer": reply.strip(),
                    "simulation": simulation,
                }
            except Exception as exc:
                return {
                    "mode": "grounded-fallback",
                    "provider": "fallback",
                    "model": "grounded-copilot-v1",
                    "answer": self._fallback_copilot_answer(question, customer_data, base_prediction, simulation)
                    + f"\n\n(Note: Live {provider} call failed: {exc})",
                    "simulation": simulation,
                }

        return {
            "mode": "grounded-fallback",
            "provider": "fallback",
            "model": "grounded-copilot-v1",
            "answer": self._fallback_copilot_answer(question, customer_data, base_prediction, simulation),
            "simulation": simulation,
        }

    def _extract_what_if_changes(
        self,
        question: str,
        customer_data: Dict[str, Any],
        feature_schema: Dict[str, Any],
        provider: str,
    ) -> Dict[str, Any]:
        if provider != "fallback":
            try:
                system_prompt = (
                    "Inspect the user's question and determine if they are asking a 'what-if' scenario that modifies any customer features. "
                    "Return JSON with key `changes` (an object mapping changed feature names to exact valid schema values, or `{}` if none)."
                )
                user_prompt = json.dumps(
                    {
                        "question": question,
                        "current_customer": customer_data,
                        "schema": feature_schema,
                    }
                )
                raw = self._call_llm(system_prompt, user_prompt, expect_json=True)
                parsed = _extract_json_block(raw)
                raw_changes = parsed.get("changes", {})
                if isinstance(raw_changes, dict) and raw_changes:
                    sanitized = self._sanitize_customer_profile({**customer_data, **raw_changes}, feature_schema)
                    return {k: sanitized[k] for k in raw_changes if k in sanitized and sanitized[k] != customer_data.get(k)}
            except Exception:
                pass

        # Deterministic fallback extraction for common what-if phrases
        parsed_profile, extracted = self._regex_parse_customer(question)
        changes: Dict[str, Any] = {}
        for field in extracted:
            if parsed_profile[field] != customer_data.get(field):
                changes[field] = parsed_profile[field]
        return changes

    def _fallback_copilot_answer(
        self,
        question: str,
        customer_data: Dict[str, Any],
        base_prediction: Dict[str, Any],
        simulation: Optional[Dict[str, Any]],
    ) -> str:
        if simulation:
            direction = "drops" if simulation["delta_pct"] < 0 else "changes"
            change_str = ", ".join(f"{k} -> {v}" for k, v in simulation["changes"].items())
            return (
                f"What-If Simulation ({change_str}):\n"
                f"Running the Random Forest model with those updates shows churn risk {direction} "
                f"from {simulation['original_churn_pct']}% to {simulation['new_churn_pct']}% "
                f"({simulation['delta_pct']:+.1f}% change, status: {simulation['new_label']})."
            )

        churn_pct = round(base_prediction["probability"]["churn"] * 100, 1)
        return (
            f"Currently, the Random Forest model predicts '{base_prediction['label']}' ({churn_pct}% churn probability) "
            f"for this {customer_data.get('Contract')} customer with {customer_data.get('tenure')} months tenure. "
            "Try asking a what-if question like: 'What if we switch them to a One year contract and add Tech Support?'"
        )
