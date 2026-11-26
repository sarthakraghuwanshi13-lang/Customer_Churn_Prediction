# 🔮 ChurnSense AI — Customer Churn Prediction + GenAI Retention Strategist

🌐 **Open Project Website:** [https://sarthakraghuwanshi13-lang.github.io/Customer_Churn_Prediction/](https://sarthakraghuwanshi13-lang.github.io/Customer_Churn_Prediction/)  
🖥️ **Open Local Preview:** [http://127.0.0.1:8080](http://127.0.0.1:8080) *(when running locally; start the Flask backend at `http://127.0.0.1:5000` for live ML + GenAI predictions)*

A full-stack Machine Learning + **Generative AI** project that predicts customer churn for telecom companies using a **Random Forest** model, explains risk drivers with counterfactual analysis, generates personalized retention playbooks/emails, and provides a live **"What-If" Retention Copilot** via a **Flask API** and dark-themed **web frontend**.

## 📁 Project Structure

```
customer-churn-prediction/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv   # Telco dataset (7,043 records)
├── backend/
│   ├── train_model.py          # ML training pipeline
│   ├── app.py                  # Flask REST API (ML + GenAI endpoints)
│   ├── genai_service.py        # GenAI service (Gemini / OpenAI / Ollama / fallback) + RF counterfactual drivers
│   ├── test_genai.py           # Pytest verification for ML drivers & GenAI flows
│   ├── customer_churn_model.pkl # Trained model (generated)
│   ├── encoders.pkl            # Label encoders (generated)
│   └── requirements.txt       # Python dependencies
├── frontend/
│   ├── index.html              # Main UI (Form, Smart Intake, Gauge, Retention Plan, Copilot)
│   ├── style.css               # Premium dark theme
│   └── script.js               # API interaction & animations
├── .env.example                # GenAI provider configuration template
├── .gitignore
└── README.md
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
cd backend
pip install -r requirements.txt
```

### 2. Configure GenAI (Optional — Works Out-of-the-Box Either Way)
Copy `.env.example` to `.env` in the project root and set **one** provider:
- **Google Gemini:** `GEMINI_API_KEY=...`
- **OpenAI / Groq / OpenRouter:** `GENAI_PROVIDER=openai` and `OPENAI_API_KEY=...`
- **Local Ollama:** `GENAI_PROVIDER=ollama` and `OLLAMA_BASE_URL=http://localhost:11434`

If no key is configured, ChurnSense AI automatically runs in **Grounded Playbook Fallback** mode using real Random Forest counterfactual drivers.

### 3. Train the Model (if regenerating `.pkl` files)
```bash
python train_model.py
```
This generates `customer_churn_model.pkl` and `encoders.pkl`.

### 4. Start the API Server
```bash
python app.py
```
Server runs at `http://127.0.0.1:5000`.

### 5. Open the Frontend
Open `frontend/index.html` in your browser. Use **✨ GenAI Smart Intake** or fill in customer details manually, then click **Predict Churn Risk**.

## ✨ GenAI Capabilities

1. **GenAI Smart Intake (`/ai/parse-customer`)** — Paste plain-English customer notes to auto-fill all 19 structured form fields.
2. **ML-Grounded Retention Strategist (`/ai/retention-plan`)** — Computes single-feature counterfactual risk drivers directly from the Random Forest model and uses GenAI + an approved telecom retention playbook to generate an executive summary, prioritized retention actions, a personalized email draft, and an agent call script.
3. **What-If Retention Copilot (`/ai/chat`)** — Ask natural-language questions like *"What if we switch them to a One year contract and add Tech Support?"*; the backend re-runs the Random Forest model on the simulated profile and explains the exact probability change.

## 🤖 ML Pipeline

1. **Data Cleaning** — Drop `customerID`, handle blank `TotalCharges`
2. **Label Encoding** — Encode 15 categorical features
3. **SMOTE** — Balance class distribution (73% No Churn → 50/50)
4. **Model Comparison** — Decision Tree, Random Forest, XGBoost
5. **Final Model** — Random Forest (~84% CV accuracy, ~78% test accuracy)

## 📡 API Endpoints

| Method | Endpoint            | Description                                              |
|--------|---------------------|----------------------------------------------------------|
| GET    | `/`                 | API info & GenAI status                                  |
| GET    | `/features`         | Feature schema for form inputs                           |
| GET    | `/model-info`       | Model accuracy, metadata & GenAI provider info           |
| POST   | `/predict`          | Churn prediction                                         |
| GET    | `/ai/status`        | Active GenAI provider & model                            |
| POST   | `/ai/parse-customer`| Natural-language intake → 19 structured features         |
| POST   | `/ai/retention-plan`| RF counterfactual drivers + GenAI retention plan & email |
| POST   | `/ai/chat`          | What-if simulator + GenAI retention copilot              |

### Example Prediction Request
```json
POST /predict
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 1,
  "PhoneService": "No",
  "MultipleLines": "No phone service",
  "InternetService": "DSL",
  "OnlineSecurity": "No",
  "OnlineBackup": "Yes",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "No",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 29.85,
  "TotalCharges": 29.85
}
```

## 📊 Dataset

**Telco Customer Churn** — IBM Sample Dataset  
- 7,043 customers × 21 features  
- Binary target: Churn (Yes/No)  
- Features: demographics, services, billing, contract info
