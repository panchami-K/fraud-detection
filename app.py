from fastapi import FastAPI
import pandas as pd
import joblib
from pydantic import BaseModel
from utils import preprocess_transaction

# ==========================
# 1. Initialize FastAPI
# ==========================
app = FastAPI(
    title="Fraud Detection API",
    description="API for detecting fraudulent transactions using RandomForest + XGBoost ensemble.",
    version="1.0"
)

# ==========================
# 2. Load Models + Scaler
# ==========================
rf_model = joblib.load("models/rf_model.pkl")
xgb_model = joblib.load("models/xgb_model.pkl")
scaler = joblib.load("models/scaler.pkl")
label_encoders = {}  # load saved encoders if you had categorical encoders

# ==========================
# 3. Define Input Schema
# ==========================
class Transaction(BaseModel):
    TX_AMOUNT: float
    TX_TIME_SECONDS: int
    TX_TIME_DAYS: int
    TERMINAL_ID: str
    CUSTOMER_ID: str
    terminal_fraud_28d: float = 0
    cust_amount_14d: float = 0
    amount_bin: str = "0-10"

# ==========================
# 4. API Endpoints
# ==========================
@app.get("/")
async def read_root():
    return {"message": "Fraud Detection API is running! Visit /docs for Swagger UI."}


@app.post("/predict_fraud")
def predict_fraud(transaction: Transaction):
    """
    Predict fraud probability for a transaction.
    """
    # Convert to DataFrame
    tx_df = pd.DataFrame([transaction.dict()])
    
    # Preprocess transaction
    tx_df_proc = preprocess_transaction(tx_df, scaler, label_encoders)
    
    # Predict probability
    rf_proba = rf_model.predict_proba(tx_df_proc)[:, 1][0]
    xgb_proba = xgb_model.predict_proba(tx_df_proc)[:, 1][0]
    
    # Ensemble probability
    fraud_prob = (rf_proba + xgb_proba) / 2
    
    # Apply threshold
    threshold = 0.4
    is_fraud = int(fraud_prob > threshold)
    
    return {
        "fraud_probability": round(float(fraud_prob), 4),
        "is_fraud": is_fraud
    }
