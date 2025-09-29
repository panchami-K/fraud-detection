# 🔍 Real-Time Fraud Detection API 🚨

This project is a **real-time fraud detection system** built with **Random Forest** and **XGBoost** classifiers.  
The models are trained on a real-world fraud dataset and deployed via **FastAPI** for real-time predictions.

---

## 📂 Project Structure

fraud_detection_api/
│── app.py # Main FastAPI application
│── model/
│ ├── random_forest.pkl # Saved Random Forest model
│ ├── xgboost.pkl # Saved XGBoost model
│ └── scaler.pkl # Saved Scaler (MinMax/StandardScaler)
│── requirements.txt # Dependencies
│── README.md # Documentation

yaml
Copy code

---

## ⚙️ Features
- **Handles Imbalanced Data** → with SMOTE & class weights
- **Ensemble Prediction** → Random Forest + XGBoost
- **Configurable Threshold** → to adjust false positives vs false negatives
- **FastAPI + Uvicorn** → for production-ready API
- **JSON Input/Output** → integrates with banking systems

---

## 🚀 How to Run

### 1️⃣ Install Dependencies
```bash
pip install -r requirements.txt
2️⃣ Start the API
bash
Copy code
uvicorn app:app --reload
3️⃣ Make Predictions (Example with cURL)
bash
Copy code
curl -X POST "http://127.0.0.1:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"TX_AMOUNT": 250.75, "TX_TIME_SECONDS": 45212, "CUSTOMER_ID": 12345}'
✅ Response:
json
Copy code
{
  "fraud_probability": 0.87,
  "prediction": "FRAUD"
}
