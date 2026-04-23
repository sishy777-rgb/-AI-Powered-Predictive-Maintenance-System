# ⚙️ AI-Powered Predictive Maintenance System

![Python](https://img.shields.io/badge/Python-3.11-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-Latest-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Live-red)

A machine learning system that predicts **Remaining Useful Life (RUL)** 
of turbofan engines using real NASA sensor data, with a live dashboard 
for fleet health monitoring.

## 🚀 Live Demo
👉 [Click here to open the dashboard](https://sishy777-rgb-ai-powered-predictive-maintenance.streamlit.app)

## 📊 Results
| Metric | Value |
|---|---|
| Model | XGBoost Regressor |
| RMSE | 18.93 cycles |
| Improvement | 55% via RUL capping |
| Top Feature | sensor_11 (43% importance) |
| Dataset | NASA CMAPSS — 20,631 samples |

## 🏗️ Architecture

NASA Dataset → Preprocessing → Feature Engineering → XGBoost Model
↓
RUL Prediction
↓
Alert Logic (Critical/Warning/OK)
↓
Streamlit Dashboard

## ⚡ Features
- Real-time RUL prediction for entire engine fleet
- Three-tier alert system — Critical / Warning / Normal
- Interactive sensor trend visualization
- Engine deep-dive analysis

## 🛠️ Tech Stack
- Python, Pandas, NumPy
- Scikit-learn, XGBoost
- Streamlit
- NASA CMAPSS Dataset

## 📁 Project Structure

├── app.py              # Streamlit dashboard
├── project.ipynb       # Data exploration & model training
├── train_FD001.txt     # NASA dataset
├── xgb_model.pkl       # Trained model
├── scaler.pkl          # Feature scaler
└── requirements.txt

## 🚀 Run Locally
```bash
git clone https://github.com/sishy777-rgb/-AI-Powered-Predictive-Maintenance-System
cd AI-Powered-Predictive-Maintenance-System
pip install -r requirements.txt
streamlit run app.py
```

## 💡 Key Insights
- **sensor_11** (fan speed) is the strongest failure predictor at 43% importance
- RUL capping at 125 cycles improved RMSE by **55%** — a standard industry technique
- Model predicts engine failure up to 30 cycles in advance
