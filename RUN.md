# 🌬️ Air Quality Index Prediction - Run Guide

This guide explains how to set up and run the **SkyGuard AI** project on your local machine.

## 📋 Prerequisites

- Python 3.9 or higher
- All required CSV data files from the Beijing Multi-Site Air-Quality Data Set.

## 🚀 Easy Setup

### 1. Environment Activation

Activate the virtual environment to ensure all dependencies are correctly loaded:

```powershell
.\venv\Scripts\activate
```

### 2. Dependency Installation (If not already done)

```bash
pip install -r requirements.txt
```

### 3. Data Preparation

- Ensure you have a `data` folder in the project root.
- Place all 12 Beijing Air Quality CSV files in the `data/` folder.

## 💻 Running the Project

### Phase 1: Preprocessing & Training

If you have new data or want to re-train the models:

1. **Preprocess the data**:
   ```bash
   python preprocess.py
   ```
2. **Train the Deep Learning Models**:
   ```bash
   python train_models.py
   ```
   _Note: This will generate `best_lstm_model.keras`, `best_bilstm_model.keras`, and `best_gru_model.keras`._

### Phase 2: Launch the Web Application

Run the premium Streamlit dashboard:

```bash
streamlit run app.py
```

## 📊 Using the App

- **Dashboard**: View historical trends and air quality metrics.
- **Predictions**: Input environmental parameters (PM10, SO2, Temp, etc.) and select a model (LSTM, BiLSTM, or GRU) to get a real-time PM2.5 forecast.
- **Model Insights**: view performance comparion between different architectures.

---

**SkyGuard AI - B.Tech Major Project © 2026**
