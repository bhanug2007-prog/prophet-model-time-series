# 🍅 Tomato Price Intelligence

A data-driven platform to analyze, visualize, and predict tomato prices across 10 Indian states using real Agmarknet data.

---

## Final Project Structure

```
tomato-price-intelligence/
│
├── data/
│   ├── tomato_prices.csv              ← Raw data from Agmarknet
│   └── clean_tomato_prices.csv        ← Cleaned dataset (15,485 rows)
│
├── notebooks/
│   ├── data_analysis.ipynb            ← Data cleaning (16 steps) + EDA (6 charts)
│   └── model_training.ipynb           ← Prophet + LSTM training (all 10 states)
│
├── model/
│   ├── prophet_models.pkl             ← All 10 Prophet models (after training)
│   ├── lstm_scalers.pkl               ← All 10 LSTM scalers (after training)
│   └── lstm_<state>.h5                ← LSTM model per state (after training)
│
├── backend/
│   └── app.py                         ← Flask REST API (7 endpoints)
│
├── frontend/
│   ├── index.html                     ← Dashboard UI
│   ├── style.css                      ← Styles
│   └── script.js                      ← Charts + API connection
│
├── requirements.txt                   ← All dependencies
└── README.md
```

---

## Dataset

| Item | Detail |
|---|---|
| Source | Agmarknet (agmarknet.gov.in) |
| Date Range | 2021-03-01 to 2026-03-01 |
| Total Rows | 15,485 |
| States | 10 |
| Columns | Date, State, Arrival, Price, Year, Month |

**10 States:**
Andhra Pradesh, Bihar, Gujarat, Karnataka, Madhya Pradesh,
Maharashtra, Odisha, Tamil Nadu, Telangana, West Bengal

---

## Tech Stack

| Layer | Technology |
|---|---|
| Data Cleaning | Python, Pandas |
| Visualization | Matplotlib, Seaborn |
| Model 1 | Facebook Prophet |
| Model 2 | LSTM (TensorFlow/Keras) |
| Backend | Flask REST API |
| Frontend | HTML, CSS, JavaScript, Chart.js |

---

## Setup & Run

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Train models (Google Colab recommended)
```
1. Open Google Colab (colab.research.google.com)
2. Upload: notebooks/model_training.ipynb
3. Upload: data/clean_tomato_prices.csv (via left sidebar)
4. Runtime → Change runtime type → GPU
5. Run all cells
6. Download model files into model/ folder
```

### Step 3 — Run backend
```bash
cd backend
python app.py
# API running at http://localhost:5000
```

### Step 4 — Open frontend
```
Open frontend/index.html in your browser
```

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | API info |
| `/api/states` | GET | List all 10 states |
| `/api/prices?state=Karnataka` | GET | Price records by state |
| `/api/summary` | GET | State-wise avg/min/max price |
| `/api/trend?state=Karnataka` | GET | Monthly average per state |
| `/api/shocks` | GET | Supply shock events (drop > 20%) |
| `/api/forecast?state=Karnataka` | GET | 60-day Prophet forecast |

---

## Models

| Model | States | Saved As |
|---|---|---|
| Facebook Prophet | All 10 | prophet_models.pkl |
| LSTM | All 10 | lstm_\<state\>.h5 + lstm_scalers.pkl |

---

## Key Features

- Historical price trend across 10 states (2021–2026)
- Monthly harvest season detection
- State-wise price comparison
- Price volatility analysis
- Supply shock detection (price drop > 20%)
- 60-day price forecasting using Prophet
