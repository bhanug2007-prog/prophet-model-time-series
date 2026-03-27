"""
Tomato Price Intelligence — Flask Backend API
=============================================
Dataset columns: Date, State, Arrival, Price, Year, Month
Source: Agmarknet (agmarknet.gov.in)

Endpoints:
  GET  /                              → API info
  GET  /api/states                    → List all 10 states
  GET  /api/prices?state=X&year=Y     → Price records (filter by state/year)
  GET  /api/summary                   → State-wise avg/min/max/std price
  GET  /api/trend?state=X             → Monthly average price per state
  GET  /api/shocks                    → Supply shock events (price drop > 20%)
  GET  /api/forecast?state=X          → 60-day Prophet forecast
"""

from flask import Flask, jsonify, request
from flask_cors import CORS
import pandas as pd
import numpy as np
import os
import joblib

app = Flask(__name__)
CORS(app)

# ── Paths ────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(__file__)
DATA_PATH  = os.path.join(BASE_DIR, 'clean_tomato_prices.csv')
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'prophet_models.pkl')

# ── Load Data ────────────────────────────────────────────────────────
def load_data():
    df = pd.read_csv(DATA_PATH, parse_dates=['Date'])
    return df

# ── Load Prophet Models (only if file exists) ────────────────────────
prophet_models = None
def load_prophet_models():
    global prophet_models
    if prophet_models is None:
        if os.path.exists(MODEL_PATH):
            prophet_models = joblib.load(MODEL_PATH)
            print(f'Prophet models loaded for {len(prophet_models)} states')
        else:
            print('WARNING: prophet_models.pkl not found in model/ folder.')
            print('Run model_training.ipynb first to train models.')
    return prophet_models


# ── Routes ───────────────────────────────────────────────────────────

@app.route('/')
def home():
    return jsonify({
        "project"  : "Tomato Price Intelligence",
        "version"  : "1.0.0",
        "dataset"  : "Agmarknet 2021-2026",
        "states"   : 10,
        "endpoints": [
            "/api/states",
            "/api/prices?state=Karnataka",
            "/api/prices?state=Karnataka&year=2023",
            "/api/summary",
            "/api/trend?state=Karnataka",
            "/api/shocks",
            "/api/forecast?state=Karnataka"
        ]
    })


@app.route('/api/states', methods=['GET'])
def get_states():
    """Return list of all 10 states in the dataset."""
    df     = load_data()
    states = sorted(df['State'].unique().tolist())
    return jsonify({"status": "success", "states": states, "count": len(states)})


@app.route('/api/prices', methods=['GET'])
def get_prices():
    """
    Return price records.
    Optional query params:
      ?state=Karnataka
      ?year=2023
    """
    df    = load_data()
    state = request.args.get('state')
    year  = request.args.get('year')

    if state:
        df = df[df['State'].str.lower() == state.lower()]
    if year:
        df = df[df['Year'] == int(year)]

    df['Date'] = df['Date'].dt.strftime('%Y-%m-%d')
    df = df.sort_values('Date')

    return jsonify({
        "status" : "success",
        "count"  : len(df),
        "data"   : df.to_dict(orient='records')
    })


@app.route('/api/summary', methods=['GET'])
def get_summary():
    """Return state-wise price statistics."""
    df = load_data()

    summary = df.groupby('State')['Price'].agg(
        avg_price = 'mean',
        min_price = 'min',
        max_price = 'max',
        std_price = 'std',
        count     = 'count'
    ).round(2).reset_index()

    summary = summary.sort_values('avg_price', ascending=False)

    return jsonify({
        "status"  : "success",
        "summary" : summary.to_dict(orient='records')
    })


@app.route('/api/trend', methods=['GET'])
def get_trend():
    """Return monthly average price per state."""
    df    = load_data()
    state = request.args.get('state')

    if state:
        df = df[df['State'].str.lower() == state.lower()]

    trend = df.groupby(['State', 'Month'])['Price'].mean().round(2).reset_index()
    trend = trend.sort_values(['State', 'Month'])

    return jsonify({
        "status" : "success",
        "trend"  : trend.to_dict(orient='records')
    })


@app.route('/api/shocks', methods=['GET'])
def get_shocks():
    """
    Detect supply shock events — price drops > 20% in a single day.
    These indicate harvest season supply surges.
    Optional: ?state=Karnataka
    """
    df    = load_data()
    state = request.args.get('state')

    if state:
        df = df[df['State'].str.lower() == state.lower()]

    df = df.sort_values(by=['State', 'Date'])
    df['Price_Change'] = df.groupby('State')['Price'].pct_change()

    shocks = df[df['Price_Change'] < -0.2].copy()
    shocks['Date']         = shocks['Date'].dt.strftime('%Y-%m-%d')
    shocks['Price_Change'] = shocks['Price_Change'].round(4)

    return jsonify({
        "status"       : "success",
        "total_shocks" : len(shocks),
        "shocks"       : shocks[['Date', 'State', 'Price', 'Price_Change']].to_dict(orient='records')
    })


@app.route('/api/forecast', methods=['GET'])
def get_forecast():
    """
    Return 60-day Prophet price forecast for a given state.
    Required: ?state=Karnataka
    Uses trained Prophet model from model/prophet_models.pkl
    """
    state = request.args.get('state')

    if not state:
        return jsonify({"status": "error", "message": "state parameter required. Example: /api/forecast?state=Karnataka"}), 400

    models = load_prophet_models()

    # ── If models not trained yet, return historical average as fallback ──
    if models is None or state not in models:
        df       = load_data()
        df_state = df[df['State'].str.lower() == state.lower()]

        if df_state.empty:
            return jsonify({"status": "error", "message": f"State '{state}' not found"}), 404

        # Fallback: use last 30 days average
        avg_price = df_state['Price'].tail(30).mean()
        last_date = df_state['Date'].max()

        forecast_data = []
        for i in range(1, 61):
            future_date = last_date + pd.Timedelta(days=i)
            forecast_data.append({
                "ds"          : future_date.strftime('%Y-%m-%d'),
                "yhat"        : round(avg_price, 2),
                "yhat_lower"  : round(avg_price * 0.85, 2),
                "yhat_upper"  : round(avg_price * 1.15, 2)
            })

        return jsonify({
            "status"  : "success",
            "state"   : state,
            "model"   : "fallback_average",
            "note"    : "Prophet model not found. Run model_training.ipynb to train.",
            "forecast": forecast_data
        })

    # ── Use trained Prophet model ──────────────────────────────────────
    model    = models[state]
    future   = model.make_future_dataframe(periods=60)
    forecast = model.predict(future)

    # Return only future dates (next 60 days)
    forecast_future = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(60)
    forecast_future['ds']         = forecast_future['ds'].dt.strftime('%Y-%m-%d')
    forecast_future['yhat']       = forecast_future['yhat'].round(2)
    forecast_future['yhat_lower'] = forecast_future['yhat_lower'].round(2)
    forecast_future['yhat_upper'] = forecast_future['yhat_upper'].round(2)

    return jsonify({
        "status"  : "success",
        "state"   : state,
        "model"   : "prophet",
        "days"    : 60,
        "forecast": forecast_future.to_dict(orient='records')
    })


@app.route('/api/predict_module', methods=['POST'])
def predict_module():
    """
    Input JSON:
    {
      "native_state": "Andhra Pradesh",
      "compare_states": ["Karnataka", "Maharashtra"],
      "days": 30
    }
    """
    req = request.get_json() or {}
    native_state = req.get('native_state')
    compare_states = req.get('compare_states', [])
    days = int(req.get('days', 30))

    if not native_state:
        return jsonify({"status": "error", "message": "native_state is required."}), 400

    # Ensure max 5 comparison states
    compare_states = compare_states[:5]
    states_to_process = [native_state] + compare_states

    models = load_prophet_models()
    if models is None:
        return jsonify({"status": "error", "message": "Models not loaded. Run model_training.ipynb to train."}), 500

    df = load_data()
    results = []
    
    # Remove duplicates
    seen = set()
    unique_states = []
    for s in states_to_process:
        if s.lower() not in seen:
            seen.add(s.lower())
            unique_states.append(s)

    for state in unique_states:
        # Find exact case-sensitive state key
        state_key = None
        for k in models.keys():
            if k.lower() == state.lower():
                state_key = k
                break
                
        if not state_key:
            continue
            
        df_state = df[df['State'].str.lower() == state.lower()]
        if df_state.empty:
            continue
            
        # Get latest actual price
        current_price = df_state.sort_values('Date').iloc[-1]['Price']
        
        # Forecast future prices
        model = models[state_key]
        future = model.make_future_dataframe(periods=days)
        forecast = model.predict(future)
        
        forecast_future = forecast.tail(days)
        predicted_prices = forecast_future['yhat'].round(2).tolist()
        
        if not predicted_prices:
            continue
            
        avg_predicted_price = round(sum(predicted_prices) / len(predicted_prices), 2)
        
        # Determine trend
        trend = "increasing" if predicted_prices[-1] > predicted_prices[0] else "decreasing"
        
        # Detect expected price recovery after harvest season
        # E.g., if current price is low but trend is increasing significantly
        expected_recovery = bool(trend == "increasing" and (avg_predicted_price > current_price * 1.1))
        
        results.append({
            "state": state_key,
            "current_price": round(float(current_price), 2),
            "forecast": predicted_prices,
            "average_predicted_price": avg_predicted_price,
            "trend": trend,
            "expected_recovery": expected_recovery
        })

    return jsonify({
        "status": "success",
        "days": days,
        "results": results
    })


@app.route('/analyze', methods=['POST'])
def analyze():
    """
    Input JSON:
    {
      "native_state": "Andhra Pradesh",
      "compare_states": ["Kerala", "Karnataka", "Tamil Nadu"],
      "year_range": "2021-2026"
    }
    """
    req = request.get_json() or {}
    native_state = req.get('native_state')
    compare_states = req.get('compare_states', [])
    year_range = req.get('year_range', '2021-2026')
    forecast_days = int(req.get('days', 30))

    if not native_state:
        return jsonify({"status": "error", "message": "native_state is required."}), 400

    models = load_prophet_models()
    if models is None:
        return jsonify({"status": "error", "message": "Models not loaded. Run training script."}), 500

    df = load_data()
    
    # Helper to find correct case state name
    def get_state_key(s):
        for k in set(models.keys()).union(set(df['State'].unique())):
            if k.lower() == s.lower():
                return k
        return None

    ns_key = get_state_key(native_state)
    if not ns_key:
        return jsonify({"status": "error", "message": f"Native state '{native_state}' not found."}), 404

    # 1. Prediction & Prices
    state_metrics = {}
    
    states_to_process = [ns_key]
    for cs in compare_states:
        cs_key = get_state_key(cs)
        if cs_key:
            states_to_process.append(cs_key)
    
    for state in set(states_to_process):
        df_state = df[df['State'] == state]
        if df_state.empty: continue
        
        latest_dt = df_state['Date'].max()
        current_price = df_state[df_state['Date'] == latest_dt]['Price'].values[0]
        
        predicted_prices = []
        if state in models:
            model = models[state]
            future = model.make_future_dataframe(periods=forecast_days)
            forecast = model.predict(future)
            predicted_prices = forecast['yhat'].tail(forecast_days).round(2).tolist()
            
        trend = "stable"
        if predicted_prices:
            trend = "increasing" if predicted_prices[-1] > predicted_prices[0] else "decreasing"
            
        state_metrics[state] = {
            "current_price": float(current_price),
            "latest_date": latest_dt,
            "forecast_prices": predicted_prices,
            "trend": trend
        }
    
    if ns_key not in state_metrics:
        return jsonify({"status": "error", "message": "Insufficient data for native state."}), 500

    ns_metrics = state_metrics[ns_key]
    ns_current = ns_metrics['current_price']
    ns_trend = ns_metrics['trend']
    
    # 2. Profit Analysis (Market Opportunity)
    profit_analysis = []
    for state, metrics in state_metrics.items():
        if state == ns_key: continue
        
        profit = metrics['current_price'] - ns_current
        profit_analysis.append({
            "from": ns_key,
            "to": state,
            "profit": round(profit, 2),
            "trend_in_target": metrics['trend'],
            "current_price": metrics['current_price']
        })
    
    # Sort profit analysis (highest profit first)
    profit_analysis = sorted(profit_analysis, key=lambda x: x['profit'], reverse=True)
    
    # 3. Supply Shock Detection
    df_ns_all_sorted = df[df['State'] == ns_key].sort_values('Date')
    recent = df_ns_all_sorted.tail(7)
    previous = df_ns_all_sorted.tail(14).head(7)
    
    alerts = {
        "state": ns_key,
        "supply_surge": False,
        "arrival_increase_percent": 0,
        "price_drop_percent": 0,
        "reason": "Market holds normal supply"
    }
    
    if 'Arrival' in df_ns_all_sorted.columns:
        recent_arrival = recent['Arrival'].mean()
        previous_arrival = previous['Arrival'].mean()
        
        # Ensure non-zero denominator
        if previous_arrival == 0 or pd.isna(previous_arrival): 
            previous_arrival = 1
            
        arrival_increase = ((recent_arrival - previous_arrival) / previous_arrival) * 100
        
        recent_price = recent['Price'].mean()
        previous_price = previous['Price'].mean()
        
        if previous_price == 0 or pd.isna(previous_price): 
            previous_price = 1
            
        price_drop = ((previous_price - recent_price) / previous_price) * 100
        
        supply_surge = bool(arrival_increase > 20 and price_drop > 15)
        
        alerts = {
            "state": ns_key,
            "supply_surge": supply_surge,
            "arrival_increase_percent": round(float(arrival_increase), 1),
            "price_drop_percent": round(float(price_drop), 1),
            "reason": "High market arrivals (harvest season)" if supply_surge else "Market holds normal supply"
        }
    # -- NEW KPI: Highest Market Price (only across selected states) --
    filtered_df = df[df['State'].isin(states_to_process)]
    if not filtered_df.empty:
        latest_date = filtered_df['Date'].max()
        latest_df = filtered_df[filtered_df['Date'] == latest_date]
        highest_row = latest_df.loc[latest_df['Price'].idxmax()]
        selected_max_price = highest_row['Price']
        selected_max_state = highest_row['State']
    else:
        selected_max_price = -1
        selected_max_state = ""

    # 4. Smart Recommendation Engine
    future_price_N = ns_metrics['forecast_prices'][-1] if ns_metrics['forecast_prices'] else ns_current
    
    transport_profit = float(selected_max_price - ns_current) if selected_max_price > 0 else 0
    transport_state = selected_max_state if selected_max_state else "None Selected"
    transport_price = float(selected_max_price) if selected_max_price > 0 else 0

    wait_profit = float(future_price_N - ns_current)
    
    if selected_max_price > 0 and future_price_N <= selected_max_price:
        final_rec = "TRANSPORT"
    else:
        final_rec = "WAIT"
        
    recommendation = {
        "options": {
            "transport": {
                "state": transport_state,
                "price": round(transport_price, 2),
                "profit": round(transport_profit, 2)
            },
            "wait": {
                "days": forecast_days,
                "price": round(float(future_price_N), 2),
                "profit": round(wait_profit, 2)
            }
        },
        "recommendation": final_rec
    }
            
    # Seasonality Analysis
    df_ns_all = df[df['State'] == ns_key]
    monthly_avg = df_ns_all.groupby('Month')['Price'].mean().to_dict()
    current_month_dt = df_ns_all.sort_values('Date').iloc[-1]['Date']
    current_month = current_month_dt.month
    avg_hist = monthly_avg.get(current_month, ns_current)
    seasonality_str = "Peak Season Returns" if ns_current > avg_hist else "Normal/Low Season Returns"


    # -- NEW KPI: Pre-calculate 7-Day differences --
    forecast_7 = ns_metrics['forecast_prices'][:7]
    if forecast_7:
        next_7_avg = round(sum(forecast_7) / len(forecast_7), 2)
    else:
        next_7_avg = round(ns_current, 2)
    next_7_diff = next_7_avg - ns_current
    next_7_pct = round((next_7_diff / ns_current) * 100, 2) if ns_current > 0 else 0

    # -- NEW DATA: Year-wise Analysis for dynamic chart --
    start_year = 2021
    end_year = 2026
    if "-" in year_range:
        parts = year_range.split("-")
        if len(parts) == 2 and parts[0].strip().isdigit() and parts[1].strip().isdigit():
            start_year = int(parts[0].strip())
            end_year = int(parts[1].strip())
    else:
        if year_range.strip().isdigit():
            start_year = end_year = int(year_range.strip())
            
    df_ns_ranged = df_ns_all[(df_ns_all['Year'] >= start_year) & (df_ns_all['Year'] <= end_year)]
    year_wise_grouped = df_ns_ranged.groupby(['Year', 'Month'])['Price'].mean().round(2).reset_index()
    
    # Structure mapping to X-Axis Month: "Jan", {"2021": 1500, "2022": 1600}
    month_map = {1:"Jan", 2:"Feb", 3:"Mar", 4:"Apr", 5:"May", 6:"Jun", 7:"Jul", 8:"Aug", 9:"Sep", 10:"Oct", 11:"Nov", 12:"Dec"}
    year_wise_data = []
    
    for month_num in range(1, 13):
        row_data = {"Month": month_map[month_num]}
        month_subset = year_wise_grouped[year_wise_grouped['Month'] == month_num]
        for _, row in month_subset.iterrows():
            row_data[str(int(row['Year']))] = row['Price']
        year_wise_data.append(row_data)

    # 5. Output JSON Construction
    response_data = {
        "price_trend": {
            "state": ns_key,
            "date": ns_metrics['latest_date'].strftime('%Y-%m-%d'),
            "current_price": round(ns_current, 2),
            "trend": ns_trend,
            "next_7_days_avg": next_7_avg,
            "next_7_days_diff": round(next_7_diff, 2),
            "next_7_days_pct": next_7_pct
        },
        "global_highest": {
            "state": selected_max_state,
            "price": round(float(selected_max_price), 2)
        },
        "year_wise_analysis": year_wise_data,
        "seasonality": {
            "current_month": current_month_dt.strftime('%B'),
            "historical_avg": round(float(avg_hist), 2),
            "status": seasonality_str
        },
        "comparison": {
            s: round(m['current_price'], 2) for s, m in state_metrics.items()
        },
        "forecast": {
            s: m['forecast_prices'] for s, m in state_metrics.items()
        },
        "alerts": alerts,
        "recommendation": recommendation,
        "profit_analysis": profit_analysis
    }
    
    return jsonify(response_data)


# ── Run ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("Tomato Price Intelligence API starting...")
    print("Running at: http://localhost:5000")
    load_prophet_models()
    app.run(debug=True, host='0.0.0.0', port=5000)
