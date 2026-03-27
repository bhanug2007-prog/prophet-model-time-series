# Run once
!pip install prophet tensorflow scikit-learn pandas numpy matplotlib joblib

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
import warnings

# Prophet
from prophet import Prophet

# LSTM
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-darkgrid')

# Create model folder
os.makedirs('models', exist_ok=True)

print('All libraries imported successfully')

# ── FOR GOOGLE COLAB ──────────────────────────────────────
# Upload file using left sidebar Files panel, then run:
df = pd.read_csv('clean_tomato_prices.csv', parse_dates=['Date'])

# ── FOR LOCAL MACHINE ──────────────────────────────────────
# df = pd.read_csv('../data/clean_tomato_prices.csv', parse_dates=['Date'])

print('Dataset loaded successfully')
print('Shape      :', df.shape)
print('All States :', sorted(df['State'].unique()))
print('Total States:', df['State'].nunique())
print('Date Range :', df['Date'].min().date(), 'to', df['Date'].max().date())
df.head()

ALL_STATES = sorted(df['State'].unique())

print('Training will happen for these states:')
for i, s in enumerate(ALL_STATES, 1):
    rows = len(df[df['State'] == s])
    print(f'  {i:2}. {s:<25} → {rows} rows')

prophet_models  = {}   # stores trained model for each state
prophet_forecasts = {} # stores forecast for each state
prophet_results = {}   # stores MAE and RMSE for each state

print('Training Prophet for all 10 states...')
print('='*55)

for state in ALL_STATES:

    # ── Prepare data for this state ──────────────────────
    df_state = df[df['State'] == state][['Date', 'Price']].copy()
    df_state = df_state.sort_values('Date').reset_index(drop=True)

    # Prophet needs columns named 'ds' and 'y'
    df_prophet = df_state.rename(columns={'Date': 'ds', 'Price': 'y'})

    # ── Initialize and train Prophet ─────────────────────
    model = Prophet(
        daily_seasonality  = False,
        weekly_seasonality = True,
        yearly_seasonality = True,
        seasonality_mode   = 'additive'
    )
    model.fit(df_prophet)

    # ── Forecast next 60 days ────────────────────────────
    future   = model.make_future_dataframe(periods=60)
    forecast = model.predict(future)

    # ── Evaluate on training data ────────────────────────
    eval_df = forecast[['ds', 'yhat']].merge(df_prophet[['ds', 'y']], on='ds').dropna()
    mae  = mean_absolute_error(eval_df['y'], eval_df['yhat'])
    rmse = np.sqrt(mean_squared_error(eval_df['y'], eval_df['yhat']))

    # ── Store results ────────────────────────────────────
    prophet_models[state]    = model
    prophet_forecasts[state] = forecast
    prophet_results[state]   = {'MAE': round(mae, 2), 'RMSE': round(rmse, 2)}

    print(f'  {state:<25} | MAE = Rs.{mae:7.1f} | RMSE = Rs.{rmse:7.1f} | Done')

print('='*55)
print('Prophet training complete for all 10 states!')

results_df = pd.DataFrame(prophet_results).T
results_df.index.name = 'State'
results_df = results_df.sort_values('MAE')

print('='*45)
print('  PROPHET RESULTS — ALL 10 STATES')
print('='*45)
print(results_df.to_string())
print(f'\nAverage MAE  across all states: Rs. {results_df["MAE"].mean():.2f}')
print(f'Average RMSE across all states: Rs. {results_df["RMSE"].mean():.2f}')
print(f'\nBest state  (lowest MAE): {results_df["MAE"].idxmin()}')
print(f'Worst state (highest MAE): {results_df["MAE"].idxmax()}')

fig, axes = plt.subplots(5, 2, figsize=(16, 30))
axes = axes.flatten()

for i, state in enumerate(ALL_STATES):
    forecast = prophet_forecasts[state]
    df_state = df[df['State'] == state].sort_values('Date')

    axes[i].plot(df_state['Date'], df_state['Price'],
                 label='Actual', color='#2d6a4f', linewidth=1.5)
    axes[i].plot(pd.to_datetime(forecast['ds']), forecast['yhat'],
                 label='Forecast', color='#e63946', linewidth=1.5, linestyle='--')
    axes[i].fill_between(pd.to_datetime(forecast['ds']),
                          forecast['yhat_lower'], forecast['yhat_upper'],
                          alpha=0.15, color='#e63946')
    axes[i].set_title(f'{state}  |  MAE: Rs.{prophet_results[state]["MAE"]}',
                      fontsize=10, fontweight='bold')
    axes[i].set_ylabel('Price (Rs./Quintal)', fontsize=8)
    axes[i].legend(fontsize=8)
    axes[i].tick_params(axis='x', rotation=30, labelsize=7)

plt.suptitle('Prophet Forecast — All 10 States (60 Days Ahead)',
             fontsize=15, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('models/prophet_all_states_forecast.png', dpi=120, bbox_inches='tight')
plt.show()
print('Saved: models/prophet_all_states_forecast.png')

joblib.dump(prophet_models, 'models/prophet_models.pkl')

print('Saved: models/prophet_models.pkl')
print(f'Contains Prophet models for {len(prophet_models)} states:')
for state in prophet_models:
    print(f'  - {state}')

SEQ_LENGTH = 30  # use past 30 days to predict next day

def create_sequences(data, seq_length=30):
    """
    Sliding window: takes 30 days as input, predicts day 31.
    X = [day1..day30]  →  y = day31
    X = [day2..day31]  →  y = day32
    """
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i : i + seq_length])
        y.append(data[i + seq_length])
    return np.array(X), np.array(y)


def build_lstm_model(seq_length):
    """
    Builds LSTM model architecture.
    Same architecture used for every state.
    """
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(seq_length, 1)),
        LSTM(32),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model


print('Helper functions defined')

lstm_models  = {}   # stores trained LSTM model for each state
lstm_scalers = {}   # stores MinMaxScaler for each state
lstm_results = {}   # stores MAE and RMSE for each state
lstm_history = {}   # stores training history for each state

print('Training LSTM for all 10 states...')
print('='*55)

for state in ALL_STATES:
    print(f'\n  Training LSTM: {state}')

    # ── Prepare data ──────────────────────────────────────
    df_state = df[df['State'] == state].copy()
    df_state = df_state.sort_values('Date').reset_index(drop=True)
    data = df_state['Price'].values.reshape(-1, 1)

    # ── Scale data to 0–1 ─────────────────────────────────
    # Each state has its own scaler (different price ranges)
    scaler = MinMaxScaler(feature_range=(0, 1))
    data_scaled = scaler.fit_transform(data)

    # ── Create sequences ──────────────────────────────────
    X, y = create_sequences(data_scaled, SEQ_LENGTH)

    # ── Split 80% train / 20% test ────────────────────────
    split   = int(0.8 * len(X))
    X_train = X[:split]
    X_test  = X[split:]
    y_train = y[:split]
    y_test  = y[split:]

    print(f'    Rows: {len(data)} | Train: {len(X_train)} | Test: {len(X_test)}')

    # ── Build and train LSTM ──────────────────────────────
    model = build_lstm_model(SEQ_LENGTH)

    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    )

    history = model.fit(
        X_train, y_train,
        epochs          = 20,
        batch_size      = 32,
        validation_data = (X_test, y_test),
        callbacks       = [early_stop],
        verbose         = 0   # silent training
    )

    # ── Predict and inverse transform ─────────────────────
    predictions      = model.predict(X_test, verbose=0)
    pred_actual      = scaler.inverse_transform(predictions)
    y_test_actual    = scaler.inverse_transform(y_test)

    # ── Evaluate ──────────────────────────────────────────
    mae  = mean_absolute_error(y_test_actual, pred_actual)
    rmse = np.sqrt(mean_squared_error(y_test_actual, pred_actual))

    # ── Store everything ──────────────────────────────────
    lstm_models[state]  = model
    lstm_scalers[state] = scaler
    lstm_results[state] = {'MAE': round(mae, 2), 'RMSE': round(rmse, 2)}
    lstm_history[state] = history

    print(f'    MAE = Rs.{mae:.1f} | RMSE = Rs.{rmse:.1f} | Done')

print('\n' + '='*55)
print('LSTM training complete for all 10 states!')

lstm_results_df = pd.DataFrame(lstm_results).T
lstm_results_df.index.name = 'State'
lstm_results_df = lstm_results_df.sort_values('MAE')

print('='*45)
print('  LSTM RESULTS — ALL 10 STATES')
print('='*45)
print(lstm_results_df.to_string())
print(f'\nAverage MAE  across all states: Rs. {lstm_results_df["MAE"].mean():.2f}')
print(f'Average RMSE across all states: Rs. {lstm_results_df["RMSE"].mean():.2f}')
print(f'\nBest state  (lowest MAE): {lstm_results_df["MAE"].idxmin()}')
print(f'Worst state (highest MAE): {lstm_results_df["MAE"].idxmax()}')

fig, axes = plt.subplots(5, 2, figsize=(14, 22))
axes = axes.flatten()

for i, state in enumerate(ALL_STATES):
    h = lstm_history[state]
    axes[i].plot(h.history['loss'],     label='Train Loss', color='#e63946', linewidth=2)
    axes[i].plot(h.history['val_loss'], label='Val Loss',   color='#457b9d', linewidth=2)
    axes[i].set_title(f'{state}  |  MAE: Rs.{lstm_results[state]["MAE"]}',
                      fontsize=10, fontweight='bold')
    axes[i].set_xlabel('Epoch', fontsize=8)
    axes[i].set_ylabel('MSE Loss', fontsize=8)
    axes[i].legend(fontsize=8)

plt.suptitle('LSTM Training Loss — All 10 States',
             fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('models/lstm_training_loss_all_states.png', dpi=120, bbox_inches='tight')
plt.show()
print('Saved: models/lstm_training_loss_all_states.png')

# Save all scalers
joblib.dump(lstm_scalers, 'models/lstm_scalers.pkl')
print('Saved: models/lstm_scalers.pkl')

# Save each LSTM model separately
for state, model in lstm_models.items():
    filename = state.lower().replace(' ', '_')
    model.save(f'models/lstm_{filename}.h5')
    print(f'Saved: models/lstm_{filename}.h5')

print(f'\nAll {len(lstm_models)} LSTM models saved successfully')

comparison_rows = []
for state in ALL_STATES:
    comparison_rows.append({
        'State'        : state,
        'Prophet MAE'  : prophet_results[state]['MAE'],
        'LSTM MAE'     : lstm_results[state]['MAE'],
        'Prophet RMSE' : prophet_results[state]['RMSE'],
        'LSTM RMSE'    : lstm_results[state]['RMSE'],
        'Winner'       : 'Prophet' if prophet_results[state]['MAE'] <= lstm_results[state]['MAE'] else 'LSTM'
    })

comparison_df = pd.DataFrame(comparison_rows).set_index('State')

print('='*75)
print('  PROPHET vs LSTM — ALL 10 STATES COMPARISON')
print('='*75)
print(comparison_df.to_string())
print()
print(f'Prophet wins in: {(comparison_df["Winner"]=="Prophet").sum()} states')
print(f'LSTM wins in   : {(comparison_df["Winner"]=="LSTM").sum()} states')
print()
print(f'Overall Avg Prophet MAE : Rs. {comparison_df["Prophet MAE"].mean():.2f}')
print(f'Overall Avg LSTM MAE    : Rs. {comparison_df["LSTM MAE"].mean():.2f}')

x      = np.arange(len(ALL_STATES))
width  = 0.35

prophet_maes = [prophet_results[s]['MAE'] for s in ALL_STATES]
lstm_maes    = [lstm_results[s]['MAE']    for s in ALL_STATES]

fig, ax = plt.subplots(figsize=(14, 6))

bars1 = ax.bar(x - width/2, prophet_maes, width, label='Prophet MAE', color='#e63946', alpha=0.85)
bars2 = ax.bar(x + width/2, lstm_maes,    width, label='LSTM MAE',    color='#457b9d', alpha=0.85)

ax.set_title('Prophet vs LSTM — MAE Comparison (All 10 States)',
             fontsize=13, fontweight='bold')
ax.set_ylabel('MAE (Rs./Quintal)')
ax.set_xlabel('State')
ax.set_xticks(x)
ax.set_xticklabels(ALL_STATES, rotation=35, ha='right', fontsize=9)
ax.legend(fontsize=10)

plt.tight_layout()
plt.savefig('models/model_comparison_all_states.png', dpi=150, bbox_inches='tight')
plt.show()
print('Saved: models/model_comparison_all_states.png')

# Run this only in Google Colab to download all model files
from google.colab import files

files.download('models/prophet_models.pkl')
files.download('models/lstm_scalers.pkl')

for state in ALL_STATES:
    filename = state.lower().replace(' ', '_')
    files.download(f'models/lstm_{filename}.h5')

print('All model files downloaded!')
print('Put them inside your project model/ folder')

print('='*55)
print('  TRAINING COMPLETE — ALL 10 STATES')
print('='*55)
print()
print('Files saved in models/ folder:')
print('  prophet_models.pkl                ← All 10 Prophet models')
print('  lstm_scalers.pkl                  ← All 10 LSTM scalers')
print('  lstm_andhra_pradesh.h5            ← LSTM for Andhra Pradesh')
print('  lstm_bihar.h5                     ← LSTM for Bihar')
print('  lstm_gujarat.h5                   ← LSTM for Gujarat')
print('  lstm_karnataka.h5                 ← LSTM for Karnataka')
print('  lstm_madhya_pradesh.h5            ← LSTM for Madhya Pradesh')
print('  lstm_maharashtra.h5               ← LSTM for Maharashtra')
print('  lstm_odisha.h5                    ← LSTM for Odisha')
print('  lstm_tamil_nadu.h5                ← LSTM for Tamil Nadu')
print('  lstm_telangana.h5                 ← LSTM for Telangana')
print('  lstm_west_bengal.h5               ← LSTM for West Bengal')
print()
print('Charts saved:')
print('  prophet_all_states_forecast.png')
print('  lstm_training_loss_all_states.png')
print('  model_comparison_all_states.png')
print()
print('Next Step:')
print('  Put model files in project model/ folder')
print('  Connect prophet_models.pkl to Flask API')

