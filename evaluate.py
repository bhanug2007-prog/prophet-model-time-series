import pandas as pd
import numpy as np
import joblib
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import load_model

def mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

print("Loading data...")
df = pd.read_csv('clean_tomato_prices.csv', parse_dates=['Date'])
states = sorted(df['State'].unique())

print("Loading Prophet models...")
prophet_models = joblib.load('model/prophet_models.pkl')

print("Loading LSTM scalers...")
lstm_scalers = joblib.load('model/lstm_scalers.pkl')

results = []

SEQ_LENGTH = 30
def create_sequences(data, seq_length=30):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i : i + seq_length])
        y.append(data[i + seq_length])
    return np.array(X), np.array(y)

for state in states:
    # Get state data
    df_state = df[df['State'] == state].copy()
    df_state = df_state.sort_values('Date').reset_index(drop=True)
    
    # 80/20 test split (to evaluate identically to LSTM)
    # The LSTM test set uses 20% of sequences. The sequence calculation loses SEQ_LENGTH rows.
    # To match exactly:
    data = df_state['Price'].values.reshape(-1, 1)
    
    if state in lstm_scalers:
        scaler = lstm_scalers[state]
        data_scaled = scaler.transform(data)
        X, y = create_sequences(data_scaled, SEQ_LENGTH)
        split_idx = int(0.8 * len(X))
        
        X_test = X[split_idx:]
        y_test_scaled = y[split_idx:]
        
        # LSTM test evaluation
        filename = state.lower().replace(' ', '_')
        model_l_path = f'model/lstm_{filename}.h5'
        
        if os.path.exists(model_l_path):
            model_l = load_model(model_l_path, compile=False)
            preds_scaled = model_l.predict(X_test, verbose=0)
            
            y_pred_l = scaler.inverse_transform(preds_scaled).flatten()
            y_test_l = scaler.inverse_transform(y_test_scaled.reshape(-1, 1)).flatten()
            
            mae_l = mean_absolute_error(y_test_l, y_pred_l)
            rmse_l = np.sqrt(mean_squared_error(y_test_l, y_pred_l))
            mape_l = mape(y_test_l, y_pred_l)
        else:
            mae_l, rmse_l, mape_l = np.nan, np.nan, np.nan
            y_test_l = [] # to avoid crash
            
        # Prophet evaluation (on the SAME exact test dates!)
        # The true dates corresponding to y_test are df_state's dates starting from row (SEQ_LENGTH + split_idx)
        start_test_idx = SEQ_LENGTH + split_idx
        df_test_p = df_state.iloc[start_test_idx:].copy()
        
        model_p = prophet_models[state]
        # Predict 
        forecast_p = model_p.predict(df_test_p[['Date']].rename(columns={'Date':'ds'}))
        y_test_p = df_test_p['Price'].values
        y_pred_p = forecast_p['yhat'].values
        
        mae_p = mean_absolute_error(y_test_p, y_pred_p)
        rmse_p = np.sqrt(mean_squared_error(y_test_p, y_pred_p))
        mape_p = mape(y_test_p, y_pred_p)
    else:
        continue
        
    results.append({
        'State': state,
        'Prophet_MAE': mae_p, 'Prophet_RMSE': rmse_p, 'Prophet_MAPE': mape_p,
        'LSTM_MAE': mae_l, 'LSTM_RMSE': rmse_l, 'LSTM_MAPE': mape_l
    })

res_df = pd.DataFrame(results)
print("\n--- EVALUATION RESULTS ---")
print(res_df.to_string())

# Calculate averages
avg_p_mae = res_df['Prophet_MAE'].mean()
avg_p_rmse = res_df['Prophet_RMSE'].mean()
avg_p_mape = res_df['Prophet_MAPE'].mean()

avg_l_mae = res_df['LSTM_MAE'].mean()
avg_l_rmse = res_df['LSTM_RMSE'].mean()
avg_l_mape = res_df['LSTM_MAPE'].mean()

print(f"\nAverage Prophet: MAE={avg_p_mae:.2f}, RMSE={avg_p_rmse:.2f}, MAPE={avg_p_mape:.2f}%")
print(f"Average LSTM: MAE={avg_l_mae:.2f}, RMSE={avg_l_rmse:.2f}, MAPE={avg_l_mape:.2f}%")

# Supply Shock Validation
print("\n--- SUPPLY SHOCK VALIDATION ---")
df['Price_Change'] = df.groupby('State')['Price'].pct_change()
shocks = df[df['Price_Change'] < -0.2].copy()
print(f"Total supply shock events found in dataset: {len(shocks)}")
if len(shocks) > 0:
    for i in range(1):
        sample = shocks.iloc[i]
        print(f"Example: {sample['Date'].strftime('%B %Y')} -> {sample['State']} -> Price drop of {sample['Price_Change']*100:.1f}%")
