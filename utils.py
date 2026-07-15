import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def add_seasonal_features(df_panel):
    df = df_panel.copy()
    
    # Add calendar features
    df['month'] = df.index.month
    df['day'] = df.index.day
    df['day_of_year'] = df.index.dayofyear
    df['day_of_week'] = df.index.dayofweek
    df['week_of_year'] = df.index.isocalendar().week.astype(int)

    # Add sin and cos encoding to catch seasonlity inside de time series
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365.25)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365.25)
    
    df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    df['week_sin'] = np.sin(2 * np.pi * df['week_of_year'] / 52)
    df['week_cos'] = np.cos(2 * np.pi * df['week_of_year'] / 52)

    # Some other indicators
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['is_month_start'] = df.index.is_month_start.astype(int)
    df['is_month_end'] = df.index.is_month_end.astype(int)
    
    cols_to_drop = ['month', 'day', 'day_of_year', 'day_of_week', 'week_of_year']
    return df.drop(cols_to_drop, axis=1)

def prediction(n_forecast, model, scaler, feature_names, department_desc_code, target_idx, cols_to_use, seq_length, valid_scaled, valid_raw):
    preds_scaled = []
    current_date = valid_raw.index[seq_length-1]
    X = valid_scaled[0:seq_length, cols_to_use][np.newaxis, :, :]
    for _ in range(n_forecast):
        y_pred_scaled = model.predict(X, verbose=0) 
        preds_scaled.append(y_pred_scaled[0, 0])
        current_date = current_date + pd.Timedelta(days=1)
        row_map = {col: 0.0 for col in feature_names}
        row_map['month_sin'] = np.sin(2 * np.pi * current_date.month / 12)
        row_map['month_cos'] = np.cos(2 * np.pi * current_date.month / 12)
        row_map['day_sin'] = np.sin(2 * np.pi * current_date.dayofyear / 365.25)
        row_map['day_cos'] = np.cos(2 * np.pi * current_date.dayofyear / 365.25)
        row_map['dow_sin'] = np.sin(2 * np.pi * current_date.dayofweek / 7)
        row_map['dow_cos'] = np.cos(2 * np.pi * current_date.dayofweek / 7)
        week_of_year = current_date.isocalendar().week
        row_map['week_sin'] = np.sin(2 * np.pi * week_of_year / 52)
        row_map['week_cos'] = np.cos(2 * np.pi * week_of_year / 52)
        row_map['is_weekend'] = 1 if current_date.dayofweek >= 5 else 0
        row_map['is_month_start'] = 1 if current_date.is_month_start else 0
        row_map['is_month_end'] = 1 if current_date.is_month_end else 0
        row_map[department_desc_code] = y_pred_scaled[0, 0]
        new_row = np.array([row_map[feature_names[i]] for i in cols_to_use])
        new_entry = new_row[np.newaxis, np.newaxis, :]  # shape = (1,1,n_features)
        X = np.concatenate([X[:, 1:, :], new_entry], axis=1)
        dummy = np.zeros((len(preds_scaled), len(feature_names)))
        dummy[:, target_idx] = preds_scaled
        preds = scaler.inverse_transform(dummy)[:, target_idx]

    return preds

def plot_prediction(valid_raw, seq_length, n_forecast, preds, department_desc_code, name):
    # La dernière semaine observée dans valid utilisée comme input
    start_forecast_date = valid_raw.index[seq_length]

    # Index hebdomadaire cohérent avec ton resample W-MON
    forecast_index = pd.date_range(
        start=start_forecast_date,
        periods=n_forecast,
        freq="D"
    )

    Y_pred = pd.Series(
        np.round(preds),
        index=forecast_index
    )

    fig, ax = plt.subplots(figsize=(10, 4))

    # Données réelles
    valid_raw[department_desc_code].plot(label="True dayly demand", marker="o", ax=ax)

    # Forecast
    Y_pred.plot(label=f"Forecast ({n_forecast} days)", marker="x", color="red", ax=ax)

    # Ligne séparation historique / forecast
    ax.axvline(valid_raw.index[seq_length-1],
            color="black",
            linestyle="--",
            label="Forecast start")

    ax.set_title(f"Dayly Demand Forecast -{department_desc_code}- for {name}")
    ax.set_xlabel("Day")
    ax.set_ylabel("Dayly Quantity")
    ax.grid(True)

    plt.legend()
    plt.show()