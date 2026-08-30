"""
train_model.py
----------------
Builds time-aware features from the weather dataset and trains regression
models to predict next-day temperature. Compares a simple Linear Regression
baseline against a Random Forest Regressor, evaluates both on a held-out
(chronological) test set, and saves the best model to outputs/model.joblib.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = "data/weather_data.csv"
OUT_DIR = "outputs"


def load_data(path=DATA_PATH):
    df = pd.read_csv(path, parse_dates=["date"])
    return df.sort_values("date").reset_index(drop=True)


def build_features(df, n_lags=3):
    """
    Create time series features for next-day temperature prediction:
      - lag features (previous n days' temperature)
      - cyclical day-of-year encoding (captures seasonality smoothly)
      - other same-day weather variables as predictors
    Target: next day's temperature (temperature shifted by -1)
    """
    df = df.copy()
    df["day_of_year"] = df["date"].dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)

    for lag in range(1, n_lags + 1):
        df[f"temp_lag_{lag}"] = df["temperature"].shift(lag)

    df["target_next_day_temp"] = df["temperature"].shift(-1)

    df = df.dropna().reset_index(drop=True)
    return df


def chronological_split(df, test_ratio=0.15):
    split_idx = int(len(df) * (1 - test_ratio))
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    return train_df, test_df


def evaluate(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"\n--- {name} ---")
    print(f"MAE:  {mae:.3f} °C")
    print(f"RMSE: {rmse:.3f} °C")
    print(f"R^2:  {r2:.3f}")
    return {"model": name, "MAE": mae, "RMSE": rmse, "R2": r2}


def main():
    df = load_data()
    feat_df = build_features(df, n_lags=3)

    feature_cols = [
        "humidity", "wind_speed", "pressure",
        "doy_sin", "doy_cos",
        "temp_lag_1", "temp_lag_2", "temp_lag_3",
    ]
    target_col = "target_next_day_temp"

    train_df, test_df = chronological_split(feat_df, test_ratio=0.15)

    X_train, y_train = train_df[feature_cols], train_df[target_col]
    X_test, y_test = test_df[feature_cols], test_df[target_col]

    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    # --- Model 1: Linear Regression (baseline) ---
    lin_model = LinearRegression()
    lin_model.fit(X_train, y_train)
    lin_preds = lin_model.predict(X_test)
    lin_metrics = evaluate("Linear Regression", y_test, lin_preds)

    # --- Model 2: Random Forest Regressor ---
    rf_model = RandomForestRegressor(
        n_estimators=300, max_depth=8, random_state=42, n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)
    rf_metrics = evaluate("Random Forest Regressor", y_test, rf_preds)

    # Pick the best model by RMSE
    results = pd.DataFrame([lin_metrics, rf_metrics])
    results.to_csv(f"{OUT_DIR}/model_comparison.csv", index=False)
    print("\n=== Model comparison ===")
    print(results)

    best_row = results.loc[results["RMSE"].idxmin()]
    best_model = rf_model if best_row["model"] == "Random Forest Regressor" else lin_model
    best_preds = rf_preds if best_row["model"] == "Random Forest Regressor" else lin_preds
    print(f"\nBest model: {best_row['model']}")

    joblib.dump(
        {"model": best_model, "feature_cols": feature_cols, "name": best_row["model"]},
        f"{OUT_DIR}/model.joblib",
    )

    # --- Plot: Actual vs Predicted on test set ---
    plt.figure(figsize=(14, 5))
    plt.plot(test_df["date"], y_test.values, label="Actual", linewidth=1.5)
    plt.plot(test_df["date"], best_preds, label=f"Predicted ({best_row['model']})", linewidth=1.5, alpha=0.8)
    plt.title("Actual vs Predicted Next-Day Temperature (Test Set)")
    plt.xlabel("Date")
    plt.ylabel("Temperature (°C)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/06_actual_vs_predicted.png", dpi=150)
    plt.close()

    # --- Plot: Model comparison bar chart ---
    plt.figure(figsize=(7, 5))
    plt.bar(results["model"], results["RMSE"], color=["steelblue", "darkorange"])
    plt.title("Model Comparison: RMSE (lower is better)")
    plt.ylabel("RMSE (°C)")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/07_model_comparison.png", dpi=150)
    plt.close()

    print("\nSaved model -> outputs/model.joblib")
    print("Saved plots -> outputs/06_actual_vs_predicted.png, outputs/07_model_comparison.png")


if __name__ == "__main__":
    main()
