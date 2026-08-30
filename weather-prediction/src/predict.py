"""
predict.py
-----------
Loads the trained model from outputs/model.joblib and forecasts temperature
for the next N days beyond the end of the dataset, using an iterative
(recursive) forecasting approach: each day's prediction becomes a lag
feature for predicting the following day.

Note: humidity/wind/pressure for future days are approximated using their
historical seasonal (day-of-year) averages, since their true future values
are unknown. This is a common, reasonable approach for short-horizon
weather forecasting demos.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

DATA_PATH = "data/weather_data.csv"
MODEL_PATH = "outputs/model.joblib"
OUT_DIR = "outputs"
FORECAST_DAYS = 14


def load_data(path=DATA_PATH):
    df = pd.read_csv(path, parse_dates=["date"])
    return df.sort_values("date").reset_index(drop=True)


def seasonal_average_lookup(df):
    """Average humidity/wind/pressure by day-of-year, used to fill in future exogenous features."""
    tmp = df.copy()
    tmp["day_of_year"] = tmp["date"].dt.dayofyear
    return tmp.groupby("day_of_year")[["humidity", "wind_speed", "pressure"]].mean()


def forecast_future(df, model_bundle, n_days=FORECAST_DAYS):
    model = model_bundle["model"]
    feature_cols = model_bundle["feature_cols"]

    seasonal_avg = seasonal_average_lookup(df)
    last_known = df.tail(3)["temperature"].tolist()  # [t-2, t-1, t] most recent 3 temps
    last_date = df["date"].max()

    forecasts = []
    lag1, lag2, lag3 = last_known[-1], last_known[-2], last_known[-3]

    for i in range(1, n_days + 1):
        future_date = last_date + pd.Timedelta(days=i)
        doy = future_date.dayofyear
        doy_sin = np.sin(2 * np.pi * doy / 365.25)
        doy_cos = np.cos(2 * np.pi * doy / 365.25)

        seasonal_row = seasonal_avg.loc[doy] if doy in seasonal_avg.index else seasonal_avg.mean()
        row = {
            "humidity": seasonal_row["humidity"],
            "wind_speed": seasonal_row["wind_speed"],
            "pressure": seasonal_row["pressure"],
            "doy_sin": doy_sin,
            "doy_cos": doy_cos,
            "temp_lag_1": lag1,
            "temp_lag_2": lag2,
            "temp_lag_3": lag3,
        }
        X_future = pd.DataFrame([row])[feature_cols]
        pred_temp = model.predict(X_future)[0]

        forecasts.append({"date": future_date, "predicted_temperature": round(pred_temp, 2)})

        # shift lags forward for the next iteration
        lag3, lag2, lag1 = lag2, lag1, pred_temp

    return pd.DataFrame(forecasts)


def main():
    df = load_data()
    model_bundle = joblib.load(MODEL_PATH)
    print(f"Loaded model: {model_bundle['name']}")

    forecast_df = forecast_future(df, model_bundle, n_days=FORECAST_DAYS)
    forecast_df.to_csv(f"{OUT_DIR}/future_forecast.csv", index=False)
    print(f"\nForecast for next {FORECAST_DAYS} days:")
    print(forecast_df.to_string(index=False))

    # Plot recent history + forecast
    recent = df.tail(60)
    plt.figure(figsize=(14, 5))
    plt.plot(recent["date"], recent["temperature"], label="Recent actual temperature", color="steelblue")
    plt.plot(forecast_df["date"], forecast_df["predicted_temperature"],
              label="Forecast", color="crimson", marker="o", linestyle="--")
    plt.axvline(df["date"].max(), color="gray", linestyle=":", label="Forecast start")
    plt.title(f"{FORECAST_DAYS}-Day Temperature Forecast")
    plt.xlabel("Date")
    plt.ylabel("Temperature (°C)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/08_future_forecast.png", dpi=150)
    plt.close()

    print("\nSaved forecast -> outputs/future_forecast.csv")
    print("Saved plot -> outputs/08_future_forecast.png")


if __name__ == "__main__":
    main()
