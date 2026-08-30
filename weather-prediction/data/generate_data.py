"""
generate_data.py
-----------------
Generates a realistic synthetic daily weather dataset (temperature, humidity,
wind speed, and pressure) spanning several years. This stands in for a real
historical weather dataset so the project runs out-of-the-box.

To use REAL data instead, replace data/weather_data.csv with a dataset from:
  - NOAA Climate Data Online: https://www.ncdc.noaa.gov/cdo-web/
  - Kaggle "Historical Weather" datasets
  - Open-Meteo Historical API: https://open-meteo.com/en/docs/historical-weather-api
As long as the CSV has a `date` column and a `temperature` column (in the
same units), the rest of the pipeline (analysis + model training) will work
unchanged.
"""

import numpy as np
import pandas as pd

def generate_weather_data(start_date="2018-01-01", end_date="2024-12-31", seed=42):
    rng = np.random.default_rng(seed)

    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    n = len(dates)
    day_of_year = dates.dayofyear.values

    # --- Temperature ---
    # Seasonal sinusoidal pattern (annual cycle) + slow long-term warming trend
    # + weekly-scale autocorrelated noise (simulated with a random walk) + daily noise
    annual_cycle = 15 * np.sin(2 * np.pi * (day_of_year - 80) / 365.25)
    base_temp = 20  # average baseline temperature (deg C)
    trend = np.linspace(0, 1.2, n)  # gentle warming trend over the period

    # autocorrelated noise so consecutive days aren't independent
    ar_noise = np.zeros(n)
    for i in range(1, n):
        ar_noise[i] = 0.7 * ar_noise[i - 1] + rng.normal(0, 1.3)

    daily_noise = rng.normal(0, 1.0, n)
    temperature = base_temp + annual_cycle + trend + ar_noise + daily_noise
    temperature = np.round(temperature, 1)

    # --- Humidity (%) --- inversely related to temperature swings, bounded 20-100
    humidity = 70 - 0.6 * annual_cycle + rng.normal(0, 5, n)
    humidity = np.clip(humidity, 20, 100).round(1)

    # --- Wind speed (km/h) --- mildly seasonal, always positive
    wind_speed = 12 + 3 * np.sin(2 * np.pi * (day_of_year - 30) / 365.25) + rng.normal(0, 2.5, n)
    wind_speed = np.clip(wind_speed, 0, None).round(1)

    # --- Atmospheric pressure (hPa) --- slow variation around 1013 hPa
    pressure = 1013 + 5 * np.sin(2 * np.pi * (day_of_year - 200) / 365.25) + rng.normal(0, 3, n)
    pressure = pressure.round(1)

    df = pd.DataFrame({
        "date": dates,
        "temperature": temperature,
        "humidity": humidity,
        "wind_speed": wind_speed,
        "pressure": pressure,
    })
    return df


if __name__ == "__main__":
    df = generate_weather_data()
    df.to_csv("data/weather_data.csv", index=False)
    print(f"Generated {len(df)} rows -> data/weather_data.csv")
    print(df.head())
