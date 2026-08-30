"""
data_analysis.py
------------------
Exploratory Data Analysis (EDA) on the historical weather dataset.
Produces summary statistics and saves plots to the outputs/ folder:
  1. Daily temperature over time with a 30-day rolling average
  2. Monthly average temperature (seasonality)
  3. Yearly average temperature (long-term trend)
  4. Correlation heatmap between weather variables
  5. Seasonal decomposition (trend / seasonality / residual)
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose

DATA_PATH = "data/weather_data.csv"
OUT_DIR = "outputs"

sns.set_theme(style="whitegrid")


def load_data(path=DATA_PATH):
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def basic_summary(df):
    print("=== Dataset shape ===")
    print(df.shape)
    print("\n=== First rows ===")
    print(df.head())
    print("\n=== Summary statistics ===")
    print(df.describe())
    print("\n=== Missing values ===")
    print(df.isna().sum())


def plot_daily_with_rolling_avg(df):
    df = df.copy()
    df["rolling_30d"] = df["temperature"].rolling(window=30).mean()

    plt.figure(figsize=(14, 5))
    plt.plot(df["date"], df["temperature"], alpha=0.3, label="Daily temperature")
    plt.plot(df["date"], df["rolling_30d"], color="crimson", linewidth=2, label="30-day rolling average")
    plt.title("Daily Temperature Over Time")
    plt.xlabel("Date")
    plt.ylabel("Temperature (°C)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/01_daily_temperature_trend.png", dpi=150)
    plt.close()


def plot_monthly_seasonality(df):
    df = df.copy()
    df["month"] = df["date"].dt.month
    monthly_avg = df.groupby("month")["temperature"].mean()

    plt.figure(figsize=(10, 5))
    monthly_avg.plot(kind="bar", color="steelblue")
    plt.title("Average Temperature by Month (Seasonality)")
    plt.xlabel("Month")
    plt.ylabel("Average Temperature (°C)")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/02_monthly_seasonality.png", dpi=150)
    plt.close()


def plot_yearly_trend(df):
    df = df.copy()
    df["year"] = df["date"].dt.year
    yearly_avg = df.groupby("year")["temperature"].mean()

    plt.figure(figsize=(8, 5))
    yearly_avg.plot(kind="line", marker="o", color="darkgreen")
    plt.title("Average Yearly Temperature (Long-Term Trend)")
    plt.xlabel("Year")
    plt.ylabel("Average Temperature (°C)")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/03_yearly_trend.png", dpi=150)
    plt.close()


def plot_correlation_heatmap(df):
    corr = df[["temperature", "humidity", "wind_speed", "pressure"]].corr()
    plt.figure(figsize=(6, 5))
    sns.heatmap(corr, annot=True, cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation Between Weather Variables")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/04_correlation_heatmap.png", dpi=150)
    plt.close()


def plot_seasonal_decomposition(df):
    series = df.set_index("date")["temperature"].asfreq("D").interpolate()
    result = seasonal_decompose(series, model="additive", period=365)

    fig = result.plot()
    fig.set_size_inches(12, 8)
    plt.tight_layout()
    fig.savefig(f"{OUT_DIR}/05_seasonal_decomposition.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    df = load_data()
    basic_summary(df)
    plot_daily_with_rolling_avg(df)
    plot_monthly_seasonality(df)
    plot_yearly_trend(df)
    plot_correlation_heatmap(df)
    plot_seasonal_decomposition(df)
    print("\nAll EDA plots saved to outputs/")
