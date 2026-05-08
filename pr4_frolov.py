
from __future__ import annotations

import math
import pathlib
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, adfuller

COUNTRY_CODE = "RUS"
INDICATOR_CODE = "SP.URB.TOTL.IN.ZS"
START_YEAR = 1990
END_YEAR = 2023
OUTPUT_DIR = pathlib.Path("outputs_pr4")


@dataclass
class ModelResult:
    name: str
    equation: str
    y_hat: np.ndarray
    r2: float
    mae: float
    rmse: float
    mape: float


def download_world_bank_series(country: str, indicator: str, start_year: int, end_year: int) -> pd.DataFrame:
    url = (
        f"https://api.worldbank.org/v2/country/{country}/indicator/{indicator}"
        f"?format=json&per_page=20000&date={start_year}:{end_year}"
    )
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    payload = response.json()
    if len(payload) < 2:
        raise RuntimeError("World Bank API did not return data records.")

    rows = []
    for item in payload[1]:
        value = item.get("value")
        if value is None:
            continue
        rows.append(
            {
                "year": int(item["date"]),
                "value": float(value),
                "country": item["country"]["value"],
                "indicator": item["indicator"]["value"],
            }
        )

    df = pd.DataFrame(rows).sort_values("year").reset_index(drop=True)
    if df.empty:
        raise RuntimeError("No non-missing data were returned for the selected interval.")
    return df


def descriptive_statistics(values: pd.Series) -> pd.Series:
    return pd.Series(
        {
            "n": int(values.count()),
            "mean": values.mean(),
            "median": values.median(),
            "min": values.min(),
            "max": values.max(),
            "std": values.std(ddof=1),
            "range": values.max() - values.min(),
            "cv_percent": values.std(ddof=1) / values.mean() * 100,
        }
    )


def quality_metrics(y: np.ndarray, y_hat: np.ndarray) -> tuple[float, float, float, float]:
    residuals = y - y_hat
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1 - ss_res / ss_tot
    mae = float(np.mean(np.abs(residuals)))
    rmse = float(math.sqrt(np.mean(residuals**2)))
    mape = float(np.mean(np.abs(residuals / y)) * 100)
    return r2, mae, rmse, mape


def fit_trend_models(df: pd.DataFrame) -> list[ModelResult]:
    t = np.arange(1, len(df) + 1, dtype=float)
    y = df["value"].to_numpy(dtype=float)

    models: list[ModelResult] = []

    # Linear trend: y = a + b*t
    b_lin, a_lin = np.polyfit(t, y, 1)
    y_hat_lin = a_lin + b_lin * t
    models.append(
        ModelResult(
            name="Линейная модель",
            equation=f"y = {a_lin:.6f} + {b_lin:.6f} t",
            y_hat=y_hat_lin,
            r2=quality_metrics(y, y_hat_lin)[0],
            mae=quality_metrics(y, y_hat_lin)[1],
            rmse=quality_metrics(y, y_hat_lin)[2],
            mape=quality_metrics(y, y_hat_lin)[3],
        )
    )

    # Polynomial trend of degree 2: y = a + b*t + c*t^2
    c2, b2, a2 = np.polyfit(t, y, 2)
    y_hat_poly = a2 + b2 * t + c2 * t**2
    models.append(
        ModelResult(
            name="Полиномиальная модель 2-й степени",
            equation=f"y = {a2:.6f} + {b2:.6f} t + {c2:.6f} t^2",
            y_hat=y_hat_poly,
            r2=quality_metrics(y, y_hat_poly)[0],
            mae=quality_metrics(y, y_hat_poly)[1],
            rmse=quality_metrics(y, y_hat_poly)[2],
            mape=quality_metrics(y, y_hat_poly)[3],
        )
    )

    # Exponential trend: y = a * exp(b*t), fitted via log(y)
    b_exp, log_a = np.polyfit(t, np.log(y), 1)
    a_exp = math.exp(log_a)
    y_hat_exp = a_exp * np.exp(b_exp * t)
    models.append(
        ModelResult(
            name="Экспоненциальная модель",
            equation=f"y = {a_exp:.6f} exp({b_exp:.6f} t)",
            y_hat=y_hat_exp,
            r2=quality_metrics(y, y_hat_exp)[0],
            mae=quality_metrics(y, y_hat_exp)[1],
            rmse=quality_metrics(y, y_hat_exp)[2],
            mape=quality_metrics(y, y_hat_exp)[3],
        )
    )

    return models


def save_plots(df: pd.DataFrame, models: list[ModelResult]) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    years = df["year"]
    y = df["value"]

    plt.figure(figsize=(8, 4.8))
    plt.plot(years, y, marker="o", label="Фактический ряд")
    plt.xlabel("Год")
    plt.ylabel("Доля городского населения, %")
    plt.title("Доля городского населения в Российской Федерации")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "01_time_series.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 4.8))
    plt.bar(years, y)
    plt.xlabel("Год")
    plt.ylabel("Доля городского населения, %")
    plt.title("Столбчатая диаграмма временного ряда")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "02_bar_chart.png", dpi=300)
    plt.close()

    growth = y.pct_change() * 100
    plt.figure(figsize=(8, 4.8))
    plt.plot(years, growth, marker="o")
    plt.xlabel("Год")
    plt.ylabel("Темп прироста, %")
    plt.title("Темпы прироста доли городского населения")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "03_growth_rates.png", dpi=300)
    plt.close()

    fig = plt.figure(figsize=(8, 4.8))
    plot_acf(y, lags=10, ax=fig.add_subplot(111))
    plt.xlabel("Лаг")
    plt.ylabel("ACF")
    plt.title("Коррелограмма ACF")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "04_acf.png", dpi=300)
    plt.close()

    decomposition = seasonal_decompose(y, model="additive", period=5, extrapolate_trend="freq")
    fig = decomposition.plot()
    fig.set_size_inches(8, 7)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "05_decomposition.png", dpi=300)
    plt.close()

    df_smooth = df.copy()
    df_smooth["ma3"] = y.rolling(window=3, center=True).mean()
    df_smooth["ma5"] = y.rolling(window=5, center=True).mean()
    df_smooth["exp_smooth"] = y.ewm(alpha=0.3, adjust=False).mean()
    plt.figure(figsize=(8, 4.8))
    plt.plot(years, y, marker="o", label="Исходный ряд")
    plt.plot(years, df_smooth["ma3"], label="3-летняя скользящая средняя")
    plt.plot(years, df_smooth["ma5"], label="5-летняя скользящая средняя")
    plt.plot(years, df_smooth["exp_smooth"], label="Экспоненциальное сглаживание, alpha=0,3")
    plt.xlabel("Год")
    plt.ylabel("Доля городского населения, %")
    plt.title("Сравнение методов сглаживания")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "06_smoothing.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 4.8))
    plt.plot(years, y, marker="o", label="Фактический ряд")
    for model in models:
        plt.plot(years, model.y_hat, label=model.name)
    plt.xlabel("Год")
    plt.ylabel("Доля городского населения, %")
    plt.title("Сравнение моделей тренда")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "07_trend_models.png", dpi=300)
    plt.close()

    best = min(models, key=lambda m: m.rmse)
    residuals = y.to_numpy(dtype=float) - best.y_hat
    plt.figure(figsize=(8, 4.8))
    plt.axhline(0, linewidth=1)
    plt.plot(years, residuals, marker="o")
    plt.xlabel("Год")
    plt.ylabel("Остаток, процентных пункта")
    plt.title(f"Остатки модели: {best.name}")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "08_residuals.png", dpi=300)
    plt.close()


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    df = download_world_bank_series(COUNTRY_CODE, INDICATOR_CODE, START_YEAR, END_YEAR)
    df.to_csv(OUTPUT_DIR / "source_series.csv", index=False, encoding="utf-8-sig")

    stats = descriptive_statistics(df["value"])
    stats.to_csv(OUTPUT_DIR / "descriptive_statistics.csv", encoding="utf-8-sig")

    acf_values = acf(df["value"], nlags=10, fft=False)
    pd.DataFrame({"lag": range(0, 11), "acf": acf_values}).to_csv(
        OUTPUT_DIR / "acf_values.csv", index=False, encoding="utf-8-sig"
    )

    adf_result = adfuller(df["value"], autolag="AIC")
    adf_summary = pd.Series(
        {
            "adf_statistic": adf_result[0],
            "p_value": adf_result[1],
            "used_lag": adf_result[2],
            "nobs": adf_result[3],
            "critical_1pct": adf_result[4]["1%"],
            "critical_5pct": adf_result[4]["5%"],
            "critical_10pct": adf_result[4]["10%"],
        }
    )
    adf_summary.to_csv(OUTPUT_DIR / "adf_test.csv", encoding="utf-8-sig")

    values = df["value"]
    z = (values - values.mean()) / values.std(ddof=1)
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    iqr = q3 - q1
    lower_iqr = q1 - 1.5 * iqr
    upper_iqr = q3 + 1.5 * iqr
    anomalies = df[["year", "value"]].copy()
    anomalies["z_score"] = z
    anomalies["z_anomaly"] = anomalies["z_score"].abs() > 3
    anomalies["iqr_anomaly"] = (values < lower_iqr) | (values > upper_iqr)
    anomalies.to_csv(OUTPUT_DIR / "anomalies.csv", index=False, encoding="utf-8-sig")

    models = fit_trend_models(df)
    model_table = pd.DataFrame(
        [
            {
                "model": m.name,
                "equation": m.equation,
                "r2": m.r2,
                "mae": m.mae,
                "rmse": m.rmse,
                "mape": m.mape,
            }
            for m in models
        ]
    )
    model_table.to_csv(OUTPUT_DIR / "trend_model_metrics.csv", index=False, encoding="utf-8-sig")

    best_model = min(models, key=lambda m: m.rmse)
    residuals = df["value"].to_numpy(dtype=float) - best_model.y_hat
    residual_summary = pd.Series(
        {
            "best_model": best_model.name,
            "residual_mean": residuals.mean(),
            "residual_std": residuals.std(ddof=1),
            "residual_min": residuals.min(),
            "residual_max": residuals.max(),
        }
    )
    residual_summary.to_csv(OUTPUT_DIR / "residual_summary.csv", encoding="utf-8-sig")

    lb = acorr_ljungbox(residuals, lags=[5, 10], return_df=True)
    lb.to_csv(OUTPUT_DIR / "ljung_box_test.csv", encoding="utf-8-sig")

    save_plots(df, models)
    print(f"Analysis completed. Results were saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
