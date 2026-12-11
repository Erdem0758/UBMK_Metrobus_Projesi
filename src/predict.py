import os
import sys
import joblib
import requests
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from calendar_utils import check_off_day, check_school_holiday, get_reference

bundle = joblib.load("models/metrobus_ensemble.joblib")
xgb_model = bundle["xgb_model"]
lgb_model = bundle["lgb_model"]
feature_cols = bundle["features"]

hist_df = pd.read_csv("data/metrobus_fused_hourly.csv")
hist_dt = pd.to_datetime(hist_df["transition_date"])
hist_df["day_of_week"] = hist_dt.dt.weekday
hist_df["month"] = hist_dt.dt.month
hist_df["is_public_holiday"] = hist_dt.apply(lambda d: check_off_day(d.date())[1])


def get_daily_weather(date_str):
    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude=41.0082&longitude=28.9784&hourly=temperature_2m,precipitation"
        f"&timezone=Europe%2FIstanbul&start_date={date_str}&end_date={date_str}"
    )
    res = requests.get(url, timeout=10)
    res.raise_for_status()
    data = res.json()
    temps_series = pd.Series(data["hourly"]["temperature_2m"], dtype="float64").ffill().bfill()
    precips_series = pd.Series(data["hourly"]["precipitation"], dtype="float64").fillna(0.0)
    return temps_series.tolist(), precips_series.tolist()


def build_features(date_str, hour, temp_c, precip_mm):
    target_dt = pd.to_datetime(date_str)
    target_date = target_dt.date()

    is_weekend, is_public_holiday, is_half_day, is_off, is_admin = check_off_day(target_date)
    _, _, _, prev_1d, _ = check_off_day((target_dt - pd.Timedelta(days=1)).date())
    _, _, _, next_1d, _ = check_off_day((target_dt + pd.Timedelta(days=1)).date())
    _, _, _, prev_2d, _ = check_off_day((target_dt - pd.Timedelta(days=2)).date())
    _, _, _, next_2d, _ = check_off_day((target_dt + pd.Timedelta(days=2)).date())

    is_bridge_day = 1 if (is_admin == 1 or (is_off == 0 and prev_1d == 1 and next_1d == 1)) else 0
    is_soft_bridge = 1 if (
        is_off == 0 and is_bridge_day == 0 and
        ((prev_1d == 1 and next_2d == 1) or (prev_2d == 1 and next_1d == 1))
    ) else 0

    is_school_holiday = check_school_holiday(target_dt)
    rain_intensity = 0 if precip_mm <= 0.1 else (1 if precip_mm <= 2.5 else (2 if precip_mm <= 7.5 else 3))

    _, prev_7d_pub, _, _, _ = check_off_day((target_dt - pd.Timedelta(days=7)).date())
    dow = target_dt.weekday()

    same_slot = get_reference(hist_df, dow, hour, prev_7d_pub, target_dt.month)
    ref_passengers = float(same_slot.median())

    row = pd.DataFrame([{
        "transition_hour": hour,
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "day_of_week": dow,
        "is_weekend": is_weekend,
        "month": target_dt.month,
        "temperature_2m": temp_c,
        "precipitation": precip_mm,
        "rain_intensity": rain_intensity,
        "is_public_holiday": is_public_holiday,
        "is_half_day": is_half_day,
        "is_bridge_day": is_bridge_day,
        "is_soft_bridge": is_soft_bridge,
        "is_school_holiday": is_school_holiday,
        "lag_168h": ref_passengers,
        "lag_168h_is_holiday": prev_7d_pub,
        "rolling_mean_4w": float(same_slot.mean()),
        "rolling_median_4w": ref_passengers
    }])[feature_cols]

    return row


if __name__ == "__main__":
    print("=== IBB METROBUS 3 GUNLUK (72 SAAT) YOLCU TAHMIN SISTEMI ===")
    start_str = input("Baslangic tarihi girin (YYYY-AA-GG, ornek 2026-12-11): ").strip()
    start_dt = pd.to_datetime(start_str)

    for day_offset in range(3):
        curr_date = (start_dt + pd.Timedelta(days=day_offset)).strftime("%Y-%m-%d")
        temps, precips = get_daily_weather(curr_date)
        daily_total = 0

        print(f"\n================ TARIH: {curr_date} ================")
        for h in range(24):
            X_input = build_features(curr_date, h, temps[h], precips[h])
            pred_xgb = max(0, xgb_model.predict(X_input)[0])
            pred_lgb = max(0, lgb_model.predict(X_input)[0])
            final_pred = int(round(0.5 * pred_xgb + 0.5 * pred_lgb))
            daily_total += final_pred
            print(f"Saat {h:02d}:00 | Hava: {temps[h]:4.1f}°C, {precips[h]:4.1f}mm | Tahmin: {final_pred:6,} yolcu")

        print(f"--- {curr_date} GUNLUK TOPLAM TAHMINI YOLCU: {daily_total:,} kisi ---")