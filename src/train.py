import os
import sys
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from calendar_utils import check_off_day, check_school_holiday, get_reference


def build_training_dataset(csv_path):
    df = pd.read_csv(csv_path)
    df["dt"] = pd.to_datetime(df["transition_date"]) + pd.to_timedelta(df["transition_hour"], unit="h")
    df = df.sort_values("dt").reset_index(drop=True)

    unique_dates = pd.to_datetime(df["transition_date"].unique()).sort_values()
    cal_records = []
    for d in unique_dates:
        d_date = d.date()
        is_wknd, is_pub, is_half, is_off, is_admin = check_off_day(d_date)
        _, _, _, prev_1d, _ = check_off_day((d - pd.Timedelta(days=1)).date())
        _, _, _, next_1d, _ = check_off_day((d + pd.Timedelta(days=1)).date())
        _, _, _, prev_2d, _ = check_off_day((d - pd.Timedelta(days=2)).date())
        _, _, _, next_2d, _ = check_off_day((d + pd.Timedelta(days=2)).date())
        _, prev_7d_pub, _, _, _ = check_off_day((d - pd.Timedelta(days=7)).date())

        is_bridge = 1 if (is_admin == 1 or (is_off == 0 and prev_1d == 1 and next_1d == 1)) else 0
        is_soft_bridge = 1 if (
            is_off == 0 and is_bridge == 0 and
            ((prev_1d == 1 and next_2d == 1) or (prev_2d == 1 and next_1d == 1))
        ) else 0

        cal_records.append({
            "transition_date": d.strftime("%Y-%m-%d"),
            "day_of_week": d.weekday(),
            "month": d.month,
            "is_weekend": is_wknd,
            "is_public_holiday": is_pub,
            "is_half_day": is_half,
            "is_bridge_day": is_bridge,
            "is_soft_bridge": is_soft_bridge,
            "is_school_holiday": check_school_holiday(d),
            "lag_168h_is_holiday": prev_7d_pub
        })

    cal_df = pd.DataFrame(cal_records)
    drop_existing = [c for c in cal_df.columns if c in df.columns and c != "transition_date"]
    df = df.drop(columns=drop_existing).merge(cal_df, on="transition_date", how="left")

    df["hour_sin"] = np.sin(2 * np.pi * df["transition_hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["transition_hour"] / 24)
    df["rain_intensity"] = df["precipitation"].apply(
        lambda p: 0 if p <= 0.1 else (1 if p <= 2.5 else (2 if p <= 7.5 else 3))
    )

    pax_series = df.set_index("dt")["number_of_passenger"]
    past_4w = pd.concat([(df["dt"] - pd.Timedelta(weeks=w)).map(pax_series) for w in range(1, 5)], axis=1)
    df["lag_168h"] = past_4w.iloc[:, 0]
    df["rolling_mean_4w"] = past_4w.mean(axis=1, skipna=False)
    df["rolling_median_4w"] = past_4w.median(axis=1, skipna=False)

    df = df.dropna(subset=["rolling_mean_4w"]).reset_index(drop=True)
    return df


def calc_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    mask = y_true >= 1000
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    return mae, rmse, mape


if __name__ == "__main__":
    df = build_training_dataset("data/metrobus_fused_hourly.csv")

    feature_cols = [
        "transition_hour", "hour_sin", "hour_cos", "day_of_week", "is_weekend", "month",
        "temperature_2m", "precipitation", "rain_intensity",
        "is_public_holiday", "is_half_day", "is_bridge_day", "is_soft_bridge", "is_school_holiday",
        "lag_168h", "lag_168h_is_holiday", "rolling_mean_4w", "rolling_median_4w"
    ]

    train_df = df[df["transition_date"] < "2024-05-01"].copy()
    test_df = df[df["transition_date"] >= "2024-05-01"].copy()

    X_train, y_train = train_df[feature_cols], train_df["number_of_passenger"]
    X_test, y_test = test_df[feature_cols], test_df["number_of_passenger"]

    xgb_model = xgb.XGBRegressor(
        n_estimators=700, learning_rate=0.03, max_depth=6,
        subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1
    )
    lgb_model = lgb.LGBMRegressor(
        n_estimators=700, learning_rate=0.03, num_leaves=31,
        subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1
    )

    xgb_model.fit(X_train, y_train)
    lgb_model.fit(X_train, y_train)

    pred_xgb = np.clip(xgb_model.predict(X_test), 0, None)
    pred_lgb = np.clip(lgb_model.predict(X_test), 0, None)
    pred_ens = 0.5 * pred_xgb + 0.5 * pred_lgb

    print("=== 1. STANDART TEST SONUCLARI (Mayis - Temmuz 2024 | Gercek lag_168h ile) ===")
    for name, preds in [("XGBoost", pred_xgb), ("LightGBM", pred_lgb), ("Ensemble (50/50)", pred_ens)]:
        mae, rmse, mape = calc_metrics(y_test.values, preds)
        print(f"{name:18s} -> MAE: {mae:7.1f} | RMSE: {rmse:7.1f} | MAPE: %{mape:.2f}")

    X_test_backtest = X_test.copy()
    for idx, row in X_test_backtest.iterrows():
        slot = get_reference(
            train_df, row["day_of_week"], row["transition_hour"],
            row["lag_168h_is_holiday"], row["month"]
        )
        X_test_backtest.at[idx, "lag_168h"] = slot.median()
        X_test_backtest.at[idx, "rolling_mean_4w"] = slot.mean()
        X_test_backtest.at[idx, "rolling_median_4w"] = slot.median()

    bt_ens = 0.5 * np.clip(xgb_model.predict(X_test_backtest), 0, None) + \
             0.5 * np.clip(lgb_model.predict(X_test_backtest), 0, None)
    bt_mae, bt_rmse, bt_mape = calc_metrics(y_test.values, bt_ens)
    print("\n=== 2. CEVRIMDISI BACKTEST (Mevsimsel Arsiv Medyan Referansiyla) ===")
    print(f"Ensemble Backtest  -> MAE: {bt_mae:7.1f} | RMSE: {bt_rmse:7.1f} | MAPE: %{bt_mape:.2f}")

    test_df["bt_err"] = np.abs(y_test.values - bt_ens)
    print("\n=== 3. AY BAZLI BACKTEST BOZULMA ANALIZI (MAE) ===")
    print(test_df.groupby("month")["bt_err"].mean().round(1))

    os.makedirs("models", exist_ok=True)
    joblib.dump({
        "xgb_model": xgb_model,
        "lgb_model": lgb_model,
        "features": feature_cols
    }, "models/metrobus_ensemble.joblib")
    print("\nModel basariyla kaydedildi: models/metrobus_ensemble.joblib")