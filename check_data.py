import glob
import joblib
import pandas as pd
import numpy as np
from src.train import build_training_dataset

# 1. Tum processed dosyalarinda sadece Metrobus hatlari mi var?
all_lines = set()
for f in glob.glob("data/processed/*.csv"):
    s = pd.read_csv(f, usecols=["line_name"])
    all_lines.update(s["line_name"].unique())
print("=== 1. TUM DOSYALARDAKI BENZERSIZ HAT ISIMLERI ===")
print(sorted(all_lines))

# 2. Test setinde (Mayis-Temmuz 2024) en cok hata yapilan 10 gun
df = build_training_dataset("data/metrobus_fused_hourly.csv")
test_df = df[df["transition_date"] >= "2024-05-01"].copy()
bundle = joblib.load("models/metrobus_ensemble.joblib")
feats = bundle["features"]

preds = 0.5 * np.clip(bundle["xgb_model"].predict(test_df[feats]), 0, None) + \
        0.5 * np.clip(bundle["lgb_model"].predict(test_df[feats]), 0, None)
test_df["err"] = np.abs(test_df["number_of_passenger"].values - preds)

print("\n=== 2. TEST SETINDE EN YUKSEK HATALI 10 GUN (MAE) ===")
print(test_df.groupby("transition_date")["err"].mean().nlargest(10))