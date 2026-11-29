import pandas as pd
import glob

cols_to_drop = ['transport_type_id', 'road_type', 'line']
files = sorted(glob.glob("data/processed/*.csv"))

tables = []
for f in files:
    df = pd.read_csv(f)
    df = df.drop(columns=cols_to_drop, errors='ignore')
    tables.append(df)

df_all = pd.concat(tables, ignore_index=True)
df_all.to_csv("data/processed/metrobus_15_months.csv", index=False)