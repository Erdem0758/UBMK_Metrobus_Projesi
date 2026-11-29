import pandas as pd

df = pd.read_csv("data/raw/2023_05.csv")
df_metrobus = df[df['line_name'].astype(str).str.startswith('34')]
df_metrobus.to_csv("data/processed/2023_05_metrobus.csv", index=False)