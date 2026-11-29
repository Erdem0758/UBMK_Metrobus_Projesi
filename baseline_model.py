import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

df = pd.read_csv("data/processed/metrobus_15_months.csv")
hourly = (
    df.groupby(["transition_date", "transition_hour"], as_index=False)["number_of_passenger"]
    .sum()
    .sort_values(["transition_date", "transition_hour"])
    .reset_index(drop=True)
)
hourly["lag_24h"] = hourly["number_of_passenger"].shift(24)
hourly = hourly.dropna()

train = hourly[hourly["transition_date"] < "2024-05-01"]
test = hourly[hourly["transition_date"] >= "2024-05-01"]
X_train, y_train = train[["transition_hour", "lag_24h"]], train["number_of_passenger"]
X_test, y_test = test[["transition_hour", "lag_24h"]], test["number_of_passenger"]

for name, pred in [
    ("Naive", test["lag_24h"]),
    ("LinearRegression", LinearRegression().fit(X_train, y_train).predict(X_test)),
    ("RandomForest", RandomForestRegressor(random_state=42).fit(X_train, y_train).predict(X_test)),
]:
    print(name, round(mean_absolute_error(y_test, pred), 2), round(root_mean_squared_error(y_test, pred), 2), round(r2_score(y_test, pred), 4))