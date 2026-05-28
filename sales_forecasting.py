import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

root = os.path.dirname(os.path.abspath(__file__))
input_path = os.path.join(root, "Advertising.csv")
output_dir = os.path.join(root, "outputs")
os.makedirs(output_dir, exist_ok=True)

raw = pd.read_csv(input_path)
raw = raw.loc[:, ~raw.columns.str.contains('^Unnamed')] if any(raw.columns.str.contains('^Unnamed')) else raw
raw = raw.dropna()
raw["TotalSpend"] = raw[["TV", "Radio", "Newspaper"]].sum(axis=1)
raw["Platform"] = raw[["TV", "Radio", "Newspaper"]].idxmax(axis=1)
spend_features = raw[["TV", "Radio", "Newspaper"]].copy()
scaler = StandardScaler()
spend_scaled = scaler.fit_transform(spend_features)
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
segment_labels = kmeans.fit_predict(spend_scaled)
raw["Segment"] = [f"Segment_{int(label)+1}" for label in segment_labels]
encoded = pd.get_dummies(raw[["Platform", "Segment"]], drop_first=True)
features = pd.concat([raw[["TV", "Radio", "Newspaper", "TotalSpend"]], encoded], axis=1)
target = raw["Sales"]
X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=150, random_state=42)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

corr = raw[["TV", "Radio", "Newspaper", "TotalSpend", "Sales"]].corr()
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, cmap="rocket", fmt=".2f")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "correlation_matrix.png"), dpi=200)
plt.close()

plt.figure(figsize=(8, 6))
sns.scatterplot(x=y_test, y=predictions)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color="red", linestyle="--")
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "predicted_vs_actual.png"), dpi=200)
plt.close()

importance = pd.Series(model.feature_importances_, index=features.columns).sort_values(ascending=False)
plt.figure(figsize=(10, 6))
sns.barplot(x=importance.values, y=importance.index, palette="mako")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "feature_importance.png"), dpi=200)
plt.close()

median_radio = raw["Radio"].median()
median_news = raw["Newspaper"].median()
sim_tv = np.linspace(raw["TV"].min(), raw["TV"].max(), 80)
simulate = pd.DataFrame({"TV": sim_tv, "Radio": median_radio, "Newspaper": median_news})
simulate["TotalSpend"] = simulate[["TV", "Radio", "Newspaper"]].sum(axis=1)
simulate["Platform"] = simulate[["TV", "Radio", "Newspaper"]].idxmax(axis=1)
seg_scaled = scaler.transform(simulate[["TV", "Radio", "Newspaper"]])
simulate["Segment"] = [f"Segment_{int(label)+1}" for label in kmeans.predict(seg_scaled)]
sim_encoded = pd.get_dummies(simulate[["Platform", "Segment"]], drop_first=True).reindex(columns=encoded.columns, fill_value=0)
simulate = pd.concat([simulate[["TV", "Radio", "Newspaper", "TotalSpend"]], sim_encoded], axis=1)
simulate = simulate.reindex(columns=features.columns, fill_value=0)
simulate["PredictedSales"] = model.predict(simulate)
plt.figure(figsize=(8, 6))
sns.lineplot(x=simulate["TV"], y=simulate["PredictedSales"], marker="o")
plt.xlabel("TV Spend")
plt.ylabel("Forecast Sales")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "advertising_impact_simulation.png"), dpi=200)
plt.close()

result = X_test.copy()
result["ActualSales"] = y_test
result["PredictedSales"] = predictions
result["Error"] = result["ActualSales"] - result["PredictedSales"]
result.to_csv(os.path.join(output_dir, "forecast_results.csv"), index=False)

summary = {
    "rmse": float(rmse),
    "r2": float(r2),
    "top_features": importance.head(5).to_dict(),
}
pd.DataFrame([summary]).to_csv(os.path.join(output_dir, "model_summary.csv"), index=False)
print(f"RMSE={rmse:.3f}")
print(f"R2={r2:.3f}")
print("Saved outputs in outputs/")
