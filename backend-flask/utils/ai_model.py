import os
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, classification_report

# -------------------
# Paths
# -------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # utils/
PROJECT_DIR = os.path.dirname(BASE_DIR)               # backend-flask/
DATA_PATH = os.path.join(PROJECT_DIR, "data", "czech_factory_clean.csv")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# -------------------
# Load data
# -------------------
df = pd.read_csv(DATA_PATH)

# Ensure numeric types
for col in ["rsrp", "rsrq", "sinr", "pci"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Drop rows with missing required features
REQUIRED_FEATURES = ["rsrq", "sinr", "pci"]
df.dropna(subset=["rsrp"] + REQUIRED_FEATURES, inplace=True)

# -------------------
# Coverage classification labels
# -------------------
def coverage_class(rsrp):
    if rsrp >= -90:
        return "Good"
    elif rsrp >= -110:
        return "Fair"
    else:
        return "Poor"

df["coverage_class"] = df["rsrp"].apply(coverage_class)

# -------------------
# 1. Coverage Prediction (Regression)
# -------------------
print(f"✅ Using features for training: {REQUIRED_FEATURES}")
X_reg = df[REQUIRED_FEATURES]
y_reg = df["rsrp"]

X_tr, X_te, ytr_reg, yte_reg = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

reg_model = RandomForestRegressor(n_estimators=100, random_state=42)
reg_model.fit(X_tr, ytr_reg)
y_pred = reg_model.predict(X_te)
print("✅ Regression RMSE:", np.sqrt(mean_squared_error(yte_reg, y_pred)))

# Save ONLY the model
joblib.dump(reg_model, os.path.join(MODEL_DIR, "rsrp_rf_regressor.pkl"))

# -------------------
# 2. Coverage Classification
# -------------------
X_clf = df[REQUIRED_FEATURES]
y_clf = df["coverage_class"]

X_tr, X_te, ytr_clf, yte_clf = train_test_split(X_clf, y_clf, test_size=0.2, random_state=42)

clf_model = RandomForestClassifier(n_estimators=100, random_state=42)
clf_model.fit(X_tr, ytr_clf)
print("✅ Classification Report:\n", classification_report(yte_clf, clf_model.predict(X_te)))

# Save ONLY the model
joblib.dump(clf_model, os.path.join(MODEL_DIR, "coverage_classifier.pkl"))

# -------------------
# 3. Root Cause Analysis
# -------------------
feature_importances = clf_model.feature_importances_
importance_df = pd.DataFrame({
    "Feature": X_clf.columns,
    "Importance": feature_importances
}).sort_values(by="Importance", ascending=False)

importance_df.to_csv(os.path.join(MODEL_DIR, "root_cause_analysis.csv"), index=False)
print("✅ Root Cause Analysis saved as CSV")

# -------------------
# 4. Anomaly Detection
# -------------------
iso_forest = IsolationForest(contamination=0.05, random_state=42)
df["anomaly"] = iso_forest.fit_predict(X_reg)
anomaly_rate = (df["anomaly"] == -1).mean() * 100
print(f"✅ Anomaly Detection complete: {anomaly_rate:.2f}% abnormal states detected")

# Save ONLY the model
joblib.dump(iso_forest, os.path.join(MODEL_DIR, "anomaly_detector.pkl"))

# Save anomalies as CSV for inspection
df[df["anomaly"] == -1].to_csv(os.path.join(MODEL_DIR, "anomalies_detected.csv"), index=False)

print("🎯 All models & reports saved in:", MODEL_DIR)
