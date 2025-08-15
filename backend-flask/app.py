from flask import Flask, request, jsonify
import joblib
import os
import pandas as pd
import numpy as np

app = Flask(__name__)

# Path to the models folder
MODEL_DIR = "models"

# Load models
regression_model = joblib.load(os.path.join(MODEL_DIR, "rsrp_rf_regressor.pkl"))
classification_model = joblib.load(os.path.join(MODEL_DIR, "coverage_classifier.pkl"))
anomaly_model = joblib.load(os.path.join(MODEL_DIR, "anomaly_detector.pkl"))

# Load root cause analysis data
root_cause_df = pd.read_csv(os.path.join(MODEL_DIR, "root_cause_analysis.csv"))

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get JSON data from request
        data = request.get_json()

        rsrq = float(data.get("rsrq"))
        sinr = float(data.get("sinr"))
        pci = float(data.get("pci"))

        # Prepare input features (adjust order as per training)
        X = np.array([[rsrq, sinr, pci]])

        # Make predictions
        predicted_rsrp = float(regression_model.predict(X)[0])  # ensure float
        coverage_class = str(classification_model.predict(X)[0])  # ensure string
        coverage_confidence = float(max(classification_model.predict_proba(X)[0]))  # ensure float
        is_anomaly = bool(anomaly_model.predict(X)[0] == -1)  # ensure Python bool

        # Get top root cause features (first 3 from CSV)
        top_features = root_cause_df.head(3).to_dict(orient="records")

        # Prepare warnings
        warnings = []
        if is_anomaly:
            warnings.append("Anomaly detected in network metrics.")

        # Build response
        response = {
            "predicted_rsrp": predicted_rsrp,
            "coverage_class": coverage_class,
            "coverage_confidence": coverage_confidence,
            "is_anomaly": is_anomaly,
            "top_root_cause_features": top_features
        }

        if warnings:
            response["warnings"] = warnings

        return jsonify(response)

    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True)
