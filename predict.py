import os
import pickle

from flask import Flask, jsonify, request
import pandas as pd


MODEL_PATH = os.getenv("MODEL_PATH", "model.bin")

with open(MODEL_PATH, "rb") as model_file:
    artifact = pickle.load(model_file)

model = artifact["model"]
feature_columns = artifact["feature_columns"]

app = Flask(__name__)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Request body must be valid JSON"}), 400

    missing = [column for column in feature_columns if column not in payload]
    if missing:
        return jsonify({"error": "Missing fields", "missing": missing}), 400

    row = {column: payload[column] for column in feature_columns}
    frame = pd.DataFrame([row])
    probability = float(model.predict_proba(frame)[0, 1])
    prediction = int(probability >= 0.5)

    return jsonify(
        {
            "at_risk": bool(prediction),
            "risk_probability": round(probability, 4),
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=9696)
