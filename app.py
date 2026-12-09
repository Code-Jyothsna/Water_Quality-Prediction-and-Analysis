"""Flask web application for AI/ML-Based Water Quality Prediction and Analysis."""

from flask import Flask, jsonify, render_template, request

from src.predict import (
    InputValidationError,
    load_metrics,
    load_model,
    predict_water_quality,
)

app = Flask(__name__)

# Warm up model and metrics on startup so first request is fast
load_model()
load_metrics()


@app.route("/", methods=["GET"])
def home():
    """Render the main water quality prediction and analysis page."""
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    """Simple health check endpoint for verifying the Flask server is running."""
    return jsonify({"status": "ok", "service": "water-quality-prediction"})


@app.route("/api/metrics", methods=["GET"])
def api_metrics():
    """Return saved model comparison metrics, feature stats, and sample presets."""
    return jsonify(load_metrics())


@app.route("/predict", methods=["POST"])
def predict():
    """Accept 9 water measurements as JSON and return the potability prediction."""
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Invalid or missing JSON request body."}), 400

    try:
        result = predict_water_quality(payload)
        return jsonify(result), 200
    except InputValidationError as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(debug=True)
