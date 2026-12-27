"""Flask dashboard and prediction API for the network failure prototype."""
from pathlib import Path
import json
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify
from live_telemetry import collect_live_telemetry

ROOT = Path(__file__).resolve().parent
app = Flask(__name__)
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "failure_model.joblib"
ALL_MODELS_PATH = MODEL_DIR / "all_models.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
DATA_PATH = ROOT / "data" / "network_health.csv"


def load_assets():
    best = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
    registry = joblib.load(ALL_MODELS_PATH) if ALL_MODELS_PATH.exists() else {}
    metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
    return best, registry, metrics

model, model_registry, metrics = load_assets()


def parse_payload(payload):
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object.")
    required = {"device_type", "cpu_utilization", "memory_utilization", "temperature", "packet_error_rate", "interface_status", "response_time_ms", "uptime_hours"}
    missing = required - set(payload)
    if missing:
        raise ValueError("Missing fields: " + ", ".join(sorted(missing)))
    try:
        row = {
            "device_type": str(payload["device_type"]).strip().lower(),
            "cpu_utilization": float(payload["cpu_utilization"]),
            "memory_utilization": float(payload["memory_utilization"]),
            "temperature": float(payload["temperature"]),
            "packet_error_rate": float(payload["packet_error_rate"]),
            "interface_status": str(payload["interface_status"]).strip().lower(),
            "response_time_ms": float(payload["response_time_ms"]),
            "uptime_hours": float(payload["uptime_hours"]),
        }
    except (TypeError, ValueError):
        raise ValueError("All numeric measurements must contain valid numbers.")
    import math
    for key, value in row.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number.")
    bounds = {"cpu_utilization": (0, 100), "memory_utilization": (0, 100), "temperature": (-20, 150), "packet_error_rate": (0, 100), "response_time_ms": (0, 100000), "uptime_hours": (0, 1000000)}
    for key, (low, high) in bounds.items():
        if not low <= row[key] <= high:
            raise ValueError(f"{key} must be between {low} and {high}.")
    if row["device_type"] not in {"router", "switch", "server", "firewall"}:
        raise ValueError("device_type must be router, switch, server, or firewall.")
    if row["interface_status"] not in {"up", "down"}:
        raise ValueError("interface_status must be up or down.")
    return pd.DataFrame([row])


def get_model(name=None):
    if name and name in model_registry:
        return model_registry[name], name
    if name and name not in model_registry:
        raise ValueError(f"Unknown model '{name}'. Choose one of: {', '.join(model_registry)}")
    return model, metrics.get("best_model", "Trained classifier")


def predict_row(frame, model_name=None):
    selected, selected_name = get_model(model_name)
    if selected is None:
        raise RuntimeError("Model not trained. Run python train.py first.")
    probability = float(selected.predict_proba(frame)[0][1])
    return {"prediction": int(probability >= 0.5), "label": "Failure Risk" if probability >= 0.5 else "Normal", "failure_probability": round(probability, 4), "risk_percent": round(probability * 100, 1), "model": selected_name, "threshold": 0.5}


@app.route("/")
def dashboard():
    if model is None:
        return render_template("setup.html")
    df = pd.read_csv(DATA_PATH)
    return render_template("index.html", metrics=metrics, sample=df.tail(12).to_dict(orient="records"), total=len(df), failures=int(df["failure"].sum()), available_models=list(model_registry))


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        payload = request.get_json(silent=True)
        frame = parse_payload(payload)
        result = predict_row(frame, payload.get("model"))
        result["note"] = "Prediction from a model trained on the included simulated dataset."
        return jsonify(result)
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 503
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/models")
def models():
    return jsonify({"best_model": metrics.get("best_model"), "models": list(model_registry), "metrics": metrics.get("results", [])})


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None, "models_loaded": len(model_registry), "dataset_type": "synthetic training data", "monitoring_source": "live host-computer telemetry"})


@app.route("/api/monitor/next")
def monitor_next():
    """Collect current telemetry from the computer running this application."""
    if model is None:
        return jsonify({"error": "Model not trained."}), 503
    try:
        sample = collect_live_telemetry()
        feature_names = ["device_type", "cpu_utilization", "memory_utilization", "temperature",
                         "packet_error_rate", "interface_status", "response_time_ms", "uptime_hours"]
        frame = parse_payload({key: sample[key] for key in feature_names})
        result = predict_row(frame)
        return jsonify({
            "device_id": sample["device_id"],
            "actual_label": None,
            "telemetry": {key: sample[key] for key in feature_names},
            "prediction": result,
            "source": sample["source"],
            "details": {
                "network_interface": sample["network_interface"],
                "temperature_source": sample["temperature_source"],
                "latency_target": sample["latency_target"],
                "note": "Live measurements are from the host computer. Temperature may be unavailable on some systems; packet error rate is calculated from interface counter changes between samples."
            }
        })
    except (OSError, RuntimeError, ValueError) as exc:
        return jsonify({"error": f"Could not collect live telemetry: {exc}"}), 500


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
