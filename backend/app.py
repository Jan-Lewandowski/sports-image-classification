import io
import os
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request, send_file
from PIL import Image, UnidentifiedImageError

from backend.model_registry import ModelRegistry, ROOT_DIR


MAX_IMAGE_SIZE = 10 * 1024 * 1024
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
FINAL_RESULTS_DIR = ROOT_DIR / "outputs/final_test/mobilenet_v3_after"
FINAL_RESULTS_DIR = Path(os.getenv("FINAL_RESULTS_DIR", str(FINAL_RESULTS_DIR)))
if not FINAL_RESULTS_DIR.is_absolute():
    FINAL_RESULTS_DIR = ROOT_DIR / FINAL_RESULTS_DIR


def create_app(registry=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_SIZE
    app.registry = registry or ModelRegistry()

    @app.after_request
    def add_cors_headers(response):
        response.headers["Access-Control-Allow-Origin"] = os.getenv(
            "FRONTEND_ORIGIN",
            "http://localhost:3000",
        )
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        response.headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
        return response

    @app.errorhandler(413)
    def image_too_large(_error):
        return jsonify({"error": "Obraz przekracza maksymalny rozmiar 10 MB."}), 413

    @app.get("/api/health")
    def health():
        return jsonify(app.registry.health())

    @app.get("/api/models")
    def models():
        return jsonify({"models": app.registry.model_infos()})

    @app.get("/api/model-info/mobilenet-v3")
    def mobilenet_info():
        model = app.registry.models["mobilenet_v3"].public_info()
        class_metrics = pd.read_csv(FINAL_RESULTS_DIR / "class_metrics.csv").to_dict("records")
        confused_pairs = pd.read_csv(FINAL_RESULTS_DIR / "confused_pairs.csv").head(10).to_dict("records")
        return jsonify(
            {
                "model": model,
                "classMetrics": class_metrics,
                "confusedPairs": confused_pairs,
            }
        )

    @app.get("/api/model-info/mobilenet-v3/confusion-matrix")
    def confusion_matrix():
        return send_file(FINAL_RESULTS_DIR / "confusion_matrix.png", mimetype="image/png")

    @app.route("/api/predict", methods=["POST", "OPTIONS"])
    def predict():
        if request.method == "OPTIONS":
            return "", 204
        if "image" not in request.files:
            return jsonify({"error": "Nie przesłano obrazu w polu 'image'."}), 400

        image_file = request.files["image"]
        if not image_file.filename:
            return jsonify({"error": "Nie wybrano pliku."}), 400

        raw_image = image_file.read()
        if len(raw_image) > MAX_IMAGE_SIZE:
            return jsonify({"error": "Obraz przekracza maksymalny rozmiar 10 MB."}), 413

        try:
            image = Image.open(io.BytesIO(raw_image))
            image.load()
        except (UnidentifiedImageError, OSError):
            return jsonify({"error": "Plik nie jest poprawnym obrazem."}), 400

        if image.format not in ALLOWED_FORMATS:
            return jsonify({"error": "Obsługiwane formaty to JPEG, PNG i WebP."}), 400

        return jsonify(app.registry.predict_all(image))

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(
        host="127.0.0.1",
        port=int(os.getenv("BACKEND_PORT", "5000")),
        debug=False,
    )
