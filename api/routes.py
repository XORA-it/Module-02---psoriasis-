"""
/predict route - orchestrates the full pipeline:
upload -> preprocessing -> skin-tone classify -> segmentation ->
postprocessing -> severity classify -> JSON response.
"""

from flask import Blueprint, request, jsonify

from services.pipeline_service import run_full_pipeline

predict_bp = Blueprint("predict", __name__)


@predict_bp.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided"}), 400

    file = request.files["image"]

    try:
        result = run_full_pipeline(file)
    except Exception as exc:  # surface a clean error to the client
        return jsonify({"error": str(exc)}), 500

    return jsonify(result)
