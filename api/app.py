"""
Flask API for Module 2 - Psoriasis Detection.
Runs standalone on port 5002 (see config/config.yaml).

Endpoint:
    POST /predict
    Body: multipart/form-data, field "image"
    Response: JSON with label, confidence, skin_tone_group, mask overlay
"""

import yaml
from flask import Flask
from flask_cors import CORS

from api.routes import predict_bp

app = Flask(__name__)
CORS(app)  # restrict origins in production via config["api"]["cors_origins"]

app.register_blueprint(predict_bp)

if __name__ == "__main__":
    with open("config/config.yaml") as f:
        cfg = yaml.safe_load(f)
    app.run(host=cfg["api"]["host"], port=cfg["api"]["port"], debug=True)
