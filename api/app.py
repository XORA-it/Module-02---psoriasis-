import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
from flask import Flask
from flask_cors import CORS

from api.routes import predict_bp

app = Flask(__name__)
CORS(app)

app.register_blueprint(predict_bp)

if __name__ == "__main__":
    with open("config/config.yaml") as f:
        cfg = yaml.safe_load(f)
    app.run(host=cfg["api"]["host"], port=cfg["api"]["port"], debug=True)