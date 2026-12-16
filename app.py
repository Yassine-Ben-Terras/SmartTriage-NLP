import hashlib
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from pipeline import Router, TicketError


def create_app():
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 256_000
    app.config["FEEDBACK_DB"] = os.getenv("FEEDBACK_DB", str(Path(app.instance_path) / "feedback.sqlite3"))
    router = Router()

    @app.get("/")
    def home():
        return render_template("index.html", products=router.labels)

    @app.get("/health")
    def health():
        return jsonify(
            status="ready",
            model="TF-IDF logistic regression",
            products=len(router.labels),
        )

    @app.post("/predict")
    def predict():
        if not request.is_json:
            return jsonify(error="Send a JSON object containing text."), 415
        data = request.get_json(silent=True)
        try:
            result = router.analyze(data.get("text") if isinstance(data, dict) else None)
            return jsonify(**result, model_id=router.model_id)
        except TicketError as exc:
            return jsonify(error=str(exc)), 422

    @app.post("/feedback")
    def feedback():
        if not request.is_json:
            return jsonify(error="Use JSON."), 415
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or data.get("correction") not in router.labels:
            return jsonify(error="Select a valid product."), 422
        save_vector = data.get("save_vector", False)
        if not isinstance(save_vector, bool):
            return jsonify(error="Invalid storage preference."), 422
        if data.get("model_id") != router.model_id:
            return jsonify(error="The model changed. Analyze the complaint again."), 409
        try:
            result = router.analyze(data.get("text"), include_vector=save_vector)
        except TicketError as exc:
            return jsonify(error=str(exc)), 422
        if data.get("predicted") != result["product"]:
            return jsonify(error="The prediction changed. Analyze the complaint again."), 409
        if data["correction"] == result["product"]:
            return jsonify(error="Select a different product."), 422
        # One correction per cleaned complaint and model. Never persist the narrative.
        key = hashlib.sha256((router.model_id + result["clean_text"]).encode()).hexdigest()
        db = Path(app.config["FEEDBACK_DB"])
        try:
            db.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(db)) as conn, conn:
                conn.execute("""CREATE TABLE IF NOT EXISTS corrections (
                    fingerprint TEXT PRIMARY KEY, model_id TEXT NOT NULL,
                    predicted TEXT NOT NULL, corrected TEXT NOT NULL, score REAL NOT NULL,
                    vector_json TEXT, updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )""")
                conn.execute("""INSERT INTO corrections
                    (fingerprint, model_id, predicted, corrected, score, vector_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(fingerprint) DO UPDATE SET corrected=excluded.corrected,
                        vector_json=excluded.vector_json, updated_at=CURRENT_TIMESTAMP""",
                    (key, router.model_id, result["product"], data["correction"],
                     result["model_score"], json.dumps(result["vector"]) if save_vector else None))
        except (OSError, sqlite3.Error):
            return jsonify(error="Could not save the correction. Please retry."), 503
        return jsonify(corrected=data["correction"], vector_saved=save_vector)

    @app.errorhandler(413)
    def too_large(error):
        return jsonify(error="Request exceeds the size limit."), 413

    return app
