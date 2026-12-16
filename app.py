from flask import Flask, jsonify, render_template, request
from pipeline import Router, TicketError


def create_app():
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 256_000
    router = Router()

    @app.get("/")
    def home():
        return render_template("index.html")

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
            return jsonify(
                router.analyze(data.get("text") if isinstance(data, dict) else None)
            )
        except TicketError as exc:
            return jsonify(error=str(exc)), 422

    @app.errorhandler(413)
    def too_large(error):
        return jsonify(error="Request exceeds the size limit."), 413

    return app
