"""Smoke-test a running SmartTriage service on localhost using only Python."""
import argparse
import json
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener


def check(port):
    base = f"http://127.0.0.1:{port}"
    client = build_opener(ProxyHandler({}))

    def get(path):
        with client.open(base + path, timeout=15) as response:
            return response.read()

    def predict(text):
        request = Request(
            base + "/predict",
            data=json.dumps({"text": text}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with client.open(request, timeout=30) as response:
            return json.load(response)

    health = json.loads(get("/health"))
    if health.get("status") != "ready" or health.get("products") != 9:
        raise RuntimeError("The classifier is not ready")
    if b'id="ticket"' not in get("/") or not get("/static/workspace.js"):
        raise RuntimeError("The browser interface is incomplete")
    result = predict("I am frustrated about an unauthorized charge on my credit card.")
    if not (
        result["product"] == "Credit card or prepaid card"
        and 0 < result["model_score"] <= 1
        and "unauthorized charge" in result["urgency_matches"]
        and result["sentiment_score"] < 0
    ):
        raise RuntimeError("Unexpected routing or review signals")
    try:
        predict("   ")
    except HTTPError as exc:
        if exc.code != 422:
            raise
    else:
        raise RuntimeError("Blank input was accepted")
    print("Health, interface, prediction, review signals and input validation passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    check(parser.parse_args().port)
