"""Measure the selected classifier's validation accuracy by top-two score margin."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import load_npz

ROOT = Path(__file__).resolve().parents[1]
EDGES = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)


def build_reference(research, bundle):
    validation = research / "notebooks/02_text_representation/evidence/validation"
    training = research / "notebooks/03_model_evaluation/evidence"
    with (validation / "manifest.csv").open(encoding="utf8", newline="") as file:
        manifest = list(csv.DictReader(file))
    labels = np.load(validation / "y.npy", allow_pickle=False)
    manifest_labels = [int(row["label_id"]) for row in manifest]
    if not np.array_equal(labels, manifest_labels):
        raise ValueError("Validation labels and manifest rows do not match.")

    config = json.loads((bundle / "classifier.json").read_text(encoding="utf8"))
    model_file = training / "selected_model.joblib"
    model_hash = hashlib.sha256(model_file.read_bytes()).hexdigest()
    if model_hash != config["upstream_sha256"]["selected_model.joblib"]:
        raise ValueError("The exported bundle and fitted classifier must match.")
    model = joblib.load(model_file)
    features = load_npz(validation / "tfidf.npz")
    probabilities = model.predict_proba(features)
    top_two = np.argsort(-probabilities, axis=1, kind="stable")[:, :2]
    scores = np.take_along_axis(probabilities, top_two, axis=1)
    margins = scores[:, 0] - scores[:, 1]
    correct = model.classes_[top_two[:, 0]] == labels
    if not np.isclose(correct.mean(), config["selection"]["accuracy"]):
        raise ValueError("Computed accuracy differs from the saved validation result.")

    bins = []
    for low, high in zip(EDGES, EDGES[1:]):
        mask = (margins >= low) & (
            (margins <= high) if high == 1.0 else (margins < high)
        )
        n = int(mask.sum())
        if not n:
            raise ValueError(
                f"No validation examples in score margin interval {low} to {high}."
            )
        bins.append(
            dict(
                margin_low=low,
                margin_high=high,
                reference_total=n,
                reference_correct=int(correct[mask].sum()),
            )
        )
    if sum(group["reference_total"] for group in bins) != len(labels):
        raise ValueError(
            "Each validation example must belong to a score margin interval."
        )

    report = {
        "model_sha256": model_hash,
        "reference_split": "validation",
        "reference_total": len(labels),
        "description": "Validation complaints grouped by the difference between the first and second product scores. Counts pool products. The validation split was used for model selection.",
        "bins": bins,
    }
    path = bundle / "routing_reference.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("research", type=Path, nargs="?", default=ROOT)
    args = parser.parse_args()
    print(json.dumps(build_reference(args.research, ROOT / "bundle"), indent=2))
