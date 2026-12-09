"""Export the feature extraction lexical representation and the locked model evaluation classifier."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def export(research, destination):
    artifacts = research / "notebooks/02_text_representation/evidence/artifacts"
    evidence = research / "notebooks/03_model_evaluation/evidence"
    selected = json.loads((evidence / "metrics.json").read_text())["selected"]
    if (selected["model"], selected["feature"]) != ("Logistic regression", "tfidf"):
        raise ValueError(
            "This exporter supports the selected TF-IDF logistic regression."
        )
    paths = [
        artifacts / "bow_vectorizer.joblib",
        artifacts / "tfidf_transformer.joblib",
        evidence / "selected_model.joblib",
    ]
    bow, tfidf, classifier = map(joblib.load, paths)
    with (research / "notebooks/02_text_representation/evidence/label_mapping.csv").open() as f:
        labels = {int(r["label_id"]): r["product"] for r in csv.DictReader(f)}
    assert (
        bow.ngram_range == (1, 2)
        and not bow.binary
        and not tfidf.sublinear_tf
        and tfidf.norm == "l2"
    )
    assert classifier.coef_.shape == (len(labels), len(bow.vocabulary_))
    destination.mkdir(exist_ok=True)
    config = {
        "selection": selected,
        "labels": [labels[i] for i in classifier.classes_],
        "vocabulary": {k: int(i) for k, i in bow.vocabulary_.items()},
        "upstream_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
        },
    }
    (destination / "classifier.json").write_text(
        json.dumps(config, ensure_ascii=True), encoding="utf8"
    )
    np.savez_compressed(
        destination / "weights.npz",
        idf=tfidf.idf_,
        coef=classifier.coef_,
        intercept=classifier.intercept_,
    )


if __name__ == "__main__":
    from build_routing_reference import build_reference

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "research",
        type=Path,
        help="Repository root containing the representation and evaluation evidence",
    )
    research = parser.parse_args().research
    bundle = ROOT / "bundle"
    export(research, bundle)
    build_reference(research, bundle)
