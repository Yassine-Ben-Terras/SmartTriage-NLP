"""Verify the published archive and replay the classifier without retraining."""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def check(condition, message):
    if not condition:
        raise SystemExit(message)


def verify(full=False):
    hashes = json.loads((ROOT / "data/checksums.json").read_text())
    source = next(ROOT / name for name in hashes if name.startswith("data/CCDB"))
    for name, expected in hashes.items():
        file = ROOT / name
        check(file.is_file(), f"Missing {name}. Run git lfs pull from the project root.")
        with file.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        check(digest == expected, f"Checksum mismatch for {name}. For an LFS pointer run git lfs pull.")
    print(f"Verified {len(hashes)} files including {source.name}", flush=True)
    with (ROOT / "data/splits.csv").open(newline="") as handle:
        rows = {r["complaint_id"]: r for r in csv.DictReader(handle)}
    counts = Counter(r["split"] for r in rows.values())
    check(counts == dict(train=70000, validation=15000, test=15000), "Invalid split membership")
    labels = json.loads((ROOT / "bundle/classifier.json").read_text())["labels"]
    if full:
        from pipeline import Router, clean_text, normalized_tokens
        router = Router()
    csv.field_size_limit(10000000)
    correct = total = 0
    with source.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        key, product, text = map(header.index, ["Complaint ID", "Product", "Consumer complaint narrative"])
        for num, record in enumerate(reader, 1):
            item = rows.pop(record[key], None)
            if item is None:
                continue
            truth = int(item["label_id"])
            check(record[product] == labels[truth] and record[text].strip(), f"Source mismatch at record {num}")
            if full and item["split"] == "test":
                doc = router.nlp.make_doc(clean_text(record[text]))
                words = list(normalized_tokens(doc, router.stop))
                prediction = router.classify(words)[0]
                check(prediction == int(item["predicted_label"]), f"Prediction mismatch at record {num}")
                total += 1
                correct += int(prediction == truth)
                if total % 3000 == 0:
                    print(f"Replayed {total:,} predictions", flush=True)
    check(num == 977426 and not rows, "Incomplete source archive or missing IDs")
    print(f"{num:,} source rows. Verified IDs, products and narrative presence for {dict(counts)}.")
    if full:
        check(total == 15000 and correct == 12777, "Unexpected test results")
        print(f"{total:,} predictions reproduced. Correct: {correct:,} ({correct / total:.2%}).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Also classify all 15,000 test narratives")
    verify(parser.parse_args().full)
