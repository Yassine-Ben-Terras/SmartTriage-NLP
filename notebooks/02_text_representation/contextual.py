"""Run BERT-Tiny in a clean Windows process and persist a verifiable cache."""
import torch

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import BertModel, BertTokenizerFast

MODEL = "google/bert_uncased_L-2_H-128_A-2"
MAX_LENGTH = 128
BATCH_SIZE = 96
SPLITS = ("train", "validation", "test")


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def export(texts, destination, tokenizer, model):
    temporary = destination.with_suffix(".partial.npy")
    dim = model.config.hidden_size
    matrix = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=(len(texts), dim))
    content_ids, lengths = [], []
    for base in range(0, len(texts), 512):
        encoded = tokenizer(texts.iloc[base:base + 512].tolist(), add_special_tokens=False,
                            truncation=False, verbose=False)
        for ids in encoded["input_ids"]:
            lengths.append(len(ids) + 2)
            content_ids.append(ids[:MAX_LENGTH - 2])
    order = np.argsort(np.minimum(lengths, MAX_LENGTH), kind="stable")
    empty = 0
    with torch.inference_mode():
        for offset in range(0, len(order), BATCH_SIZE):
            batch = order[offset:offset + BATCH_SIZE]
            width = max(len(content_ids[index]) for index in batch) + 2
            ids = np.full((len(batch), width), tokenizer.pad_token_id, dtype=np.int64)
            attention = np.zeros_like(ids)
            valid = np.zeros_like(ids, dtype=bool)
            for position, index in enumerate(batch):
                tokens = content_ids[index]
                stop = len(tokens) + 1
                ids[position, 0] = tokenizer.cls_token_id
                ids[position, 1:stop] = tokens
                ids[position, stop] = tokenizer.sep_token_id
                attention[position, :stop + 1] = 1
                valid[position, 1:stop] = True
                empty += not tokens
            hidden = model(input_ids=torch.from_numpy(ids),
                           attention_mask=torch.from_numpy(attention)).last_hidden_state
            mask = torch.from_numpy(valid).unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            matrix[batch] = pooled.numpy()
            if offset % (50 * BATCH_SIZE) == 0:
                print(f"BERT {destination.parent.name}: {min(offset + len(batch), len(texts)):,}/{len(texts):,}",
                      flush=True)
    matrix.flush()
    del matrix
    temporary.replace(destination)
    truncated = sum(length > MAX_LENGTH for length in lengths)
    return {"documents": len(texts), "truncated_documents": truncated,
            "truncation_pct": 100 * truncated / len(texts),
            "mean_original_token_length": sum(lengths) / len(texts), "empty_content_documents": empty}


def main(output, model_dir, use_cache):
    metadata_path = output / "artifacts" / "bert_run.json"
    signature = {"model": MODEL, "revision": (model_dir / "revision.txt").read_text().strip(),
                 "max_length": MAX_LENGTH, "batch_size": BATCH_SIZE, "torch": torch.__version__,
                 "weights_sha256": file_hash(model_dir / "model.safetensors"),
                 "implementation_sha256": file_hash(Path(__file__)),
                 "texts_sha256": {s: file_hash(output / s / "texts.csv") for s in SPLITS}}
    if use_cache and metadata_path.is_file():
        old = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (old["signature"] == signature and
            all((output / s / "bert.npy").is_file() and
                file_hash(output / s / "bert.npy") == old["matrix_hashes"][s] for s in SPLITS)):
            print("Validated and reused the complete BERT-Tiny extraction.", flush=True)
            return
    start = time.perf_counter()
    torch.manual_seed(42)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.set_num_interop_threads(1)
    tokenizer = BertTokenizerFast.from_pretrained(model_dir, do_lower_case=True, local_files_only=True)
    model = BertModel.from_pretrained(model_dir, local_files_only=True, use_safetensors=True,
                                      add_pooling_layer=False).eval()
    assert model.config.hidden_size == 128 and model.config.num_hidden_layers == 2 and len(tokenizer) == 30_522
    artifact = output / "artifacts"
    tokenizer.save_pretrained(artifact / "bert_tokenizer")
    coverage = {}
    for split in SPLITS:
        texts = pd.read_csv(output / split / "texts.csv", usecols=["clean_text"],
                            dtype="string", keep_default_na=False)["clean_text"]
        coverage[split] = export(texts, output / split / "bert.npy", tokenizer, model)
    config = {"model": MODEL, "revision": signature["revision"], "weights_sha256": signature["weights_sha256"],
              "dimension": model.config.hidden_size, "max_length": MAX_LENGTH, "vocabulary": len(tokenizer),
              "pooling": "mean of final hidden states excluding padding and special tokens"}
    (artifact / "bert_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    record = {"signature": signature, "coverage": coverage, "config": config,
              "seconds": time.perf_counter() - start,
              "matrix_hashes": {s: file_hash(output / s / "bert.npy") for s in SPLITS}}
    pending = metadata_path.with_suffix(".partial.json")
    pending.write_text(json.dumps(record, indent=2), encoding="utf-8")
    pending.replace(metadata_path)
    print("BERT extraction complete for all three partitions.", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), "--reuse" in sys.argv[3:])
