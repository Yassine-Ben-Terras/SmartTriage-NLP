"""Fetch the optional pretrained inputs for the feature comparison."""
import hashlib
from pathlib import Path
import shutil
from urllib.request import urlopen

MODELS = Path(__file__).resolve().parents[1] / "notebooks/02_text_representation/.models"
REV = "30b0a37ccaaa32f332884b96992754e246e48c5f"
BERT = f"https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/resolve/{REV}/"
GLOVE = "https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fetch(url, name, expected):
    path = MODELS / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and digest(path) == expected:
        print("Verified", name)
        return
    tmp = path.with_suffix(path.suffix + ".part")
    with urlopen(url, timeout=120) as response, tmp.open("wb") as target:
        shutil.copyfileobj(response, target)
    if digest(tmp) != expected:
        raise ValueError(f"Unexpected SHA-256 for {name}. File was not installed.")
    tmp.replace(path)
    print("Installed", name)


if __name__ == "__main__":
    fetch(GLOVE, "glove-wiki-gigaword-100.gz", "4934d4708bf3d65f28fc984dbbfa18af9cbd2505d166a7258a1a957808559b43")
    fetch(BERT + "model.safetensors", "bert/model.safetensors", "7fb69ad9f6866d8983183c930e33828f326470bf6ad8bbb2ad4ed957a92e9414")
    fetch(BERT + "config.json", "bert/config.json", "508e1f01aae55d73355cbdd82609be2f43ba5a0d3428837adbe56cf8391f8b39")
    fetch(BERT + "vocab.txt", "bert/vocab.txt", "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3")
    (MODELS / "bert/revision.txt").write_text(REV + "\n", encoding="ascii")
