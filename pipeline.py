"""Run the exported lexical classifier and annotate a cleaned complaint for review."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import spacy

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "notebooks" / "01_corpus_preparation"))
from corpus import clean_text

LEXEME = re.compile(r"[^\W_]+(?:['.,/-][^\W_]+)*", re.UNICODE)
URGENT = re.compile(
    r"\b(?:identity theft|unauthori[sz]ed (?:charge|transaction|withdrawal)|foreclosure|eviction|fraud(?:ulent)?|stolen (?:card|identity))\b",
    re.I,
)
NEGATIVE = set(
    "angry frustrated upset distressed disappointed worried outrageous terrible unacceptable stressful disappointed furious awful".split()
)
POSITIVE = set(
    "happy relieved pleased grateful helpful satisfied excellent thankful".split()
)
MAX_CHARS = 50000


def normalized_tokens(doc, stop):
    for token in doc:
        word = token.lower_
        if word == "n't":
            word = "not"
        if (
            word not in stop
            and word not in {"'s", "'d", "'re", "'ll", "'ve", "'m"}
            and LEXEME.fullmatch(word)
        ):
            yield word


class TicketError(ValueError):
    pass


class Router:
    def __init__(self, bundle=ROOT / "bundle"):
        config = json.loads((bundle / "classifier.json").read_text(encoding="utf8"))
        self.labels = config["labels"]
        self.model_id = config["upstream_sha256"]["selected_model.joblib"]
        self.vocabulary = config["vocabulary"]
        reference = json.loads(
            (bundle / "routing_reference.json").read_text(encoding="utf8")
        )
        if (
            reference["model_sha256"]
            != config["upstream_sha256"]["selected_model.joblib"]
        ):
            raise ValueError("Rebuild the routing reference for this classifier.")
        self.margin_bins = reference["bins"]
        self.stop = set(
            (bundle / "stopwords.txt").read_text(encoding="utf8").splitlines()
        )
        with np.load(bundle / "weights.npz", allow_pickle=False) as weights:
            self.coef, self.intercept, self.idf = (
                weights[k] for k in ("coef", "intercept", "idf")
            )
        self.nlp = spacy.load(bundle / "english", enable=["tok2vec", "ner"])

    def _predict(self, words):
        counts = Counter(words)
        counts.update(a + " " + b for a, b in zip(words, words[1:]))
        hits = [
            (self.vocabulary[k], n, k)
            for k, n in counts.items()
            if k in self.vocabulary
        ]
        if not hits:
            raise TicketError(
                "Enter a complaint with recognizable English product terms."
            )
        indices = [i for i, _, _ in hits]
        x = self.idf[indices] * np.array([n for _, n, _ in hits], dtype=np.float32)
        x /= np.linalg.norm(x)
        logits = self.coef[:, indices] @ x + self.intercept
        p = np.exp(logits - logits.max())
        p /= p.sum()
        label = int(np.argmax(p))
        contributions = self.coef[label, indices] * x
        phrases = [
            hits[i][2]
            for i in np.argsort(-contributions)
            if contributions[i] > 0 and " " in hits[i][2]
        ][:4]
        return label, p, phrases, hits, x

    def classify(self, words):
        label, scores, phrases, _, _ = self._predict(words)
        return label, float(scores[label]), phrases

    def explain(self, label, scores, hits, x):
        # The log probability ratio is linear even after softmax.
        other = int(np.argsort(-scores, kind="stable")[1])
        columns = [i for i, _, _ in hits]
        effects = x * (self.coef[label, columns] - self.coef[other, columns])
        order = np.argsort(-np.abs(effects), kind="stable")
        chosen = [i for i in order if effects[i] > 0][:5]
        chosen += [i for i in order if effects[i] < 0][:2]
        return {
            "terms": [dict(term=hits[i][2], count=hits[i][1], effect=float(effects[i]))
                      for i in chosen],
            "other_terms": float(effects.sum(dtype=np.float64) - sum(float(effects[i]) for i in chosen)),
            "intercept": float(self.intercept[label] - self.intercept[other]),
        }

    def _routing_check(self, scores):
        top, runner_up = np.argsort(-scores, kind="stable")[:2]
        margin = float(scores[top] - scores[runner_up])
        group = next(
            group
            for group in self.margin_bins
            if margin < group["margin_high"] or group["margin_high"] == 1.0
        )
        return dict(
            runner_up=self.labels[runner_up],
            runner_up_score=float(scores[runner_up]),
            margin=margin,
            **group,
        )

    def analyze(self, text, *, include_vector=False):
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_CHARS:
            raise TicketError(
                "Enter between 1 and 50,000 characters of complaint text."
            )
        if re.search(r"[\ud800-\udfff]", text):
            raise TicketError("Enter valid Unicode text.")
        clean = clean_text(text)
        doc = self.nlp(clean)
        words = list(normalized_tokens(doc, self.stop))
        label, scores, phrases, hits, x = self._predict(words)
        mentions = [
            {"text": e.text, "type": e.label_, "start": e.start_char, "end": e.end_char}
            for e in doc.ents
            if e.label_ in {"ORG", "MONEY", "DATE", "PRODUCT", "GPE", "TIME", "PERCENT"}
        ]
        urgent = list(dict.fromkeys(m.group().lower() for m in URGENT.finditer(clean)))
        tone = [t.lower_ for t in doc if t.lower_ in POSITIVE | NEGATIVE]
        polarity = sum(1 if t in POSITIVE else -1 for t in tone) / max(1, len(tone))
        result = {
            "label_id": label,
            "product": self.labels[label],
            "model_score": float(scores[label]),
            "routing_check": self._routing_check(scores),
            "urgency_matches": urgent,
            "sentiment_score": polarity,
            "sentiment_matches": tone,
            "clean_text": clean,
            "entities": mentions,
            "key_phrases": phrases,
            "explanation": self.explain(label, scores, hits, x),
        }
        if include_vector:
            result["vector"] = {i: float(v) for (i, _, _), v in zip(hits, x)}
        return result
