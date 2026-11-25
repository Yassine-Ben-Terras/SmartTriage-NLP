"""Annotate the selected corpus, write it, and aggregate corpus preparation evidence."""
import csv
import importlib.metadata
import json
import os
import random
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache

from corpus import SEED, SIZE, allocate, fingerprint, raw_patterns, selected_rows, source_sha256
import nltk
import numpy as np
import spacy
from langdetect import DetectorFactory, LangDetectException, detect
from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, WordNetLemmatizer

NEGATION = {"no", "not", "nor", "never", "cannot", "neither"}
LEXEME = re.compile(r"[^\W_]+(?:['.,/-][^\W_]+)*", re.UNICODE)
FINANCIAL_TERMS = (
    "credit card", "debit card", "checking account", "savings account", "prepaid card",
    "mortgage", "student loan", "personal loan", "payday loan", "auto loan",
    "money transfer", "credit report", "credit reporting", "debt collection",
)
FINANCIAL_PATTERN = re.compile(r"\b(?:" + "|".join(FINANCIAL_TERMS) + r")s?\b", re.I)
SAFE_EXAMPLES = {"charged", "charges", "disputed", "disputing", "payments", "accounts",
                 "reported", "reporting", "owed", "paying", "companies", "closed"}
EXPORT = "prepared_complaints.csv"
LINGUISTIC_SIZE = 5_000


def summarize(values):
    p01, median, p95, p99 = np.percentile(values, [1, 50, 95, 99])
    return dict(min=min(values), mean=float(np.mean(values)), median=float(median),
                p01=float(p01), p95=float(p95), p99=float(p99), max=max(values))


def local_nltk(path):
    folder = path / ".packages" / "nltk_data"
    if folder.is_dir() and str(folder) not in nltk.data.path:
        nltk.data.path.insert(0, str(folder))


def stop_words():
    return (set(stopwords.words("english")) | {"ca", "wo", "sha", "ai"}) - NEGATION


def lexical(token):
    lower = token.lower_
    if lower == "n't":
        return "not"
    if lower in {"'s", "'d", "'re", "'ll", "'ve", "'m"}:
        return None
    return lower if LEXEME.fullmatch(lower) else None


def lexical_key(text):
    return fingerprint(unicodedata.normalize("NFKC", text).casefold())


def qualify_selection(path, ranked, quotas, root):
    """Screen seeded candidates and draw reserves when a lexical key collides."""
    local_nltk(root)
    stop = stop_words()
    tokenizer = spacy.load("en_core_web_sm", exclude=[
        "tok2vec", "tagger", "parser", "senter", "ner", "attribute_ruler", "lemmatizer"
    ]).tokenizer
    keys = {}
    factor = 1
    while True:
        candidates = {
            label: group[:quotas[label] + factor * max(40, (quotas[label] + 19) // 20)]
            for label, group in ranked.items()
        }
        new_indices = {idx for group in candidates.values() for idx in group if idx not in keys}
        if not new_indices:
            raise ValueError("Insufficient distinct normalized narratives to meet all product quotas")
        for row in selected_rows(path, new_indices):
            tokens = [word for token in tokenizer(row["clean_text"])
                      if (word := lexical(token)) is not None and word not in stop]
            keys[row["source_row"] - 1] = lexical_key(" ".join(tokens)) if tokens else None
        labels_by_key, conflicts = {}, set()
        for label, group in candidates.items():
            for idx in group:
                key = keys[idx]
                if key is not None and labels_by_key.setdefault(key, label) != label:
                    conflicts.add(key)
        counts = Counter({"Candidate narratives scanned": len(keys), "Empty normalized view": 0,
                          "Conflicting normalized labels": 0, "Repeated normalized view": 0})
        retained = defaultdict(list)
        seen = set()
        for label, group in candidates.items():
            for idx in group:
                key = keys[idx]
                if key is None:
                    counts["Empty normalized view"] += 1
                elif key in conflicts:
                    counts["Conflicting normalized labels"] += 1
                elif key in seen:
                    counts["Repeated normalized view"] += 1
                else:
                    seen.add(key)
                    retained[label].append(idx)
        if all(len(retained[label]) >= quota for label, quota in quotas.items()):
            selected = {idx for label, quota in quotas.items() for idx in retained[label][:quota]}
            assert len(selected) == SIZE
            return selected, dict(counts)
        factor *= 2


def annotations(doc, stop, stem, lemma):
    normalized, stems, lemmas, source_tokens = [], [], [], []
    for token in doc:
        word = lexical(token)
        source_tokens.append(word)
        if word is None or word in stop:
            continue
        normalized.append(word)
        stems.append(stem(word))
        lemmas.append(lemma(word))
    return source_tokens, normalized, stems, lemmas


def fingerprint_check(csv_path, expected, source_hash):
    """Validate the serialized corpus independently of the in-memory aggregates."""
    with csv_path.open(encoding="utf-8", newline="") as handle:
        ids, texts, lexical_texts, products, count = set(), set(), set(), Counter(), 0
        for row in csv.DictReader(handle):
            count += 1
            text = row["clean_text"]
            digest = fingerprint(text.casefold())
            if row["complaint_id"] in ids or digest in texts:
                raise ValueError("Duplicate ID or cleaned narrative in serialized export")
            ids.add(row["complaint_id"])
            texts.add(digest)
            normalized_key = lexical_key(row["normalized_text"])
            if normalized_key in lexical_texts:
                raise ValueError("Duplicate normalized text in serialized export")
            lexical_texts.add(normalized_key)
            products[row["product"]] += 1
            if not all(row[field].strip() for field in ("complaint_id", "product", "raw_text", "clean_text", "normalized_text", "lemma_text", "stem_text")):
                raise ValueError("Empty required field in serialized export")
            if int(row["token_count"]) != len(row["normalized_text"].split()):
                raise ValueError("Token count mismatch in serialized export")
            if row["linguistic_sample"] == "yes":
                if any(text[e["start"]:e["end"]] != e["text"] for e in json.loads(row["entities"])):
                    raise ValueError("NER offset mismatch in serialized export")
            elif any(row[field] for field in ("entities", "pos_tags", "pos_aware_lemma_text")):
                raise ValueError("NER offset mismatch in serialized export")
    if count != SIZE or products != expected:
        raise ValueError("Serialized corpus count or product quotas differ")
    return {"rows": count, "unique_ids": len(ids), "unique_cleaned_texts": len(texts),
            "unique_normalized_texts": len(lexical_texts),
            "sha256": source_sha256(csv_path), "source_sha256": source_hash}


def process(path, selected, quotas, audit, output):
    local_nltk(output.parent)
    wordnet.ensure_loaded()
    pipeline = spacy.load("en_core_web_sm", exclude=["parser", "lemmatizer", "attribute_ruler"])
    stop = stop_words()
    porter = PorterStemmer()
    wordnet_lemma = WordNetLemmatizer()
    stem = lru_cache(maxsize=100_000)(lambda word: porter.stem(word) if word.isalpha() else word)
    tags = {"J": "a", "V": "v", "N": "n", "R": "r"}
    pos_lemma = lru_cache(maxsize=150_000)(
        lambda word, tag: wordnet_lemma.lemmatize(word, tags[tag]) if word.isalpha() and tag in tags else word)

    @lru_cache(maxsize=100_000)
    def lemma(word):
        if word.isalpha():
            for tag in ("N", "V", "J", "R"):
                base = pos_lemma(word, tag)
                if base != word:
                    return base
        return word

    DetectorFactory.seed = SEED
    language_indices = set(random.Random(SEED).sample(sorted(selected), 1000))
    language, language_rows = Counter(), []
    unigrams, bigrams, trigrams, document_freq = Counter(), Counter(), Counter(), Counter()
    pos, entity_counts, entity_documents, financial, examples = [Counter() for _ in range(5)]
    nouns, adjectives, months, sample_noise, products, missing, negated = (Counter() for _ in range(7))
    raw_lengths, cleaned_lengths, token_lengths, sample_dates = [], [], [], []
    stems_seen, lemmas_seen, companies, states = set(), set(), set(), set()
    class_terms = defaultdict(Counter)
    output.mkdir(parents=True, exist_ok=True)
    temp = output / (EXPORT + ".partial")
    complaints = list(selected_rows(path, selected))
    by_product = defaultdict(list)
    for row in complaints:
        by_product[row["product"]].append(row["source_row"])
    linguistic_quotas = allocate(by_product, LINGUISTIC_SIZE)
    linguistic_rng = random.Random(SEED + 1)
    linguistic_rows = {
        number for label in sorted(by_product)
        for number in linguistic_rng.sample(by_product[label], linguistic_quotas[label])
    }
    linguistic_texts = ((row["clean_text"], row["source_row"]) for row in complaints
                        if row["source_row"] in linguistic_rows)
    predicted = {number: doc for doc, number in pipeline.pipe(
        linguistic_texts, as_tuples=True, batch_size=64,
        n_process=int(os.getenv("NLP_PROCESSES", "1")))}
    assert len(predicted) == LINGUISTIC_SIZE
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = None
        for position, row in enumerate(complaints, start=1):
            tagged = predicted.pop(row["source_row"], None)
            doc = tagged if tagged is not None else pipeline.tokenizer(row["clean_text"])
            ordered, words, stems, lemmas = annotations(doc, stop, stem, lemma)
            if not words:
                raise ValueError(f"No lexical tokens at source row {row['source_row']}")
            raw_length, clean_length = len(row["raw_text"].split()), len(row["clean_text"].split())
            raw_lengths.append(raw_length)
            cleaned_lengths.append(clean_length)
            token_lengths.append(len(words))
            unigrams.update(words)
            document_freq.update(set(words))
            stems_seen.update(stems)
            lemmas_seen.update(lemmas)
            for word, root, base in zip(words, stems, lemmas):
                if word in SAFE_EXAMPLES:
                    examples[word, root, base] += 1
            for size, counter in ((2, bigrams), (3, trigrams)):
                windows = zip(*(ordered[offset:] for offset in range(size)))
                counter.update(" ".join(window) for window in windows
                               if None not in window and any(word not in stop for word in window))
            pos_view, tags_json, entities_json = "", "", ""
            if tagged is not None:
                pos.update(token.tag_ for token in doc if not token.is_space and not token.is_punct)
                pos_lemmas = []
                for token, word in zip(doc, ordered):
                    if word is None or word in stop:
                        continue
                    pos_lemmas.append(pos_lemma(word, token.tag_[:1]))
                    if not word.isalpha():
                        continue
                    if token.tag_.startswith("NN"):
                        nouns[word] += 1
                    elif token.tag_.startswith("JJ"):
                        adjectives[word] += 1
                pos_view = " ".join(pos_lemmas)
                entities = [{"label": e.label_, "start": e.start_char, "end": e.end_char, "text": e.text}
                            for e in doc.ents]
                entity_counts.update(e["label"] for e in entities)
                entity_documents.update({e["label"] for e in entities})
                tags_json = json.dumps([[t.text, t.tag_] for t in doc if not t.is_space],
                                       ensure_ascii=False, separators=(",", ":"))
                entities_json = json.dumps(entities, ensure_ascii=False, separators=(",", ":"))
            terms = [m[0].lower() for m in FINANCIAL_PATTERN.finditer(doc.text)]
            financial.update(terms)
            products[row["product"]] += 1
            sample_dates.append(row["date_received"])
            months[row["date_received"][:7]] += 1
            missing.update(key for key, value in row.items() if not str(value).strip())
            companies.add(row["company"])
            states.add(row["state"])
            class_terms[row["product"]].update(words)
            negated.update(set(words) & NEGATION)
            sample_noise.update(raw_patterns(row["raw_text"]))
            if row["source_row"] - 1 in language_indices:
                try:
                    lang = detect(row["clean_text"])
                except LangDetectException:
                    lang = "undetermined"
                language[lang] += 1
                language_rows.append((row["source_row"], lang))
            row.update(normalized_text=" ".join(words), stem_text=" ".join(stems), lemma_text=" ".join(lemmas),
                       linguistic_sample="yes" if tagged is not None else "no", pos_aware_lemma_text=pos_view,
                       raw_word_count=raw_length, clean_word_count=clean_length, token_count=len(words),
                       pos_tags=tags_json, entities=entities_json)
            if writer is None:
                writer = csv.DictWriter(handle, list(row))
                writer.writeheader()
            writer.writerow(row)
            if position % 5000 == 0:
                print(f"Processed {position:,} complaints", flush=True)
    assert products == quotas and sum(language.values()) == 1000
    validation = fingerprint_check(temp, quotas, audit["source_sha256"])
    temp.replace(output / EXPORT)
    vocabulary_frequency = sorted(Counter(unigrams.values()).items())
    summary = dict(
        seed=SEED, **audit, source_file=path.name, initial_records=len(selected), retained_records=validation["rows"],
        sample_products=dict(products), sample_dates=[min(sample_dates), max(sample_dates)],
        sample_months=dict(sorted(months.items())), sample_noise=dict(sample_noise),
        sample_missing=dict(missing), sample_companies=len(companies - {""}), sample_states=len(states - {""}),
        lengths={"Raw words": summarize(raw_lengths), "Clean words": summarize(cleaned_lengths),
                 "Normalized tokens": summarize(token_lengths)}, total_tokens=sum(unigrams.values()),
        vocab=len(unigrams), vocab_hapax=dict(vocabulary_frequency).get(1, 0),
        stem_vocab=len(stems_seen), lemma_vocab=len(lemmas_seen),
        top_words=[[word, count, document_freq[word]] for word, count in unigrams.most_common(100)],
        vocab_frequency=vocabulary_frequency,
        ngrams={"Bigrams": bigrams.most_common(20), "Trigrams": trigrams.most_common(20)},
        ngram_totals={"Bigrams": sum(bigrams.values()), "Trigrams": sum(trigrams.values())},
        pos=pos.most_common(), nouns=nouns.most_common(10), adjectives=adjectives.most_common(10),
        entities=entity_counts.most_common(), entity_documents=dict(entity_documents),
        finance_terms=financial.most_common(12), language=dict(language.most_common()),
        negation=dict(negated.most_common()), stem_examples=[[list(key), count] for key, count in examples.most_common(16)],
        class_words={label: class_terms[label].most_common(80) for label, _ in products.most_common(4)},
        validation=validation,
        linguistic_rows=len(linguistic_rows), linguistic_seed=SEED + 1, linguistic_products=linguistic_quotas,
        versions={name: importlib.metadata.version(name) for name in
                  ("numpy", "nltk", "spacy", "en_core_web_sm", "langdetect", "matplotlib", "wordcloud")},
    )
    with (output / "language_audit.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source_row", "predicted_language"])
        writer.writerows(language_rows)
    (output / "corpus_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary, raw_lengths, token_lengths
