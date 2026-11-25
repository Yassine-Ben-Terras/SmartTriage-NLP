"""Read, audit, deduplicate and sample the historical CFPB CSV."""
import csv
import hashlib
import html
import random
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

SEED = 42
SIZE = 100_000
SOURCE_NAME = "CCDB_Export_3_May_2021_through_October_2022.csv"
TEXT = "Consumer complaint narrative"
PRODUCT = "Product"
ID = "Complaint ID"
RECEIVED = "Date received"
METADATA = {
    "Date received": "date_received", "Sub-product": "sub_product",
    "Issue": "issue", "Sub-issue": "sub_issue", "Company": "company",
    "State": "state", "ZIP code": "zip_code", "Tags": "tags",
    "Submitted via": "submitted_via", "Date sent to company": "date_sent_to_company",
    "Company public response": "company_public_response",
    "Company response to consumer": "company_response_to_consumer",
    "Timely response?": "timely_response",
}
PATTERNS = {
    "HTML": re.compile(r"</?[a-zA-Z][^<>]*>"),
    "URL": re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>]+"),
    "Email": re.compile(r"(?i)\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b"),
    "Phone": re.compile(r"(?=[+(\d])(?<!\w)(?:\+?1[ .-]?)?(?:\(\d{3}\)[ .-]?|\d{3}[ .-])\d{3}[ .-]\d{4}\b"),
    "CFPB mask": re.compile(r"(?i)\b(?:x{2,}|x(?=[/.-]x))(?:[/.-]x+)*\b"),
    "Non-ASCII": re.compile(r"[^\x00-\x7f]"),
    "Money": re.compile(r"\$\s*\d"),
    "Repeated whitespace": re.compile(r"\s{2,}"),
}
CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
SPACE = re.compile(r"\s+")
WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?", re.UNICODE)
ENGLISH_MARKERS = set("the and with for this was have that from my they had would were their are not has but you what when who can did your there then because these been about into does will said please i've don't".split())
RULES = ("Blank narrative", "Blank product", "Invalid complaint ID", "Invalid receipt date",
         "Too little usable text", "Fails English-oriented screen", "Conflicting complaint ID",
         "Duplicate complaint ID", "Conflicting narrative product", "Duplicate cleaned narrative")
MASK_PREFIXES = ("xx", "x/x", "x.x", "x-x")


def raw_patterns(text):
    """Use cheap prechecks before the URL, email and redaction regex searches."""
    lower = text.lower()
    enabled = {
        "HTML": "<" in text, "URL": "http" in lower or "www." in lower, "Email": "@" in text,
        "CFPB mask": any(prefix in lower for prefix in MASK_PREFIXES),
        "Non-ASCII": not text.isascii(), "Money": "$" in text,
    }
    return (name for name, expr in PATTERNS.items() if enabled.get(name, True) and expr.search(text))


def clean_text(text):
    """Keep case, punctuation and currency for contextual analysis."""
    text = unicodedata.normalize("NFKC", html.unescape(text))
    text = text.translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'}))
    lower = text.lower()
    if "<" in text:
        text = PATTERNS["HTML"].sub(" ", text)
    if "http" in lower or "www." in lower:
        text = PATTERNS["URL"].sub(lambda m: m[0][len(m[0].rstrip(".,!?;:)]")):], text)
    if "@" in text:
        text = PATTERNS["Email"].sub(" ", text)
    text = PATTERNS["Phone"].sub(" ", text)
    if any(prefix in lower for prefix in MASK_PREFIXES):
        text = PATTERNS["CFPB mask"].sub(" ", text)
    return SPACE.sub(" ", CONTROL.sub(" ", text)).strip()


def fingerprint(text):
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def rows(path):
    csv.field_size_limit(10_000_000)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        expected = {ID, TEXT, PRODUCT, *METADATA}
        if len(reader.fieldnames) != len(expected) or set(reader.fieldnames) != expected:
            raise ValueError(f"Unexpected CSV schema: {reader.fieldnames}")
        for index, row in enumerate(reader):
            if None in row or None in row.values():
                raise ValueError(f"Malformed source record {index + 1}")
            yield index, row


def source_sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def scan(path):
    """Audit the full export and choose eligible representatives before sampling."""
    missing, reasons, labels, years, noise, raw_repeats = (Counter() for _ in range(6))
    ids, repeated_values, raw_texts, raw_rows, candidates = {}, {}, set(), set(), []
    dates, outside_period, date_min, date_max = 0, 0, "9999", ""
    exact_rows = duplicate_ids = 0
    for index, row in rows(path):
        missing.update(key for key, value in row.items() if not value.strip())
        row_hash = fingerprint(repr(tuple(row.values())))
        exact_rows += row_hash in raw_rows
        raw_rows.add(row_hash)
        original = row[TEXT].strip()
        label, complaint_id, received = (row[field].strip() for field in (PRODUCT, ID, RECEIVED))
        if label:
            labels[label] += 1
        if original:
            raw_key = fingerprint(original)
            raw_repeats["repeated"] += raw_key in raw_texts
            raw_texts.add(raw_key)
        try:
            received = date.fromisoformat(received).isoformat()
        except ValueError:
            received = ""
            dates += 1
        if received:
            date_min, date_max = min(date_min, received), max(date_max, received)
            years[received[:4]] += 1
            outside_period += not "2021-05-01" <= received <= "2022-10-31"
        if complaint_id.isascii() and complaint_id.isdecimal():
            duplicate_ids += complaint_id in ids
            ids.setdefault(complaint_id, False)
        if not original:
            reasons[RULES[0]] += 1
            continue
        noise.update(raw_patterns(original))
        if not label:
            reasons[RULES[1]] += 1
            continue
        if complaint_id not in ids:
            reasons[RULES[2]] += 1
            continue
        clean = clean_text(original)
        # Ignore masked values, formatting and case when comparing narratives.
        key = fingerprint(clean.casefold())
        existing = repeated_values.setdefault(complaint_id, (label, key))
        ids[complaint_id] |= existing != (label, key)
        if not received:
            reasons[RULES[3]] += 1
            continue
        words = WORD.findall(clean.casefold())
        informative = set(words) - ENGLISH_MARKERS
        if len(words) < 10 or len(informative) < 5:
            reasons[RULES[4]] += 1
            continue
        if len(set(words) & ENGLISH_MARKERS) < 2:
            reasons[RULES[5]] += 1
            continue
        candidates.append((index, complaint_id, label, key))

    row_count = index + 1
    del raw_rows, raw_texts, repeated_values
    id_seen, text_product, conflicting_text = set(), {}, set()
    unique_ids = []
    for idx, complaint_id, label, key in candidates:
        if ids[complaint_id]:
            reasons[RULES[6]] += 1
        elif complaint_id in id_seen:
            reasons[RULES[7]] += 1
        else:
            id_seen.add(complaint_id)
            unique_ids.append((idx, label, key))
            if text_product.setdefault(key, label) != label:
                conflicting_text.add(key)

    grouped, seen = defaultdict(list), set()
    for idx, label, key in unique_ids:
        if key in conflicting_text:
            reasons[RULES[8]] += 1
        elif key in seen:
            reasons[RULES[9]] += 1
        else:
            seen.add(key)
            grouped[label].append(idx)

    eligible = {label: len(grouped[label]) for label in sorted(grouped)}
    assert sum(eligible.values()) + sum(reasons.values()) == row_count
    audit = dict(rows=row_count, columns=list(row), missing=dict.fromkeys(row, 0) | dict(missing),
                 raw_exact_duplicate_rows=exact_rows, repeated_source_ids=duplicate_ids,
                 repeated_source_narratives=raw_repeats["repeated"], source_products=dict(labels),
                 source_years=dict(years), source_dates=[date_min, date_max],
                 invalid_dates=dates, outside_filename_period=outside_period,
                 detected_noise=dict(noise), exclusions={rule: reasons[rule] for rule in RULES},
                 eligible_products=eligible, eligible=sum(eligible.values()), source_bytes=path.stat().st_size,
                 source_sha256=source_sha256(path), source_name=path.name)
    return audit, grouped


def allocate(strata, size):
    """Hamilton quotas, with a one-record floor for each available product."""
    total = sum(map(len, strata.values()))
    if not len(strata) <= size <= total:
        raise ValueError(f"Cannot draw {size:,} rows across {len(strata)} products from {total:,} eligible rows")
    numerators = {label: len(group) * size for label, group in strata.items()}
    quotas = {label: max(1, numerator // total) for label, numerator in numerators.items()}
    while sum(quotas.values()) < size:
        label = min((k for k in quotas if quotas[k] < len(strata[k])),
                    key=lambda k: (quotas[k] * total - numerators[k], k))
        quotas[label] += 1
    while sum(quotas.values()) > size:
        label = min((k for k in quotas if quotas[k] > 1),
                    key=lambda k: (numerators[k] - quotas[k] * total, k))
        quotas[label] -= 1
    return quotas


def draw(strata, size=SIZE, seed=SEED):
    """Create a reproducible random rank without replacement in each stratum."""
    quotas = allocate(strata, size)
    rng = random.Random(seed)
    ranked = {}
    for label in sorted(strata):
        ranked[label] = strata[label].copy()
        rng.shuffle(ranked[label])
    return quotas, ranked


def selected_rows(path, indices):
    for index, row in rows(path):
        if index in indices:
            yield {
                "complaint_id": row[ID].strip(), "product": row[PRODUCT].strip(),
                "source_row": index + 1, "source_file": path.name,
                **{target: row[source].strip() for source, target in METADATA.items()},
                "raw_text": row[TEXT],
                "clean_text": clean_text(row[TEXT]),
            }
