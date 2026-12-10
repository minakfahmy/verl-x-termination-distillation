"""Canonical serialization, hashing, seeding and JSONL I/O shared by generators and scorers.

Determinism rules (all generators must follow them):
- randomness only from ``rng_for(...)`` (a ``random.Random`` seeded from a SHA-256 derivation);
- never iterate over a set/dict whose order depends on ``hash()``; sort first;
- only ``random()``, ``randrange()``, ``choice()`` and ``shuffle()`` are used, whose algorithms
  have been stable across CPython 3.x for integer seeds.
"""
import hashlib
import json
import os
import random


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_hex(data):
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def derive_seed(*parts):
    """64-bit integer seed from an ordered tuple of parts (stable across platforms and runs)."""
    return int(sha256_hex("\x1f".join(str(p) for p in parts))[:16], 16)


def rng_for(*parts):
    return random.Random(derive_seed(*parts))


def weighted_choice(rng, options):
    """options: list of (key, weight) with weight > 0, in a deterministic order."""
    total = sum(w for _, w in options)
    x = rng.random() * total
    for key, w in options:
        x -= w
        if x < 0:
            return key
    return options[-1][0]


def write_jsonl(path, records):
    """Write records as canonical JSONL. Refuses to overwrite. Returns the file SHA-256."""
    data = "".join(canonical_json(r) + "\n" for r in records).encode("utf-8")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "xb") as f:
        f.write(data)
    return sha256_hex(data)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
