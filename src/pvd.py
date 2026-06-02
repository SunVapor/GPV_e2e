"""Personal Values Dictionary (PVD) scorer.

Implements Ponizovskiy et al. (2020) dictionary-based value measurement.
Ref: European Journal of Personality, 34(5), 885-902.
"""

import re
import json
from collections import defaultdict
from pathlib import Path

import requests

from .prompt import VALUE_KEYS

PVD_URL = "https://osf.io/download/vy475/"
PVD_CACHE = Path(__file__).parent.parent / "data" / "pvd_refined.json"

# Schwartz value mapping in PVD file
VALUE_MAP = {
    '1': 'Security', '2': 'Conformity', '3': 'Tradition', '4': 'Benevolence',
    '5': 'Universalism', '6': 'Self-Direction', '7': 'Stimulation', '8': 'Hedonism',
    '9': 'Achievement', '10': 'Power'
}


def load_lexicon() -> dict[str, set[str]]:
    """Load the PVD lexicon, caching locally."""
    if PVD_CACHE.exists():
        with open(PVD_CACHE) as f:
            data = json.load(f)
            return {k: set(v) for k, v in data.items()}

    print("Downloading PVD lexicon ...")
    r = requests.get(PVD_URL, timeout=30)
    r.raise_for_status()

    lexicon = defaultdict(set)
    in_lexicon = False
    for line in r.text.strip().split('\n'):
        line = line.strip()
        if line == '%':
            in_lexicon = True
            continue
        if not in_lexicon or not line:
            continue
        parts = line.split('\t')
        if len(parts) >= 2:
            word = parts[0].strip().lower()
            val_num = parts[1].strip()
            if val_num in VALUE_MAP:
                lexicon[VALUE_MAP[val_num]].add(word)

    # Cache
    PVD_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(PVD_CACHE, "w") as f:
        json.dump({k: sorted(v) for k, v in lexicon.items()}, f)

    return dict(lexicon)


def tokenize(text: str) -> list[str]:
    """Simple tokenization: lowercase words, strip punctuation."""
    return re.findall(r"[a-zA-Z]+", text.lower())


def score_text(text: str, lexicon: dict[str, set[str]] | None = None) -> dict[str, float]:
    """Score a text with PVD. Returns dict of value -> normalized frequency per 1000 words.

    Normalization follows the standard PVD approach: frequency per 1000 words.
    """
    if lexicon is None:
        lexicon = load_lexicon()

    tokens = tokenize(text)
    n_tokens = len(tokens)
    if n_tokens == 0:
        return {v: 0.0 for v in VALUE_KEYS}

    counts = {v: 0 for v in VALUE_KEYS}
    for token in tokens:
        for value, words in lexicon.items():
            if token in words:
                counts[value] += 1

    return {v: c / n_tokens * 1000 for v, c in counts.items()}


def score_blogs(blogs: list[dict], lexicon: dict[str, set[str]] | None = None) -> list[dict]:
    """Score multiple blogs with PVD. Returns results compatible with analyze pipeline."""
    if lexicon is None:
        lexicon = load_lexicon()

    results = []
    for blog in blogs:
        values = score_text(blog["text"], lexicon)
        results.append({
            "blog_id": blog["filename"],
            "values": values,
            "gender": blog.get("gender", ""),
            "age": blog.get("age", ""),
            "word_count": blog.get("word_count", 0),
        })
    return results
