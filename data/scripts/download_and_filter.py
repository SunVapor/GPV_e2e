"""Download Blog Authorship Corpus and filter per GPV paper criteria.

Paper criteria (Appendix C.1):
- gender field is not empty
- word count > 1000
- text does not contain: "http", "urlLink", ":)", "*", "=)", "&nbsp", "<U"

Usage:
    python data/scripts/download_and_filter.py
"""

import zipfile
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter

import requests

DATA_URL = "https://huggingface.co/datasets/barilan/blog_authorship_corpus/resolve/main/data/blogs.zip"
OUTPUT_PATH = Path(__file__).parent.parent / "filtered_blogs.json"
TMP_ZIP = "/tmp/blogs_hf.zip"

BAD_STRINGS = ["http", "urlLink", ":)", "*", "=)", "&nbsp", "<U"]


def download_corpus():
    """Download the zip file if not cached."""
    if os.path.exists(TMP_ZIP) and os.path.getsize(TMP_ZIP) > 100_000_000:
        print(f"Using cached {TMP_ZIP} ({os.path.getsize(TMP_ZIP)/1e6:.0f} MB)")
        return TMP_ZIP

    print(f"Downloading from {DATA_URL} ...")
    r = requests.get(DATA_URL, timeout=300, stream=True)
    r.raise_for_status()
    with open(TMP_ZIP, "wb") as f:
        for chunk in r.iter_content(chunk_size=8192):
            f.write(chunk)
    print(f"Downloaded {os.path.getsize(TMP_ZIP)/1e6:.0f} MB")
    return TMP_ZIP


def parse_filename(fname: str) -> dict | None:
    """Parse: {id}.{gender}.{age}.{industry}.{astrological_sign}.xml"""
    base = os.path.basename(fname).replace(".xml", "")
    parts = base.split(".")
    if len(parts) < 3:
        return None
    return {
        "id": parts[0],
        "gender": parts[1],
        "age": parts[2],
        "industry": parts[3] if len(parts) > 3 else "Unknown",
        "astrological_sign": parts[4] if len(parts) > 4 else "Unknown",
    }


def extract_text(xml_bytes: bytes) -> tuple[str, int]:
    """Extract text from blog XML. Returns (text, word_count)."""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return "", 0
    texts = []
    for elem in root.iter():
        if elem.text and elem.text.strip():
            texts.append(elem.text.strip())
    text = " ".join(texts)
    return text, len(text.split())


def filter_corpus(zip_path: str) -> list[dict]:
    """Extract and filter blogs. Returns list of blog dicts."""
    filtered = []
    stats = Counter()

    with zipfile.ZipFile(zip_path, "r") as zf:
        xml_files = [f for f in zf.namelist() if f.endswith(".xml")]
        print(f"Processing {len(xml_files)} XML files ...")

        for fname in xml_files:
            info = parse_filename(fname)
            if info is None:
                stats["bad_filename"] += 1
                continue

            if not info["gender"] or info["gender"].lower() in ("unknown", ""):
                stats["gender_empty"] += 1
                continue

            text, wc = extract_text(zf.read(fname))
            if wc <= 1000:
                stats["word_count_low"] += 1
                continue

            if any(bs in text.lower() for bs in BAD_STRINGS):
                stats["contains_bad_string"] += 1
                continue

            filtered.append({
                "filename": fname,
                "text": text,
                "word_count": wc,
                **info,
            })
            stats["kept"] += 1

    print(f"Stats: {dict(stats)}")
    print(f"Remaining: {len(filtered)} blogs")
    return filtered


def main():
    zip_path = download_corpus()
    blogs = filter_corpus(zip_path)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(blogs, f, ensure_ascii=False)
    print(f"Saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
