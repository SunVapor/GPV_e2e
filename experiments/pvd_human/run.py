"""Run PVD baseline on the same blog dataset.

Usage:
    python experiments/pvd_human/run.py [--sample N] [--seed S]
"""

import json
import sys
import random
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.pvd import load_lexicon, score_blogs
from src.prompt import VALUE_KEYS
from src.sampling import balanced_sample

PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "filtered_blogs.json"
OUTPUT_PATH = PROJECT_ROOT / "results" / "pvd_human" / "measurements.jsonl"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(DATA_PATH) as f:
        all_blogs = json.load(f)

    if args.sample:
        blogs = balanced_sample(all_blogs, args.sample, args.seed)
    else:
        blogs = all_blogs

    print(f"Scoring {len(blogs)} blogs with PVD ...")
    lexicon = load_lexicon()
    results = score_blogs(blogs, lexicon)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Summary stats
    for v in VALUE_KEYS:
        scores = [r["values"][v] for r in results]
        mean = sum(scores) / len(scores)
        print(f"  {v:20s}: mean={mean:.2f} per 1000 words")

    print(f"\nSaved {len(results)} results to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
