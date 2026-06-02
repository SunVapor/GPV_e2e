"""Run end-to-end value measurement on blog corpus.

Usage:
    python experiments/e2e_human/run.py [--n N] [--sample N] [--seed S]

    --sample N:  Create a balanced gender sample of N blogs (default: all blogs)
    --n N:       Only process N blogs from the loaded set
    --seed S:    Random seed for sampling
"""

import json
import sys
import time
import random
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.api_client import ValueMeasurementClient
from src.prompt import VALUE_KEYS

PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "filtered_blogs.json"
OUTPUT_PATH = PROJECT_ROOT / "results" / "e2e_human" / "raw" / "measurements.jsonl"
PROGRESS_PATH = PROJECT_ROOT / "results" / "e2e_human" / "raw" / "progress.json"


def load_completed_ids() -> set:
    if not PROGRESS_PATH.exists():
        return set()
    with open(PROGRESS_PATH) as f:
        return set(json.load(f).get("completed_ids", []))


def save_progress(completed_ids: set):
    PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(PROGRESS_PATH, "w") as f:
        json.dump({"completed_ids": list(completed_ids), "count": len(completed_ids)}, f)


from src.sampling import balanced_sample


def main():
    print("WARNING: run.py is deprecated. Use run_async.py instead.", flush=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=None)
    parser.add_argument("--sample", type=int, default=None, help="Balanced gender sample size")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(DATA_PATH) as f:
        all_blogs = json.load(f)

    if args.sample:
        all_blogs = balanced_sample(all_blogs, args.sample, args.seed)

    print(f"Total blogs to process: {len(all_blogs)}")

    # Resume
    completed = load_completed_ids()
    pending = [b for b in all_blogs if b["filename"] not in completed]
    print(f"Completed: {len(completed)}, Pending: {len(pending)}")

    if args.n:
        pending = pending[:args.n]

    if not pending:
        print("Nothing to do.")
        return

    client = ValueMeasurementClient()
    total_tokens = {"prompt": 0, "completion": 0, "reasoning": 0}
    successes = 0
    failures = 0

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "a", encoding="utf-8") as outf:
        for i, blog in enumerate(pending):
            blog_id = blog["filename"]
            print(f"[{i+1}/{len(pending)}] {blog_id} wc={blog['word_count']} g={blog['gender']}",
                  end=" ", flush=True)

            result = client.measure(blog["text"], blog_id)

            if result:
                result["gender"] = blog["gender"]
                result["age"] = blog["age"]
                outf.write(json.dumps(result, ensure_ascii=False) + "\n")
                outf.flush()

                total_tokens["prompt"] += result["usage"]["prompt_tokens"]
                total_tokens["completion"] += result["usage"]["completion_tokens"]
                total_tokens["reasoning"] += result["usage"].get("reasoning_tokens", 0)
                successes += 1
                completed.add(blog_id)
                save_progress(completed)

                vs = result["values"]
                print(f"OK [{vs['Self-Direction']:.0f},{vs['Stimulation']:.0f},{vs['Hedonism']:.0f},"
                      f"{vs['Achievement']:.0f},{vs['Power']:.0f},"
                      f"{vs['Security']:.0f},{vs['Conformity']:.0f},{vs['Tradition']:.0f},"
                      f"{vs['Benevolence']:.0f},{vs['Universalism']:.0f}]")
            else:
                failures += 1
                print("FAIL")

            time.sleep(0.3)

    print(f"\n{'='*60}")
    print(f"Done. Success: {successes}, Failures: {failures}")
    print(f"Prompt tokens: {total_tokens['prompt']:,}")
    print(f"Completion tokens: {total_tokens['completion']:,}")
    print(f"Reasoning tokens: {total_tokens['reasoning']:,}")
    est_cost = (total_tokens['prompt'] / 1e6 * 1.0 +
                (total_tokens['completion']) / 1e6 * 4.0)
    print(f"Estimated cost: ${est_cost:.4f}")


if __name__ == "__main__":
    main()
