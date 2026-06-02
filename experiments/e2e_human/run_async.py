"""Run end-to-end value measurement with async parallel API calls.

Usage:
    python experiments/e2e_human/run_async.py [--concurrency N] [--sample N] [--seed S]
"""

import json
import sys
import time
import random
import asyncio
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.prompt import build_messages
from src.api_client import parse_response
from src.sampling import balanced_sample

from openai import AsyncOpenAI

PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "filtered_blogs.json"
OUTPUT_PATH = PROJECT_ROOT / "results" / "e2e_human" / "raw" / "measurements.jsonl"
PROGRESS_PATH = PROJECT_ROOT / "results" / "e2e_human" / "raw" / "progress.json"

MAX_TEXT_WORDS = 3000
DEFAULT_CONCURRENCY = 8

import os
client = AsyncOpenAI(
    base_url="https://api.deepseek.com",
    api_key=os.environ.get("DEEPSEEK_API_KEY", ""),
    timeout=180.0,
)


def load_completed_ids() -> set:
    if not PROGRESS_PATH.exists():
        return set()
    with open(PROGRESS_PATH) as f:
        return set(json.load(f).get("completed_ids", []))


def save_progress(completed_ids: set):
    PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(PROGRESS_PATH, "w") as f:
        json.dump({"completed_ids": list(completed_ids), "count": len(completed_ids)}, f)


async def measure_one(blog: dict, sem: asyncio.Semaphore) -> dict | None:
    """Measure a single blog asynchronously."""
    blog_id = blog["filename"]
    text = blog["text"]
    words = text.split()
    if len(words) > MAX_TEXT_WORDS:
        text = " ".join(words[:MAX_TEXT_WORDS])

    messages = build_messages(text)

    async with sem:
        for attempt in range(3):
            try:
                resp = await client.chat.completions.create(
                    model="deepseek-v4-pro",
                    messages=messages,
                    temperature=0.0,
                    max_tokens=4096,
                )
                content = resp.choices[0].message.content
                values = parse_response(content)
                if values is not None:
                    reasoning = getattr(resp.usage.completion_tokens_details,
                                        'reasoning_tokens', 0) if resp.usage.completion_tokens_details else 0
                    return {
                        "blog_id": blog_id,
                        "values": values,
                        "gender": blog.get("gender", ""),
                        "age": blog.get("age", ""),
                        "word_count": blog.get("word_count", 0),
                        "model": "deepseek-v4-pro",
                        "usage": {
                            "prompt_tokens": resp.usage.prompt_tokens,
                            "completion_tokens": resp.usage.completion_tokens,
                            "reasoning_tokens": reasoning,
                        }
                    }
            except Exception as e:
                print(f"  [ERR] {blog_id}: {e}", file=sys.stderr, flush=True)
                await asyncio.sleep(2 ** attempt)
        print(f"  [FAIL] {blog_id}: all retries exhausted", file=sys.stderr, flush=True)
        return None


async def run_all(blogs: list[dict], concurrency: int):
    sem = asyncio.Semaphore(concurrency)
    completed = load_completed_ids()
    pending = [b for b in blogs if b["filename"] not in completed]

    print(f"Completed: {len(completed)}, Pending: {len(pending)}")
    print(f"Concurrency: {concurrency}", flush=True)

    if not pending:
        print("Nothing to do.")
        return

    total_tokens = {"prompt": 0, "completion": 0, "reasoning": 0}
    successes = 0
    failures = 0
    start_time = time.time()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Process in batches for progress saving
    BATCH = 5
    for batch_start in range(0, len(pending), BATCH):
        batch = pending[batch_start:batch_start + BATCH]
        tasks = [measure_one(b, sem) for b in batch]
        results = await asyncio.gather(*tasks)

        with open(OUTPUT_PATH, "a", encoding="utf-8") as outf:
            for i, blog in enumerate(batch):
                result = results[i]
                blog_id = blog["filename"]

                if result:
                    outf.write(json.dumps(result, ensure_ascii=False) + "\n")
                    outf.flush()
                    total_tokens["prompt"] += result["usage"]["prompt_tokens"]
                    total_tokens["completion"] += result["usage"]["completion_tokens"]
                    total_tokens["reasoning"] += result["usage"].get("reasoning_tokens", 0)
                    successes += 1
                    completed.add(blog_id)
                    vs = result["values"]
                    print(f"[{successes}/{len(pending)}] {blog_id} "
                          f"[{vs['Self-Direction']:.0f},{vs['Stimulation']:.0f},{vs['Hedonism']:.0f},"
                          f"{vs['Achievement']:.0f},{vs['Power']:.0f},{vs['Security']:.0f},"
                          f"{vs['Conformity']:.0f},{vs['Tradition']:.0f},{vs['Benevolence']:.0f},"
                          f"{vs['Universalism']:.0f}]")
                else:
                    failures += 1
                    print(f"[{batch_start+i+1}/{len(pending)}] {blog_id} FAIL")

        save_progress(completed)

        # Progress ETA
        elapsed = time.time() - start_time
        rate = successes / elapsed if elapsed > 0 else 0
        remaining = len(pending) - successes
        eta = remaining / rate if rate > 0 else float('inf')
        print(f"  --- {successes}/{len(pending)} done, {failures} fail, "
              f"rate: {rate*60:.1f}/min, ETA: {eta/60:.0f}min ---", flush=True)

    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Done in {elapsed/60:.1f} min. Success: {successes}, Failures: {failures}")
    print(f"Rate: {successes/elapsed*60:.1f} blogs/min")
    print(f"Prompt tokens: {total_tokens['prompt']:,}")
    print(f"Completion tokens: {total_tokens['completion']:,}")
    print(f"Reasoning tokens: {total_tokens['reasoning']:,}")
    est_cost = (total_tokens['prompt'] / 1e6 * 1.0 +
                total_tokens['completion'] / 1e6 * 4.0)
    print(f"Estimated cost: ${est_cost:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(DATA_PATH) as f:
        all_blogs = json.load(f)

    if args.sample:
        blogs = balanced_sample(all_blogs, args.sample, args.seed)
    else:
        blogs = all_blogs

    asyncio.run(run_all(blogs, args.concurrency))


if __name__ == "__main__":
    main()
