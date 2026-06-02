"""Shared sampling utilities for experiments."""

import random


def balanced_sample(blogs: list[dict], total: int, seed: int = 42) -> list[dict]:
    """Create a gender-balanced sample from a list of blog dicts."""
    male = [b for b in blogs if b["gender"] == "male"]
    female = [b for b in blogs if b["gender"] == "female"]
    rng = random.Random(seed)
    n_each = min(len(male), len(female), total // 2)
    sampled = rng.sample(male, n_each) + rng.sample(female, n_each)
    rng.shuffle(sampled)
    print(f"Balanced sample: {n_each} male + {n_each} female = {len(sampled)}")
    return sampled
