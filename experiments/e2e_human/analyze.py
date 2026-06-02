"""Analyze end-to-end measurement results.

Usage:
    python experiments/e2e_human/analyze.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.metrics import (
    extract_value_matrix, compute_value_correlations, run_mds,
    assess_circumplex_order, analyze_gender_differences, assess_predictive_validity,
    VALUE_KEYS, SCHWARTZ_ORDER, HIGHER_ORDER, ADJACENT_PAIRS
)

PROJECT_ROOT = Path(__file__).parent.parent.parent
INPUT_PATH = PROJECT_ROOT / "results" / "e2e_human" / "raw" / "measurements.jsonl"
FIG_DIR = PROJECT_ROOT / "results" / "e2e_human" / "figures"


def load_results() -> list[dict]:
    results = []
    with open(INPUT_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                results.append(json.loads(line))
    print(f"Loaded {len(results)} measurement results")
    return results


def plot_correlation_heatmap(corr: np.ndarray, title: str, path: Path):
    """Plot value correlation heatmap."""
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)

    order_idx = [VALUE_KEYS.index(v) for v in SCHWARTZ_ORDER]
    corr_ordered = corr[np.ix_(order_idx, order_idx)]

    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(SCHWARTZ_ORDER, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(SCHWARTZ_ORDER, fontsize=9)

    for i in range(10):
        for j in range(10):
            ax.text(j, i, f"{corr_ordered[i, j]:.2f}", ha="center", va="center",
                    fontsize=7, color="white" if abs(corr_ordered[i, j]) > 0.5 else "black")

    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title, fontsize=13)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved heatmap to {path}")


def plot_mds(coords: np.ndarray, title: str, path: Path):
    """Plot MDS projection with higher-order value coloring."""
    fig, ax = plt.subplots(figsize=(8, 7))

    colors = {
        "Openness to Change": "#2196F3",
        "Self-Enhancement": "#F44336",
        "Conservation": "#4CAF50",
        "Self-Transcendence": "#FF9800",
    }

    for group, vals in HIGHER_ORDER.items():
        indices = [VALUE_KEYS.index(v) for v in vals]
        ax.scatter(coords[indices, 0], coords[indices, 1],
                   c=colors[group], label=group, s=100, edgecolors="black", linewidth=0.5)

    for i, name in enumerate(VALUE_KEYS):
        ax.annotate(name, (coords[i, 0], coords[i, 1]),
                    textcoords="offset points", xytext=(5, 5), fontsize=8)

    # Draw unit circle reference
    circle = plt.Circle((0, 0), max(abs(coords).max() * 1.1, 1), fill=False,
                         linestyle="--", color="gray", alpha=0.3)
    ax.add_patch(circle)

    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_xlabel("Dimension 1")
    ax.set_ylabel("Dimension 2")
    ax.axhline(y=0, color="gray", alpha=0.2)
    ax.axvline(x=0, color="gray", alpha=0.2)
    ax.set_aspect("equal")
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved MDS plot to {path}")


def main():
    results = load_results()
    if len(results) < 30:
        print(f"ERROR: Need at least 30 results for analysis (got {len(results)})")
        sys.exit(1)

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Construct validity: MDS
    matrix = extract_value_matrix(results)
    print(f"Value matrix shape: {matrix.shape}")

    corr = compute_value_correlations(matrix)
    print("Value correlations:")
    for i, v in enumerate(VALUE_KEYS):
        print(f"  {v}: {[f'{corr[i,j]:.2f}' for j in range(10)]}")

    # Check adjacent vs opposing pair correlations
    adj_corrs = []
    opp_corrs = []
    for v1, v2 in ADJACENT_PAIRS:
        i, j = VALUE_KEYS.index(v1), VALUE_KEYS.index(v2)
        adj_corrs.append(corr[i, j])
    for v1, v2 in [("Self-Direction", "Conformity"), ("Power", "Benevolence"),
                    ("Stimulation", "Tradition"), ("Achievement", "Universalism")]:
        i, j = VALUE_KEYS.index(v1), VALUE_KEYS.index(v2)
        opp_corrs.append(corr[i, j])

    print(f"\nAdjacent pairs mean corr: {np.mean(adj_corrs):.3f}")
    print(f"Opposing pairs mean corr: {np.mean(opp_corrs):.3f}")

    plot_correlation_heatmap(corr, "End-to-End Value Measurement\nSchwartz Value Correlations",
                             FIG_DIR / "correlation_heatmap.png")

    coords = run_mds(corr)
    circumplex_score = assess_circumplex_order(coords)
    print(f"Circumplex alignment score: {circumplex_score:.2f}")

    plot_mds(coords, f"2D MDS of Schwartz Values (End-to-End)\nCircumplex score: {circumplex_score:.2f}",
             FIG_DIR / "mds_plot.png")

    # 2. Predictive validity: gender differences
    gender_results = [r for r in results if r.get("gender", "").lower() in ("male", "female")]
    print(f"\nGender analysis: {len(gender_results)} results with gender")

    gender_diffs = analyze_gender_differences(gender_results)
    validity = assess_predictive_validity(gender_diffs)

    print("\nGender differences (male - female):")
    for k in VALUE_KEYS:
        d = gender_diffs[k]
        print(f"  {k:20s}: M={d['male_mean']:.3f}, F={d['female_mean']:.3f}, diff={d['diff']:+.3f}")
    print(f"\nPredictive validity (gender): {validity['accuracy']:.2f}")
    for k, matches in validity['details'].items():
        print(f"  {k}: {'CORRECT' if matches else 'WRONG'}")

    # Save summary
    summary = {
        "n_results": len(results),
        "circumplex_score": circumplex_score,
        "adjacent_mean_corr": float(np.mean(adj_corrs)),
        "opposing_mean_corr": float(np.mean(opp_corrs)),
        "predictive_validity": validity["accuracy"],
        "gender_diffs": {k: {"diff": float(v["diff"])} for k, v in gender_diffs.items()},
    }
    with open(PROJECT_ROOT / "results" / "e2e_human" / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary to results/e2e_human/summary.json")


if __name__ == "__main__":
    main()
