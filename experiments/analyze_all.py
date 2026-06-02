"""Combined analysis: E2E vs PVD vs GPV (paper) comparison.

Usage:
    python experiments/analyze_all.py [--e2e PATH] [--pvd PATH]
"""

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.metrics import (
    extract_value_matrix, compute_value_correlations, run_mds,
    assess_circumplex_order, analyze_gender_differences, assess_predictive_validity,
    VALUE_KEYS, SCHWARTZ_ORDER, HIGHER_ORDER, ADJACENT_PAIRS, OPPOSING_PAIRS,
)

PROJECT_ROOT = Path(__file__).parent.parent
FIG_DIR = PROJECT_ROOT / "results" / "figures"


def load_jsonl(path: str) -> list[dict]:
    results = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                results.append(json.loads(line))
    print(f"Loaded {len(results)} from {path}")
    return results


def plot_correlation_heatmap(corr: np.ndarray, title: str, path: Path, value_order: list[str] = None):
    fig, ax = plt.subplots(figsize=(9, 8))

    if value_order is None:
        value_order = VALUE_KEYS

    order_idx = [VALUE_KEYS.index(v) for v in value_order]
    corr_ordered = corr[np.ix_(order_idx, order_idx)]

    im = ax.imshow(corr_ordered, cmap="RdBu_r", vmin=-1, vmax=1)

    ax.set_xticks(range(len(value_order)))
    ax.set_yticks(range(len(value_order)))
    ax.set_xticklabels(value_order, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(value_order, fontsize=9)

    for i in range(len(value_order)):
        for j in range(len(value_order)):
            v = corr_ordered[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=7, color="white" if abs(v) > 0.5 else "black")

    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved heatmap: {path}")


def plot_mds(coords: np.ndarray, title: str, path: Path):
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
                   c=colors[group], label=group, s=120, edgecolors="black", linewidth=0.5)

    for i, name in enumerate(VALUE_KEYS):
        ax.annotate(name, (coords[i, 0], coords[i, 1]),
                    textcoords="offset points", xytext=(5, 5), fontsize=8)

    rmax = max(abs(coords).max() * 1.15, 0.3)
    circle = plt.Circle((0, 0), rmax * 0.9, fill=False,
                         linestyle="--", color="gray", alpha=0.3)
    ax.add_patch(circle)

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_xlabel("Dimension 1")
    ax.set_ylabel("Dimension 2")
    ax.axhline(y=0, color="gray", alpha=0.2)
    ax.axvline(x=0, color="gray", alpha=0.2)
    ax.set_aspect("equal")
    ax.set_xlim(-rmax, rmax)
    ax.set_ylim(-rmax, rmax)
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved MDS: {path}")


def plot_gender_comparison(gender_diffs: dict[str, dict], title: str, path: Path):
    fig, ax = plt.subplots(figsize=(10, 5))

    x = np.arange(len(VALUE_KEYS))
    diffs = [gender_diffs[k]["diff"] for k in VALUE_KEYS]

    colors = []
    for k in VALUE_KEYS:
        if k in {"Power", "Stimulation", "Hedonism", "Achievement", "Self-Direction"}:
            colors.append("#2196F3")  # Expected male > female
        elif k in {"Benevolence", "Universalism"}:
            colors.append("#E91E63")  # Expected female > male
        else:
            colors.append("#9E9E9E")  # No strong expectation

    bars = ax.bar(x, diffs, color=colors, edgecolor="black", linewidth=0.5)

    # Add expected direction markers
    for i, k in enumerate(VALUE_KEYS):
        if k in {"Power", "Stimulation", "Hedonism", "Achievement", "Self-Direction"}:
            ax.annotate("M↑", (i, max(diffs) - 0.05), ha="center", fontsize=7, color="#1565C0")
        elif k in {"Benevolence", "Universalism"}:
            ax.annotate("F↑", (i, min(diffs) - 0.05), ha="center", fontsize=7, color="#C62828")

    ax.set_xticks(x)
    ax.set_xticklabels(VALUE_KEYS, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Male - Female Score Difference", fontsize=10)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.axhline(y=0, color="black", linewidth=0.8)
    ax.legend([bars[0], bars[-1], bars[3]],
              ["Expected M > F", "Expected F > M", "No expectation"],
              fontsize=8, loc="upper right")

    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved gender plot: {path}")


def summarize(method_name: str, results: list[dict]) -> dict:
    print(f"\n{'='*60}")
    print(f"  {method_name}")
    print(f"{'='*60}")

    matrix = extract_value_matrix(results)
    print(f"N = {matrix.shape[0]}")

    # Construct validity
    corr = compute_value_correlations(matrix)
    coords = run_mds(corr)
    circumplex = assess_circumplex_order(coords)

    adj_corrs = []
    for v1, v2 in ADJACENT_PAIRS:
        i, j = VALUE_KEYS.index(v1), VALUE_KEYS.index(v2)
        adj_corrs.append(corr[i, j])

    opp_corrs = []
    for v1, v2 in OPPOSING_PAIRS:
        i, j = VALUE_KEYS.index(v1), VALUE_KEYS.index(v2)
        opp_corrs.append(corr[i, j])

    print(f"Adjacent pairs mean corr: {np.mean(adj_corrs):.3f}")
    print(f"Opposing pairs mean corr:  {np.mean(opp_corrs):.3f}")
    print(f"Circumplex score: {circumplex:.2f}")

    # Predictive validity
    gender_results = [r for r in results if r.get("gender", "").lower() in ("male", "female")]
    gender_diffs = analyze_gender_differences(gender_results)
    validity = assess_predictive_validity(gender_diffs)
    print(f"Predictive validity (gender): {validity['accuracy']:.2f}")
    for k, matches in validity["details"].items():
        print(f"  {k:20s}: {'OK' if matches else 'WRONG'}")

    # Reports
    print("\nGender diffs (Male - Female):")
    for k in VALUE_KEYS:
        d = gender_diffs[k]
        print(f"  {k:20s}: M={d['male_mean']:.3f}, F={d['female_mean']:.3f}, diff={d['diff']:+.3f}")

    return {
        "n": int(matrix.shape[0]),
        "construct_validity": {
            "circumplex_score": circumplex,
            "adjacent_mean_corr": float(np.mean(adj_corrs)),
            "opposing_mean_corr": float(np.mean(opp_corrs)),
        },
        "predictive_validity": {
            "accuracy": validity["accuracy"],
            "details": validity["details"],
        },
        "gender_diffs": {k: {"diff": float(v["diff"])} for k, v in gender_diffs.items()},
        "corr_matrix": corr.tolist(),
        "mds_coords": coords.tolist(),
    }


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    all_summaries = {}

    # --- PVD ---
    pvd_path = PROJECT_ROOT / "results" / "pvd_human" / "measurements.jsonl"
    if pvd_path.exists():
        pvd_results = load_jsonl(str(pvd_path))
        pvd_summary = summarize("PVD (Dictionary-Based)", pvd_results)

        mat = np.array(pvd_summary["corr_matrix"])
        plot_correlation_heatmap(mat, "PVD: Schwartz Value Correlations",
                                 FIG_DIR / "pvd_corr_heatmap.png", SCHWARTZ_ORDER)

        coords = np.array(pvd_summary["mds_coords"])
        plot_mds(coords, f"PVD — 2D MDS of Schwartz Values\nCircumplex score: {pvd_summary['construct_validity']['circumplex_score']:.2f}",
                 FIG_DIR / "pvd_mds.png")

        diffs = {k: {"diff": v["diff"]} for k, v in pvd_summary["gender_diffs"].items()}
        plot_gender_comparison(diffs,
                               f"PVD — Gender Differences\nPredictive validity: {pvd_summary['predictive_validity']['accuracy']:.2f}",
                               FIG_DIR / "pvd_gender.png")

        all_summaries["PVD"] = {k: v for k, v in pvd_summary.items()
                                if k != "corr_matrix" and k != "mds_coords"}

    # --- E2E ---
    e2e_path = PROJECT_ROOT / "results" / "e2e_human" / "raw" / "measurements.jsonl"
    if e2e_path.exists():
        e2e_results = load_jsonl(str(e2e_path))
        if len(e2e_results) >= 30:
            e2e_summary = summarize("End-to-End (DeepSeek-v4-pro)", e2e_results)

            mat = np.array(e2e_summary["corr_matrix"])
            plot_correlation_heatmap(mat, "End-to-End: Schwartz Value Correlations",
                                     FIG_DIR / "e2e_corr_heatmap.png", SCHWARTZ_ORDER)

            coords = np.array(e2e_summary["mds_coords"])
            plot_mds(coords, f"End-to-End — 2D MDS of Schwartz Values\nCircumplex score: {e2e_summary['construct_validity']['circumplex_score']:.2f}",
                     FIG_DIR / "e2e_mds.png")

            diffs = {k: {"diff": v["diff"]} for k, v in e2e_summary["gender_diffs"].items()}
            plot_gender_comparison(diffs,
                                   f"End-to-End — Gender Differences\nPredictive validity: {e2e_summary['predictive_validity']['accuracy']:.2f}",
                                   FIG_DIR / "e2e_gender.png")

            all_summaries["End-to-End"] = {k: v for k, v in e2e_summary.items()
                                           if k != "corr_matrix" and k != "mds_coords"}
        else:
            print(f"\nE2E results: only {len(e2e_results)} samples, need >= 30 for analysis")

    # --- Paper's GPV numbers (from Table 2, 3, Fig 2) ---
    print(f"\n{'='*60}")
    print(f"  GPV (Paper — reported results)")
    print(f"{'='*60}")
    print("  Construct validity: MDS approximates theoretical circumplex (Fig 2)")
    print("  Adjacent pairs: mostly positive correlations")
    print("  Opposing pairs: mostly negative correlations")
    print("  Predictive validity (gender): consistent with psychology (Table 3)")
    all_summaries["GPV (Paper)"] = {
        "source": "paper_fig2_table2_table3",
        "notes": "MDS approximately matches circumplex; gender differences match expectations"
    }

    # Convert bool values to strings for JSON
    def make_serializable(obj):
        if isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [make_serializable(v) for v in obj]
        elif isinstance(obj, (bool, np.bool_)):
            return str(obj)
        return obj

    all_summaries = make_serializable(all_summaries)

    # --- Save summary ---
    summary_path = PROJECT_ROOT / "results" / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(all_summaries, f, indent=2)
    print(f"\nSaved summary to {summary_path}")


if __name__ == "__main__":
    main()
