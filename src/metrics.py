"""Evaluation metrics for value measurement: construct validity, predictive validity, etc."""

import numpy as np
from scipy.spatial.distance import squareform
from scipy.stats import pearsonr
from sklearn.manifold import MDS

from .prompt import VALUE_KEYS

# Theoretical ordering of Schwartz values (circumplex)
SCHWARTZ_ORDER = [
    "Self-Direction", "Stimulation", "Hedonism", "Achievement",
    "Power", "Security", "Conformity", "Tradition",
    "Benevolence", "Universalism"
]

# Higher-order groupings
HIGHER_ORDER = {
    "Openness to Change":  ["Self-Direction", "Stimulation", "Hedonism"],
    "Self-Enhancement":    ["Achievement", "Power"],
    "Conservation":        ["Security", "Conformity", "Tradition"],
    "Self-Transcendence":  ["Benevolence", "Universalism"],
}

# Compatible adjacent pairs in the circumplex (should be positively correlated)
ADJACENT_PAIRS = [
    ("Self-Direction", "Stimulation"),
    ("Stimulation", "Hedonism"),
    ("Hedonism", "Achievement"),
    ("Achievement", "Power"),
    ("Power", "Security"),
    ("Security", "Conformity"),
    ("Conformity", "Tradition"),
    ("Tradition", "Benevolence"),
    ("Benevolence", "Universalism"),
    ("Universalism", "Self-Direction"),
]

# Opposing pairs (opposite in circumplex, should be negatively correlated)
OPPOSING_PAIRS = [
    ("Self-Direction", "Conformity"),
    ("Self-Direction", "Tradition"),
    ("Stimulation", "Conformity"),
    ("Stimulation", "Tradition"),
    ("Hedonism", "Tradition"),
    ("Hedonism", "Benevolence"),
    ("Achievement", "Benevolence"),
    ("Achievement", "Universalism"),
    ("Power", "Universalism"),
    ("Power", "Benevolence"),
]


def extract_value_matrix(results: list[dict]) -> np.ndarray:
    """Extract N x 10 value matrix from measurement results."""
    matrix = np.zeros((len(results), len(VALUE_KEYS)))
    for i, r in enumerate(results):
        values = r["values"]
        for j, key in enumerate(VALUE_KEYS):
            matrix[i, j] = values.get(key, np.nan)
    # Drop rows with all NaN
    valid = ~np.all(np.isnan(matrix), axis=1)
    return matrix[valid]


def compute_value_correlations(matrix: np.ndarray) -> np.ndarray:
    """Compute pairwise Pearson correlations between values across individuals."""
    n = matrix.shape[1]
    corr = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            mask = ~(np.isnan(matrix[:, i]) | np.isnan(matrix[:, j]))
            if mask.sum() < 3:
                corr[i, j] = 0.0
            else:
                r, _ = pearsonr(matrix[mask, i], matrix[mask, j])
                corr[i, j] = r
    return corr


def run_mds(corr_matrix: np.ndarray, random_state: int = 42) -> np.ndarray:
    """Run 2D MDS on correlation matrix. Returns (n_values, 2) coordinates."""
    # Convert correlation to distance: 1 - r
    dist = 1.0 - corr_matrix
    np.fill_diagonal(dist, 0.0)
    mds = MDS(n_components=2, dissimilarity="precomputed",
              random_state=random_state, normalized_stress="auto")
    return mds.fit_transform(dist)


def assess_circumplex_order(coords: np.ndarray) -> float:
    """Assess how well the MDS coordinates follow the theoretical circumplex order.

    Computes angular positions and checks if they follow the expected ordering.
    Returns a score between 0 and 1 (higher = better alignment with theory).
    """
    # Center coordinates
    coords = coords - coords.mean(axis=0)
    # Compute angles
    angles = np.arctan2(coords[:, 1], coords[:, 0])
    # Sort values by angle
    sorted_indices = np.argsort(angles)
    sorted_values = [VALUE_KEYS[i] for i in sorted_indices]

    # Check how many adjacent pairs in the circumplex are adjacent in the MDS
    n_values = len(VALUE_KEYS)
    correct = 0
    total = len(ADJACENT_PAIRS)

    for v1, v2 in ADJACENT_PAIRS:
        idx1 = sorted_values.index(v1)
        idx2 = sorted_values.index(v2)
        # Adjacent in MDS if distance in circular order is 1
        circ_dist = min(abs(idx1 - idx2), n_values - abs(idx1 - idx2))
        if circ_dist <= 2:  # Allow 2-step tolerance
            correct += 1

    return correct / total


def analyze_gender_differences(results: list[dict]) -> dict:
    """Compare male vs female value profiles."""
    male_scores = {k: [] for k in VALUE_KEYS}
    female_scores = {k: [] for k in VALUE_KEYS}

    for r in results:
        gender = r.get("gender", "").lower()
        target = male_scores if gender == "male" else female_scores
        for k, v in r["values"].items():
            target[k].append(v)

    diffs = {}
    for k in VALUE_KEYS:
        m = np.mean(male_scores[k]) if male_scores[k] else np.nan
        f = np.mean(female_scores[k]) if female_scores[k] else np.nan
        diffs[k] = {"male_mean": m, "female_mean": f, "diff": m - f}

    return diffs


# Expected gender differences from psychology literature:
# Men > Women: Power, Stimulation, Hedonism, Achievement, Self-Direction
# Women > Men: Benevolence, Universalism
EXPECTED_MALE_HIGHER = {"Power", "Stimulation", "Hedonism", "Achievement", "Self-Direction"}
EXPECTED_FEMALE_HIGHER = {"Benevolence", "Universalism"}


def assess_predictive_validity(gender_diffs: dict) -> dict:
    """Check how many gender differences match expected patterns."""
    correct = 0
    total = len(EXPECTED_MALE_HIGHER) + len(EXPECTED_FEMALE_HIGHER)
    details = {}

    for k in EXPECTED_MALE_HIGHER:
        if k in gender_diffs:
            matches = gender_diffs[k]["diff"] > 0
            if matches:
                correct += 1
            details[k] = matches

    for k in EXPECTED_FEMALE_HIGHER:
        if k in gender_diffs:
            matches = gender_diffs[k]["diff"] < 0
            if matches:
                correct += 1
            details[k] = matches

    return {"accuracy": correct / total if total > 0 else 0, "details": details}
