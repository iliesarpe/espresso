"""Matched hard-optimum distances, marginals, projections, and sanity checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import pearsonr, spearmanr

from .espresso_reference import expected_hard_cost
from .exact_hard_stc import ExactHardResult, GraphStructure, hard_cost


def expected_hamming(p: np.ndarray, z: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    z = np.asarray(z, dtype=np.int8)
    return float(np.sum(z * (1.0 - p) + (1 - z) * p))


def expected_hamming_all(p: np.ndarray, optima: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    return np.sum(optima * (1.0 - p) + (1 - optima) * p, axis=1)


def _canonical_row_key(row: np.ndarray) -> tuple[int, ...]:
    return tuple(int(x) for x in row)


@dataclass
class NearestOptimum:
    distance: float
    normalized_distance: float
    selected: np.ndarray
    tied: np.ndarray


def nearest_optimum(p: np.ndarray, optima: np.ndarray, atol: float = 1e-10) -> NearestOptimum:
    distances = expected_hamming_all(p, optima)
    best = float(distances.min())
    tied_indices = np.flatnonzero(np.isclose(distances, best, atol=atol, rtol=0.0))
    tied = optima[tied_indices]
    selected = min(tied, key=_canonical_row_key).copy()
    return NearestOptimum(best, best / optima.shape[1], selected, tied.copy())


def threshold_label(p: np.ndarray) -> np.ndarray:
    return (np.asarray(p) > 0.5).astype(np.int8)


def hamming_to_set(z: np.ndarray, optima: np.ndarray) -> tuple[int, np.ndarray]:
    distances = np.sum(np.asarray(z, dtype=np.int8) != optima, axis=1)
    best = int(distances.min())
    tied = optima[distances == best]
    return best, min(tied, key=_canonical_row_key).copy()


def is_member(z: np.ndarray, labelings: np.ndarray) -> bool:
    return bool(np.any(np.all(labelings == np.asarray(z, dtype=np.int8), axis=1)))


@dataclass
class TopKResult:
    best_hamming: int
    exact: bool
    selected_k: int
    projection: np.ndarray
    per_k_hamming: dict[int, int]


def top_k_projection(p: np.ndarray, optima: np.ndarray) -> TopKResult:
    """Test a deterministic top-k projection for every strong count in the optimum set."""
    p = np.asarray(p, dtype=np.float64)
    counts = sorted(set(int(row.sum()) for row in optima))
    order = np.lexsort((np.arange(len(p)), -p))
    candidates: list[tuple[int, int, np.ndarray]] = []
    per_k: dict[int, int] = {}
    for k in counts:
        z = np.zeros(len(p), dtype=np.int8)
        z[order[:k]] = 1
        same_k = optima[optima.sum(axis=1) == k]
        distance, _ = hamming_to_set(z, same_k)
        per_k[k] = distance
        candidates.append((distance, k, z))
    distance, k, z = min(candidates, key=lambda item: (item[0], item[1], _canonical_row_key(item[2])))
    return TopKResult(distance, distance == 0, k, z, per_k)


def optimum_marginals(optima: np.ndarray) -> np.ndarray:
    return np.asarray(optima, dtype=np.float64).mean(axis=0)


def safe_correlations(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan, np.nan
    return float(pearsonr(x, y).statistic), float(spearmanr(x, y).statistic)


def marginal_metrics(p: np.ndarray, r: np.ndarray) -> dict[str, float]:
    pearson, spearman = safe_correlations(p, r)
    error = np.asarray(p) - np.asarray(r)
    return {
        "marginal_pearson": pearson,
        "marginal_spearman": spearman,
        "marginal_mae": float(np.mean(np.abs(error))),
        "marginal_rmse": float(np.sqrt(np.mean(error ** 2))),
    }


def solution_metrics(p: np.ndarray, exact: ExactHardResult) -> dict[str, object]:
    nearest = nearest_optimum(p, exact.optima)
    thresholded = threshold_label(p)
    threshold_hamming, _ = hamming_to_set(thresholded, exact.optima)
    topk = top_k_projection(p, exact.optima)
    r = optimum_marginals(exact.optima)
    metrics: dict[str, object] = {
        "nearest_eh": nearest.distance,
        "nearest_eh_normalized": nearest.normalized_distance,
        "closest_optimum": nearest.selected,
        "num_tied_closest_optima": len(nearest.tied),
        "threshold_hamming": threshold_hamming,
        "threshold_exact": is_member(thresholded, exact.optima),
        "threshold_label": thresholded,
        "top_k_hamming": topk.best_hamming,
        "top_k_exact": topk.exact,
        "top_k": topk.selected_k,
        "top_k_label": topk.projection,
        "hard_marginals": r,
    }
    metrics.update(marginal_metrics(p, r))
    return metrics


def structural_probability(structure: GraphStructure) -> np.ndarray:
    """Simple edge embeddedness baseline: triangle count normalized to [0,1]."""
    triangles = structure.triangle_count_per_edge.astype(float)
    if np.ptp(triangles) == 0:
        return np.full(structure.m, 0.5)
    return (triangles - triangles.min()) / np.ptp(triangles)


def enumerate_product_expectation(p: np.ndarray, structure: GraphStructure,
                                  alpha: float, lambd: float) -> float:
    """Explicitly sum q(z;p) C(z) over all 2^m states (tiny-graph check only)."""
    p = np.asarray(p, dtype=np.float64)
    total = 0.0
    for state in range(1 << structure.m):
        z = ((state >> np.arange(structure.m)) & 1).astype(np.int8)
        probability = float(np.prod(np.where(z == 1, p, 1.0 - p)))
        total += probability * hard_cost(z, structure.wedges, alpha, lambd)
    return total


def assert_objective_identity(p: np.ndarray, structure: GraphStructure,
                              alpha: float, lambd: float,
                              atol: float = 2e-12) -> tuple[float, float]:
    formula = expected_hard_cost(p, structure, alpha, lambd)
    enumerated = enumerate_product_expectation(p, structure, alpha, lambd)
    if not np.isclose(formula, enumerated, atol=atol, rtol=2e-12):
        raise AssertionError(f"objective identity failed: formula={formula}, sum={enumerated}")
    return formula, enumerated


def assert_nearest_order_invariant(p: np.ndarray, optima: np.ndarray,
                                   rng: np.random.Generator) -> None:
    original = nearest_optimum(p, optima)
    shuffled = nearest_optimum(p, optima[rng.permutation(len(optima))])
    original_set = {_canonical_row_key(row) for row in original.tied}
    shuffled_set = {_canonical_row_key(row) for row in shuffled.tied}
    if (not np.isclose(original.distance, shuffled.distance, atol=1e-12)
            or original_set != shuffled_set
            or _canonical_row_key(original.selected) != _canonical_row_key(shuffled.selected)):
        raise AssertionError("closest optimum depends on exact-enumeration order")
