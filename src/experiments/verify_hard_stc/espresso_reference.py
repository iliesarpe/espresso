"""Independent entropy-ESPRESSO objective and multi-start SciPy optimizer."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
from typing import Iterable

import networkx as nx
import numpy as np
from scipy.optimize import minimize, root
from scipy.special import expit, xlogy

from .exact_hard_stc import GraphStructure


# expit(>~37) rounds to exactly one in float64, which would destroy the logit
# gradient.  ±35 still represents probabilities within 7e-16 of the boundary.
LOGIT_LIMIT = 35.0


def entropy(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    return float(-np.sum(xlogy(p, p) + xlogy(1.0 - p, 1.0 - p)))


def expected_hard_cost(p: np.ndarray, structure: GraphStructure,
                       alpha: float, lambd: float) -> float:
    p = np.asarray(p, dtype=np.float64)
    wedge_term = (float(np.sum(p[structure.wedges[:, 0]] * p[structure.wedges[:, 1]]))
                  if len(structure.wedges) else 0.0)
    return float(alpha * np.sum(1.0 - p) + lambd * wedge_term)


def objective(p: np.ndarray, structure: GraphStructure,
              alpha: float, lambd: float, gamma: float) -> float:
    return expected_hard_cost(p, structure, alpha, lambd) - gamma * entropy(p)


def wedge_pressure(p: np.ndarray, structure: GraphStructure) -> np.ndarray:
    return structure.matrix @ np.asarray(p, dtype=np.float64)


def fixed_point(p: np.ndarray, structure: GraphStructure,
                alpha: float, lambd: float, gamma: float) -> np.ndarray:
    if gamma <= 0:
        raise ValueError("the entropy temperature gamma must be positive")
    return expit((alpha - lambd * wedge_pressure(p, structure)) / gamma)


def stationarity_residual(p: np.ndarray, structure: GraphStructure,
                          alpha: float, lambd: float, gamma: float) -> float:
    return float(np.max(np.abs(np.asarray(p) - fixed_point(p, structure, alpha, lambd, gamma))))


def binarization(p: np.ndarray) -> float:
    return float(np.mean((2.0 * np.asarray(p) - 1.0) ** 2))


def _logit(p: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(p, dtype=np.float64), expit(-LOGIT_LIMIT),
                      np.nextafter(1.0, 0.0))
    return np.clip(np.log(clipped) - np.log1p(-clipped), -LOGIT_LIMIT, LOGIT_LIMIT)


def _objective_and_gradient_y(y: np.ndarray, structure: GraphStructure,
                              alpha: float, lambd: float,
                              gamma: float) -> tuple[float, np.ndarray]:
    p = expit(y)
    value = objective(p, structure, alpha, lambd, gamma)
    # d[-gamma H]/dp = gamma log(p/(1-p)) = gamma*y.
    grad_p = -alpha + lambd * wedge_pressure(p, structure) + gamma * y
    return value, grad_p * p * (1.0 - p)


def _stationary_equation_y(y: np.ndarray, structure: GraphStructure,
                           alpha: float, lambd: float,
                           gamma: float) -> tuple[np.ndarray, np.ndarray]:
    """Stationarity as y=(alpha-lambda M sigma(y))/gamma, with exact Jacobian."""
    p = expit(y)
    residual = y - (alpha - lambd * wedge_pressure(p, structure)) / gamma
    jacobian = (np.eye(structure.m)
                + (lambd / gamma) * structure.matrix * (p * (1.0 - p))[None, :])
    return residual, jacobian


@dataclass
class EspressoSolution:
    p: np.ndarray
    objective: float
    expected_hard_cost: float
    entropy: float
    stationarity_residual: float
    p_min: float
    p_max: float
    p_sum: float
    binarization: float
    start_id: int
    success: bool
    message: str
    iterations: int
    hessian_min_eigenvalue: float
    is_stationary_local_minimum: bool


@dataclass
class MultiStartResult:
    best: EspressoSolution
    distinct_solutions: list[EspressoSolution]
    all_solutions: list[EspressoSolution]
    objective_best: float
    objective_worst: float
    n_restarts: int


def _as_solution(result, start_id: int, structure: GraphStructure,
                 alpha: float, lambd: float, gamma: float) -> EspressoSolution:
    p = expit(np.asarray(result.x, dtype=np.float64))
    diagonal = gamma / np.clip(p * (1.0 - p), 1e-300, None)
    hessian = lambd * structure.matrix + np.diag(diagonal)
    hessian_min = float(np.linalg.eigvalsh(hessian)[0]) if len(p) else np.nan
    residual = stationarity_residual(p, structure, alpha, lambd, gamma)
    return EspressoSolution(
        p=p, objective=objective(p, structure, alpha, lambd, gamma),
        expected_hard_cost=expected_hard_cost(p, structure, alpha, lambd),
        entropy=entropy(p),
        stationarity_residual=residual,
        p_min=float(p.min()), p_max=float(p.max()), p_sum=float(p.sum()),
        binarization=binarization(p), start_id=start_id, success=bool(result.success),
        message=str(result.message), iterations=int(getattr(result, "nit", -1)),
        hessian_min_eigenvalue=hessian_min,
        is_stationary_local_minimum=bool(residual <= 2e-6 and hessian_min >= -1e-7),
    )


def _default_starts(m: int, n_restarts: int, rng: np.random.Generator) -> list[np.ndarray]:
    starts = [np.full(m, 0.5), np.full(m, 0.1), np.full(m, 0.9)]
    while len(starts) < n_restarts:
        # A wide logit distribution finds asymmetric and nearly binary basins.
        starts.append(expit(rng.normal(0.0, 2.5, size=m)))
    return starts[:n_restarts]


def solve_multistart(
    structure: GraphStructure,
    alpha: float,
    lambd: float,
    gamma: float,
    *,
    n_restarts: int = 16,
    seed: int = 130,
    initial_probabilities: Iterable[np.ndarray] | None = None,
    maxiter: int = 3000,
) -> MultiStartResult:
    """Optimize F in logits from multiple deterministic/random initializations.

    The returned object deliberately retains every converged candidate and every
    distinct local solution.  "best" means best objective observed, not a claim
    of certified global optimality in the nonconvex regime.
    """
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    rng = np.random.default_rng(seed)
    starts = list(initial_probabilities or [])
    starts.extend(_default_starts(structure.m, max(0, n_restarts - len(starts)), rng))
    starts = starts[:n_restarts]
    solutions: list[EspressoSolution] = []
    bounds = [(-LOGIT_LIMIT, LOGIT_LIMIT)] * structure.m
    for start_id, p0 in enumerate(starts):
        y0 = _logit(np.asarray(p0, dtype=np.float64))
        solved = minimize(
            _objective_and_gradient_y, y0,
            args=(structure, alpha, lambd, gamma), method="L-BFGS-B", jac=True,
            bounds=bounds,
            options={"maxiter": maxiter, "ftol": 1e-15, "gtol": 1e-11,
                     "maxls": 80, "maxcor": 30},
        )
        candidate = _as_solution(solved, start_id, structure, alpha, lambd, gamma)
        # Logit gradients can look small after sigmoid saturation.  Solve the
        # unscaled stationarity equation and accept the polished point only when
        # it is a Hessian-stable stationary point no worse than the raw candidate.
        polished_raw = root(
            lambda y: _stationary_equation_y(y, structure, alpha, lambd, gamma)[0],
            np.asarray(solved.x, dtype=float),
            jac=lambda y: _stationary_equation_y(y, structure, alpha, lambd, gamma)[1],
            method="hybr", options={"xtol": 1e-10, "maxfev": max(2000, 100 * structure.m)},
        )
        polished = _as_solution(polished_raw, start_id, structure, alpha, lambd, gamma)
        if (polished.is_stationary_local_minimum
                and polished.objective <= candidate.objective + 2e-7):
            candidate = polished
        solutions.append(candidate)
    valid = [s for s in solutions if s.is_stationary_local_minimum]
    ranking_pool = valid if valid else solutions
    ranking_pool.sort(key=lambda s: (s.objective, s.stationarity_residual, s.start_id))
    solutions.sort(key=lambda s: (not s.is_stationary_local_minimum, s.objective,
                                  s.stationarity_residual, s.start_id))
    distinct: list[EspressoSolution] = []
    for candidate in valid:
        if not any(np.max(np.abs(candidate.p - other.p)) <= 2e-5 for other in distinct):
            distinct.append(candidate)
    distinct.sort(key=lambda s: (s.objective, s.stationarity_residual, s.start_id))
    return MultiStartResult(
        best=ranking_pool[0], distinct_solutions=distinct, all_solutions=solutions,
        objective_best=float(ranking_pool[0].objective),
        objective_worst=float(solutions[-1].objective), n_restarts=len(solutions),
    )


def solve_repository_adam(
    graph: nx.Graph,
    structure: GraphStructure,
    alpha: float,
    lambd: float,
    gamma: float,
    *,
    initial_p: float = 0.5,
    iterations: int = 20000,
    learning_rate: float = 0.003,
) -> EspressoSolution:
    """Run the repository's entropy-Adam ESPRESSO as an implementation cross-check."""
    repo_root = Path(__file__).resolve().parents[2]
    module_dir = repo_root
    if str(module_dir) not in sys.path:
        sys.path.insert(0, str(module_dir))
    spec = importlib.util.spec_from_file_location("repository_espresso", module_dir / "espresso.py")
    if spec is None or spec.loader is None:
        raise ImportError("could not load espresso.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    optimizer = module.StochasticWeakEdgeOptimizer(
        graph=graph, lambd=lambd, gamma=gamma, initp=initial_p,
        alpha_wk=alpha, k_power=1.0, reg_type="entropy",
    )
    _, p, history = optimizer.optimize(
        learning_rate=learning_rate, iterations=iterations, tol=1e-12,
        verbose=False, force_iters=False,
    )
    if tuple(optimizer.edges) != structure.edges:
        raise AssertionError("repository and reference edge orderings disagree")
    class Result:
        x = _logit(p)
        success = bool(history)
        message = "repository Adam"
        nit = len(history)
    return _as_solution(Result, -1, structure, alpha, lambd, gamma)


def solve_repository_nespresso(
    graph: nx.Graph,
    structure: GraphStructure,
    alpha: float,
    lambd: float,
    gamma: float,
    *,
    initial_p: np.ndarray | float = 0.5,
    iterations: int = 20000,
) -> EspressoSolution:
    """Run the repository's mirror-descent n-ESPRESSO implementation."""
    repo_root = Path(__file__).resolve().parents[2]
    module_dir = repo_root
    if str(module_dir) not in sys.path:
        sys.path.insert(0, str(module_dir))
    spec = importlib.util.spec_from_file_location("repository_nespresso",
                                                  module_dir / "n-espresso.py")
    if spec is None or spec.loader is None:
        raise ImportError("could not load n-espresso.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    optimizer = module.NESpressoNL(
        graph=graph, alpha=alpha, lambd=lambd, gamma_override=gamma,
        p0val=0.5, err_acc=1e-11, max_iter=iterations, min_iter=20,
    )
    _, p, history = optimizer.optimize(verbose=False, initial_p=initial_p)
    if tuple(optimizer.edges) != structure.edges:
        raise AssertionError("repository and reference edge orderings disagree")
    class Result:
        x = _logit(p)
        success = bool(history)
        message = "repository n-ESPRESSO"
        nit = len(history)
    return _as_solution(Result, -1, structure, alpha, lambd, gamma)
