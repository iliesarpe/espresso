"""Sparse open-wedge interaction graph utilities for ESPRESSO.

The vertices of the interaction graph are the original graph's edges.  Two
interaction vertices are adjacent exactly when their original edges form an
open (induced) wedge.  Edge ids always follow ``g["u"]``/``g["v"]`` from
``common.load_graph_csr``.

This module deliberately never constructs a dense m-by-m matrix.  Dense
conversions belong only in tiny-graph tests.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh


@dataclass
class WedgeInteraction:
    """Cached structural data aligned to the original graph's edge ids."""

    matrix: sp.csr_matrix
    triangle_e1: np.ndarray
    triangle_e2: np.ndarray
    triangle_e3: np.ndarray
    wmax: int
    num_wedges: int
    graph_hash: str


@dataclass
class WedgeSpectrum:
    """Algebraic spectral extremes of the wedge interaction matrix."""

    lambda_min: float
    lambda_max: float
    v_min: np.ndarray

    def scales(self, lambd: float) -> dict[str, float]:
        return {
            "gamma_c_minus": max(0.0, -lambd * self.lambda_min / 4.0),
            "gamma_c_plus": max(0.0, lambd * self.lambda_max / 4.0),
        }


def graph_fingerprint(g: dict) -> str:
    """Stable topology fingerprint for a graph in canonical CSR edge order."""
    digest = hashlib.sha256()
    digest.update(np.asarray([g["n"], g["m"]], dtype=np.int64).tobytes())
    digest.update(np.ascontiguousarray(g["u"], dtype=np.int32).tobytes())
    digest.update(np.ascontiguousarray(g["v"], dtype=np.int32).tobytes())
    return digest.hexdigest()[:20]


def build_wedge_matrix(g: dict, e1: np.ndarray, e2: np.ndarray,
                       e3: np.ndarray) -> sp.csr_matrix:
    """Build the symmetric 0/1 open-wedge adjacency in sparse CSR form."""
    m = int(g["m"])
    if m == 0:
        return sp.csr_matrix((0, 0), dtype=np.float64)

    # Every ordered pair of distinct edges incident to a node is a wedge
    # candidate.  In a simple graph a candidate pair shares only one endpoint.
    row_parts, col_parts = [], []
    for edge_id in range(m):
        for node in (int(g["u"][edge_id]), int(g["v"][edge_id])):
            incident = np.asarray(
                g["nbr_eid"][g["nbr_ptr"][node]:g["nbr_ptr"][node + 1]],
                dtype=np.int64,
            )
            row_parts.append(np.full(incident.size, edge_id, dtype=np.int64))
            col_parts.append(incident)
    rows = np.concatenate(row_parts)
    cols = np.concatenate(col_parts)
    off_diagonal = rows != cols
    rows, cols = rows[off_diagonal], cols[off_diagonal]
    candidates = sp.coo_matrix(
        (np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(m, m)
    ).tocsr()
    candidates.data[:] = 1

    # Each triangle contributes all six orientations of its three edge pairs;
    # remove those candidates so only induced/open wedges remain.
    if e1.size:
        tri_rows = np.concatenate([e1, e2, e1, e3, e2, e3]).astype(np.int64)
        tri_cols = np.concatenate([e2, e1, e3, e1, e3, e2]).astype(np.int64)
        triangles = sp.coo_matrix(
            (np.ones(tri_rows.size, dtype=np.int8), (tri_rows, tri_cols)),
            shape=(m, m),
        ).tocsr()
        triangles.data[:] = 1
        matrix = candidates - triangles
        matrix.data[matrix.data < 0] = 0
        matrix.eliminate_zeros()
    else:
        matrix = candidates

    matrix = matrix.astype(np.float64).tocsr()
    matrix.sort_indices()
    if matrix.diagonal().any() or (matrix != matrix.T).nnz:
        raise AssertionError("wedge interaction matrix must be loop-free and symmetric")
    if matrix.nnz and not np.all(matrix.data == 1.0):
        raise AssertionError("wedge interactions must be unweighted 0/1 entries")
    if matrix.nnz % 2:
        raise AssertionError("oriented wedge count is odd: enumeration was doubled incorrectly")
    return matrix


def prepare_wedge_interaction(
    g: dict,
    triangle_enumerator: Callable,
    cache_dir: Optional[Path] = None,
    overwrite: bool = False,
) -> WedgeInteraction:
    """Enumerate triangles once, build M, and optionally cache both structures.

    ``triangle_enumerator`` is normally ``common.chiba_nishizeki_csr``.  It is
    injected to keep this low-level module independent of the project's graph
    loading module and easy to unit test.
    """
    fingerprint = graph_fingerprint(g)
    matrix_path = metadata_path = None
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        matrix_path = cache_dir / f"wedge_{fingerprint}.npz"
        metadata_path = cache_dir / f"wedge_{fingerprint}_meta.npz"
        if not overwrite and matrix_path.exists() and metadata_path.exists():
            matrix = sp.load_npz(matrix_path).tocsr().astype(np.float64)
            meta = np.load(metadata_path)
            return WedgeInteraction(
                matrix=matrix,
                triangle_e1=meta["e1"].astype(np.int32),
                triangle_e2=meta["e2"].astype(np.int32),
                triangle_e3=meta["e3"].astype(np.int32),
                wmax=int(meta["wmax"]),
                num_wedges=int(meta["num_wedges"]),
                graph_hash=fingerprint,
            )

    e1, e2, e3, triangle_counts = triangle_enumerator(
        g, count_triangles=True, verbose=False
    )
    e1 = np.asarray(e1, dtype=np.int32)
    e2 = np.asarray(e2, dtype=np.int32)
    e3 = np.asarray(e3, dtype=np.int32)
    matrix = build_wedge_matrix(g, e1, e2, e3)
    row_sums = np.asarray(matrix.sum(axis=1)).ravel()
    wmax = int(row_sums.max()) if row_sums.size else 0
    formula_rows = (
        g["deg"][g["u"]] + g["deg"][g["v"]] - 2
        - 2 * np.asarray(triangle_counts, dtype=np.int64)
    )
    if row_sums.size and not np.array_equal(row_sums.astype(np.int64), formula_rows):
        raise AssertionError("sparse M row sums disagree with ESPRESSO wedge pressure")
    num_wedges = int(matrix.nnz // 2)

    if matrix_path is not None:
        sp.save_npz(matrix_path, matrix)
        np.savez_compressed(
            metadata_path, e1=e1, e2=e2, e3=e3,
            wmax=np.int64(wmax), num_wedges=np.int64(num_wedges),
        )
    return WedgeInteraction(matrix, e1, e2, e3, wmax, num_wedges, fingerprint)


def compute_wedge_spectrum(
    interaction: WedgeInteraction,
    cache_dir: Optional[Path] = None,
    overwrite: bool = False,
    eig_tol: float = 1e-10,
) -> WedgeSpectrum:
    """Compute the smallest *algebraic* and largest algebraic eigenvalues."""
    cache_path = None
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"spectrum_{interaction.graph_hash}.npz"
        if cache_path.exists() and not overwrite:
            data = np.load(cache_path)
            return WedgeSpectrum(
                float(data["lambda_min"]), float(data["lambda_max"]),
                np.asarray(data["v_min"], dtype=np.float64),
            )

    matrix = interaction.matrix
    m = matrix.shape[0]
    if m == 0:
        spectrum = WedgeSpectrum(0.0, 0.0, np.empty(0, dtype=np.float64))
    elif matrix.nnz == 0:
        v = np.zeros(m, dtype=np.float64)
        v[0] = 1.0
        spectrum = WedgeSpectrum(0.0, 0.0, v)
    elif m <= 2:
        # A constant-size dense solve avoids scipy's k >= N limitation.  No
        # graph-scale dense matrix is ever materialized.
        vals, vecs = np.linalg.eigh(matrix.toarray())
        spectrum = WedgeSpectrum(float(vals[0]), float(vals[-1]), vecs[:, 0])
    else:
        min_vals, min_vecs = eigsh(matrix, k=1, which="SA", tol=eig_tol)
        max_vals = eigsh(matrix, k=1, which="LA", return_eigenvectors=False,
                         tol=eig_tol)
        spectrum = WedgeSpectrum(
            float(min_vals[0]), float(max_vals[0]),
            np.asarray(min_vecs[:, 0], dtype=np.float64),
        )

    if spectrum.lambda_min > 1e-8:
        raise AssertionError("lambda_min(M) must be non-positive for loop-free M")
    norm = np.linalg.norm(spectrum.v_min)
    if m and norm:
        spectrum.v_min /= norm
    if cache_path is not None:
        np.savez_compressed(
            cache_path,
            lambda_min=np.float64(spectrum.lambda_min),
            lambda_max=np.float64(spectrum.lambda_max),
            v_min=spectrum.v_min,
        )
    return spectrum


def assert_operator_matches(
    interaction: WedgeInteraction,
    wedge_pressure: Callable[[np.ndarray], np.ndarray],
    seed: int = 130,
    atol: float = 1e-10,
    finite_difference: bool = True,
) -> None:
    """Check Mx, V=1/2 p^T M p, and finite-difference gradient identities."""
    m = interaction.matrix.shape[0]
    if m == 0:
        return
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.15, 0.85, size=m)
    mp = interaction.matrix @ p
    existing = np.asarray(wedge_pressure(p), dtype=np.float64)
    if not np.allclose(mp, existing, atol=atol, rtol=1e-10):
        raise AssertionError("M @ p disagrees with ESPRESSO wedge pressure")

    value = lambda z: 0.5 * float(z @ (interaction.matrix @ z))
    if not np.isclose(value(p), 0.5 * float(p @ mp), atol=atol):
        raise AssertionError("V(p) != 0.5 p^T M p")
    if not finite_difference:
        return
    eps = 1e-6
    finite_difference = np.empty(m, dtype=np.float64)
    for i in range(m):
        plus, minus = p.copy(), p.copy()
        plus[i] += eps
        minus[i] -= eps
        finite_difference[i] = (value(plus) - value(minus)) / (2 * eps)
    if not np.allclose(finite_difference, mp, atol=2e-6, rtol=2e-6):
        raise AssertionError("finite-difference gradient of V disagrees with M @ p")


def assert_hessian_threshold(
    spectrum: WedgeSpectrum, lambd: float, gamma: float, gamma_c_minus: float,
    atol: float = 1e-8,
) -> None:
    """Verify the entropy Hessian identity at p=1/2."""
    direct = lambd * spectrum.lambda_min + 4.0 * gamma
    predicted = 4.0 * (gamma - gamma_c_minus)
    if not np.isclose(direct, predicted, atol=atol, rtol=1e-8):
        raise AssertionError(
            f"Hessian threshold mismatch: {direct} != {predicted}"
        )
