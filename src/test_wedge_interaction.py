"""Sanity/unit tests for the sparse STC wedge interaction graph."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

import numpy as np
from scipy.special import expit, xlogy

from common import chiba_nishizeki_csr
from wedge_interaction import (
    assert_hessian_threshold,
    assert_operator_matches,
    compute_wedge_spectrum,
    prepare_wedge_interaction,
)


def csr_graph(n, edges):
    edges = sorted({tuple(sorted(map(int, edge))) for edge in edges
                    if edge[0] != edge[1]})
    u = np.asarray([edge[0] for edge in edges], dtype=np.int32)
    v = np.asarray([edge[1] for edge in edges], dtype=np.int32)
    m = len(edges)
    deg = (np.bincount(u, minlength=n) + np.bincount(v, minlength=n)).astype(np.int64)
    src = np.concatenate([u, v]).astype(np.int64)
    dst = np.concatenate([v, u]).astype(np.int64)
    eid = np.concatenate([np.arange(m), np.arange(m)]).astype(np.int64)
    order = np.argsort(src, kind="stable")
    nbr_ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(src, minlength=n), out=nbr_ptr[1:])
    return {
        "n": n, "m": m, "u": u, "v": v, "deg": deg,
        "nbr_ptr": nbr_ptr, "nbr_node": dst[order].astype(np.int32),
        "nbr_eid": eid[order].astype(np.int32),
        "node_ids": np.arange(n, dtype=np.int64),
    }


def load_nespresso_class():
    path = Path(__file__).with_name("n-espresso.py")
    spec = importlib.util.spec_from_file_location("nespresso_for_wedge_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.NESpressoNL


class WedgeInteractionTests(unittest.TestCase):
    def prepare(self, g):
        return prepare_wedge_interaction(g, chiba_nishizeki_csr)

    def test_path_has_no_orientation_doubling(self):
        interaction = self.prepare(csr_graph(4, [(0, 1), (1, 2), (2, 3)]))
        expected = np.asarray([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float)
        np.testing.assert_array_equal(interaction.matrix.toarray(), expected)
        self.assertEqual(interaction.num_wedges, 2)
        self.assertEqual(interaction.matrix.nnz, 4)

    def test_triangle_has_no_open_wedges(self):
        interaction = self.prepare(csr_graph(3, [(0, 1), (1, 2), (0, 2)]))
        self.assertEqual(interaction.matrix.nnz, 0)
        self.assertEqual(interaction.wmax, 0)

    def test_existing_wedge_pressure_and_finite_difference(self):
        g = csr_graph(7, [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4),
                          (4, 5), (5, 6), (6, 3), (1, 5)])
        interaction = self.prepare(g)
        NESpressoNL = load_nespresso_class()
        opt = NESpressoNL(
            csr=g, triangle_arrays=(interaction.triangle_e1,
                                    interaction.triangle_e2,
                                    interaction.triangle_e3),
        )

        def pressure(p):
            s = (np.bincount(opt.u_arr, weights=p, minlength=opt.n_nodes) +
                 np.bincount(opt.v_arr, weights=p, minlength=opt.n_nodes))
            e1, e2, e3 = opt.e1_arr, opt.e2_arr, opt.e3_arr
            tri = (np.bincount(e1, weights=p[e2] + p[e3], minlength=opt.m) +
                   np.bincount(e2, weights=p[e1] + p[e3], minlength=opt.m) +
                   np.bincount(e3, weights=p[e1] + p[e2], minlength=opt.m))
            return s[opt.u_arr] + s[opt.v_arr] - 2 * p - tri

        assert_operator_matches(interaction, pressure)

    def test_sparse_spectrum_matches_dense_tiny_graphs(self):
        rng = np.random.default_rng(130)
        for n in range(4, 10):
            possible = [(u, v) for u in range(n) for v in range(u + 1, n)]
            chosen = [edge for edge in possible if rng.random() < 0.32]
            interaction = self.prepare(csr_graph(n, chosen))
            spectrum = compute_wedge_spectrum(interaction)
            dense_values = np.linalg.eigvalsh(interaction.matrix.toarray())
            if dense_values.size:
                self.assertAlmostEqual(spectrum.lambda_min, dense_values[0], places=8)
                self.assertAlmostEqual(spectrum.lambda_max, dense_values[-1], places=8)

    def test_even_cycle_spectrum_and_hessian_threshold(self):
        n = 20
        interaction = self.prepare(csr_graph(n, [(i, (i + 1) % n) for i in range(n)]))
        spectrum = compute_wedge_spectrum(interaction)
        self.assertAlmostEqual(spectrum.lambda_min, -2.0, places=8)
        self.assertAlmostEqual(spectrum.lambda_max, 2.0, places=8)
        gamma_c = -spectrum.lambda_min / 4.0
        self.assertAlmostEqual(gamma_c, 0.5, places=8)
        for tau, sign in [(0.8, -1), (1.0, 0), (1.2, 1)]:
            gamma = tau * gamma_c
            assert_hessian_threshold(spectrum, 1.0, gamma, gamma_c)
            value = spectrum.lambda_min + 4 * gamma
            self.assertEqual(int(np.sign(value)), sign)

    def test_explicit_gamma_and_vector_initialization_are_preserved(self):
        g = csr_graph(6, [(i, (i + 1) % 6) for i in range(6)])
        interaction = self.prepare(g)
        NESpressoNL = load_nespresso_class()
        opt = NESpressoNL(
            csr=g, alpha=1.0, lambd=0.4, gamma_override=0.123,
            max_iter=3, force_iters=True,
            triangle_arrays=(interaction.triangle_e1, interaction.triangle_e2,
                             interaction.triangle_e3),
        )
        self.assertAlmostEqual(opt.gamma, 0.123)
        self.assertAlmostEqual(opt.L, 0.123 + 0.4 * interaction.wmax / 4.0)
        initial = np.linspace(0.2, 0.8, g["m"])
        _, result, history = opt.optimize(verbose=False, initial_p=initial)
        self.assertEqual(result.shape, initial.shape)
        self.assertEqual(len(history), 3)
        self.assertAlmostEqual(opt.gamma, 0.123)

    def test_repository_objective_gradient_and_one_step_match_definition(self):
        """Cross-check the production update against an independent sparse M."""
        g = csr_graph(7, [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4),
                          (4, 5), (5, 6), (6, 3), (1, 5)])
        interaction = self.prepare(g)
        NESpressoNL = load_nespresso_class()
        alpha, lambd, gamma = 0.7, 0.31, 0.23
        opt = NESpressoNL(
            csr=g, alpha=alpha, lambd=lambd, gamma_override=gamma,
            max_iter=1, force_iters=True,
            triangle_arrays=(interaction.triangle_e1, interaction.triangle_e2,
                             interaction.triangle_e3),
        )
        p0 = np.linspace(0.13, 0.87, g["m"])
        pressure = interaction.matrix @ p0
        y0 = np.log(p0 / (1.0 - p0))
        gradient = -alpha + lambd * pressure + gamma * y0
        expected = expit(y0 - gradient / opt.L)

        _, actual, history = opt.optimize(verbose=False, initial_p=p0)
        np.testing.assert_allclose(actual, expected, atol=2e-15, rtol=2e-15)

        expected_pressure = interaction.matrix @ expected
        expected_entropy = -np.sum(
            xlogy(expected, expected) + xlogy(1.0 - expected, 1.0 - expected))
        expected_objective = (
            alpha * np.sum(1.0 - expected)
            + 0.5 * lambd * float(expected @ expected_pressure)
            - gamma * expected_entropy
        )
        self.assertAlmostEqual(history[-1], expected_objective, places=12)
        expected_fixed = expit((alpha - lambd * expected_pressure) / gamma)
        self.assertAlmostEqual(
            opt.last_fixed_point_residual,
            float(np.max(np.abs(expected - expected_fixed))), places=12)
        expected_gradient = (
            -alpha + lambd * expected_pressure
            + gamma * np.log(expected / (1.0 - expected)))
        self.assertAlmostEqual(
            opt.last_gradient_residual,
            float(np.max(np.abs(expected_gradient))), places=12)


if __name__ == "__main__":
    unittest.main()
