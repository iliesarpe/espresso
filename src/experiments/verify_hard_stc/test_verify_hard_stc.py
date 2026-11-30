from __future__ import annotations

import tempfile
import unittest

import networkx as nx
import numpy as np

from experiments.verify_hard_stc.espresso_reference import (
    objective, solve_multistart, solve_repository_adam,
    solve_repository_nespresso, stationarity_residual,
)
from experiments.verify_hard_stc.exact_hard_stc import (
    canonical_edge, enumerate_hard_labelings, graph_structure, hard_cost,
    milp_optimum_cost,
)
from experiments.verify_hard_stc.graphs import six_node_example
from experiments.verify_hard_stc.metrics import (
    assert_nearest_order_invariant, assert_objective_identity, nearest_optimum,
)


class WedgeEnumerationTests(unittest.TestCase):
    def test_path_has_one_induced_wedge(self):
        structure = graph_structure(nx.path_graph(3))
        self.assertEqual(structure.edges, ((0, 1), (1, 2)))
        np.testing.assert_array_equal(structure.wedges, [[0, 1]])
        self.assertEqual(structure.wedge_triples, ((0, 1, 2),))

    def test_triangle_has_no_induced_wedges(self):
        structure = graph_structure(nx.complete_graph(3))
        self.assertEqual(len(structure.wedges), 0)
        np.testing.assert_array_equal(structure.triangle_count_per_edge, [1, 1, 1])

    def test_cycle_four_has_four_induced_wedges(self):
        structure = graph_structure(nx.cycle_graph(4))
        self.assertEqual(len(structure.wedges), 4)
        np.testing.assert_array_equal(structure.wedge_count_per_edge, [2, 2, 2, 2])


class ObjectiveAndExactSolverTests(unittest.TestCase):
    def test_hard_cost_and_complete_optimum_set(self):
        structure = graph_structure(nx.path_graph(3))
        exact = enumerate_hard_labelings(structure, alpha=0.7, lambd=1.0)
        self.assertAlmostEqual(exact.optimum_cost, 0.7)
        self.assertEqual({_bits(row) for row in exact.optima}, {(0, 1), (1, 0)})
        self.assertEqual(hard_cost(np.array([1, 1]), structure.wedges, 0.7, 1.0), 1.0)

    def test_product_expectation_identity(self):
        structure = graph_structure(nx.cycle_graph(4))
        p = np.array([0.17, 0.39, 0.73, 0.91])
        formula, enumerated = assert_objective_identity(p, structure, 0.7, 1.3)
        self.assertAlmostEqual(formula, enumerated, places=12)

    def test_milp_matches_brute_force(self):
        structure = graph_structure(nx.house_graph())
        exact = enumerate_hard_labelings(structure, alpha=0.7, lambd=1.1)
        self.assertAlmostEqual(exact.optimum_cost,
                               milp_optimum_cost(structure, 0.7, 1.1), places=8)

    def test_six_node_classical_optima_recomputed(self):
        named = six_node_example()
        structure = graph_structure(named.graph)
        exact = enumerate_hard_labelings(structure, alpha=0.7, lambd=10.0)
        actual = {_edge_set(row, structure.edges) for row in exact.classical_optima}
        expected = {
            frozenset({canonical_edge("t", "w"), canonical_edge("t", "s"),
                       canonical_edge("w", "s"), canonical_edge("v", "q")}),
            frozenset({canonical_edge("u", "v"), canonical_edge("u", "t"),
                       canonical_edge("v", "t"), canonical_edge("w", "s")}),
            frozenset({canonical_edge("u", "v"), canonical_edge("v", "t"),
                       canonical_edge("t", "w"), canonical_edge("w", "s")}),
            frozenset({canonical_edge("u", "v"), canonical_edge("t", "w"),
                       canonical_edge("t", "s"), canonical_edge("w", "s")}),
        }
        self.assertEqual(actual, expected)
        self.assertEqual(exact.classical_strong_count, 4)


class OptimizerAndMetricTests(unittest.TestCase):
    def test_reference_optimizer_stationarity_in_convex_regime(self):
        structure = graph_structure(nx.path_graph(4))
        result = solve_multistart(structure, 0.7, 1.0, 1.0,
                                  n_restarts=5, seed=130)
        self.assertLess(result.best.stationarity_residual, 2e-7)
        self.assertEqual(len(result.distinct_solutions), 1)

    def test_analytic_gradient_in_logits(self):
        from experiments.verify_hard_stc.espresso_reference import _objective_and_gradient_y
        structure = graph_structure(nx.cycle_graph(5))
        y = np.linspace(-1.2, 1.1, structure.m)
        value, gradient = _objective_and_gradient_y(y, structure, 0.7, 1.2, 0.4)
        numerical = np.empty_like(y)
        eps = 1e-6
        for i in range(len(y)):
            plus, minus = y.copy(), y.copy()
            plus[i] += eps; minus[i] -= eps
            numerical[i] = (_objective_and_gradient_y(plus, structure, 0.7, 1.2, 0.4)[0]
                            - _objective_and_gradient_y(minus, structure, 0.7, 1.2, 0.4)[0]) / (2 * eps)
        np.testing.assert_allclose(gradient, numerical, atol=2e-7, rtol=2e-6)
        self.assertAlmostEqual(value, objective(1 / (1 + np.exp(-y)), structure, 0.7, 1.2, 0.4))

    def test_both_repository_solvers_match_independent_convex_reference(self):
        graph = nx.house_graph()
        structure = graph_structure(graph)
        reference = solve_multistart(
            structure, 0.7, 0.4, 1.0, n_restarts=5, seed=130).best
        mirror = solve_repository_nespresso(
            graph, structure, 0.7, 0.4, 1.0, iterations=10000)
        adam = solve_repository_adam(
            graph, structure, 0.7, 0.4, 1.0, iterations=10000)

        self.assertLess(reference.stationarity_residual, 2e-7)
        self.assertLess(mirror.stationarity_residual, 1e-7)
        self.assertLess(adam.stationarity_residual, 1e-5)
        np.testing.assert_allclose(mirror.p, reference.p, atol=2e-7, rtol=0)
        np.testing.assert_allclose(adam.p, reference.p, atol=5e-5, rtol=0)
        self.assertAlmostEqual(mirror.objective, reference.objective, places=10)
        self.assertAlmostEqual(adam.objective, reference.objective, places=8)

    def test_closest_solution_is_order_invariant(self):
        optima = np.array([[1, 0, 1], [0, 1, 1], [1, 1, 0]], dtype=np.int8)
        p = np.array([0.55, 0.55, 0.4])
        assert_nearest_order_invariant(p, optima, np.random.default_rng(130))
        nearest = nearest_optimum(p, optima)
        self.assertAlmostEqual(nearest.distance, 1.3)


def _bits(row):
    return tuple(int(x) for x in row)


def _edge_set(row, edges):
    return frozenset(edge for bit, edge in zip(row, edges) if bit)


if __name__ == "__main__":
    unittest.main()
