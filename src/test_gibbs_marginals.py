"""Tests for exact Gibbs enumeration and the small-graph design."""

from __future__ import annotations

import itertools
import unittest

import numpy as np

from common import chiba_nishizeki_csr
from gibbs_marginal_experiment import (
    exact_gibbs_marginals,
    interaction_pairs,
    small_graph_suite,
)
from transition_experiment import graph_from_edges
from wedge_interaction import prepare_wedge_interaction


class GibbsMarginalTests(unittest.TestCase):
    @staticmethod
    def interaction(n, edges):
        graph = graph_from_edges(n, edges)
        return prepare_wedge_interaction(graph, chiba_nishizeki_csr)

    def test_single_edge_matches_logistic_probability(self):
        interaction = self.interaction(2, [(0, 1)])
        alpha = 1.3
        gammas = np.asarray([0.2, 0.7, 2.0])
        result = exact_gibbs_marginals(interaction, alpha, 0.8, gammas)
        expected = 1.0 / (1.0 + np.exp(-alpha / gammas))
        np.testing.assert_allclose(result["marginals"][:, 0], expected,
                                   rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(
            result["log_partition"],
            np.logaddexp(0.0, -alpha / gammas),
            rtol=1e-13, atol=1e-13)

    def test_open_wedge_matches_direct_brute_force(self):
        interaction = self.interaction(3, [(0, 1), (1, 2)])
        alpha, lambd = 0.8, 1.1
        gammas = np.asarray([0.35, 1.2])
        result = exact_gibbs_marginals(
            interaction, alpha, lambd, gammas, chunk_size=2)
        left, right = interaction_pairs(interaction)
        states = np.asarray(list(itertools.product((0.0, 1.0), repeat=2)))
        costs = (alpha * np.sum(1 - states, axis=1) +
                 lambd * np.sum(states[:, left] * states[:, right], axis=1))
        for index, gamma in enumerate(gammas):
            weights = np.exp(-costs / gamma)
            expected_mu = states.T @ weights / weights.sum()
            expected_pair = ((states[:, left] * states[:, right]).T @ weights /
                             weights.sum())
            np.testing.assert_allclose(result["marginals"][index], expected_mu,
                                       rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(
                result["wedge_covariance"][index],
                expected_pair - expected_mu[left] * expected_mu[right],
                rtol=1e-13, atol=1e-13)
            self.assertAlmostEqual(result["log_partition"][index],
                                   np.log(weights.sum()), places=13)

    def test_balanced_even_cycle_exact_marginals_are_one_half(self):
        interaction = self.interaction(
            8, [(vertex, (vertex + 1) % 8) for vertex in range(8)])
        result = exact_gibbs_marginals(
            interaction, alpha=1.0, lambd=1.0,
            gammas=np.asarray([0.1, 0.5, 2.0]), chunk_size=31)
        np.testing.assert_allclose(result["marginals"], 0.5, atol=1e-13)

    def test_full_design_has_100_bounded_nontrivial_graphs(self):
        suite = list(small_graph_suite("full", 130))
        self.assertEqual(len(suite), 100)
        counts = {}
        for metadata, graph in suite:
            counts[metadata["graph_family"]] = (
                counts.get(metadata["graph_family"], 0) + 1)
            self.assertLessEqual(graph["m"], 20)
            interaction = prepare_wedge_interaction(graph, chiba_nishizeki_csr)
            self.assertGreater(interaction.matrix.nnz, 0, metadata["graph_id"])
        self.assertEqual(counts, {
            "even_cycle": 8, "er": 23, "sbm": 23, "ba": 23, "rgg": 23})


if __name__ == "__main__":
    unittest.main()
