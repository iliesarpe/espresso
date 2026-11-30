"""Structural tests for the regular-graph Gallai-irregularity experiment."""

import unittest

import numpy as np

import gallai_irregularity_experiment as experiment
from common import chiba_nishizeki_csr
from wedge_interaction import prepare_wedge_interaction


class GallaiIrregularityTests(unittest.TestCase):
    def test_triangle_free_regular_start_satisfies_theorem(self):
        for degree in (4, 6):
            graph = experiment.triangle_free_regular_graph(100, degree, 130 + degree)
            interaction = prepare_wedge_interaction(graph, chiba_nishizeki_csr)
            stats = experiment.structural_statistics(graph, degree, interaction)
            self.assertTrue(np.all(graph["deg"] == degree))
            self.assertTrue(experiment.is_connected(graph))
            self.assertEqual(stats["num_triangles"], 0)
            self.assertEqual(stats["gallai_irregularity"], 0.0)
            self.assertEqual(stats["mean_gallai_degree"], 2 * (degree - 1))

    def test_two_edge_swaps_preserve_simple_regular_graph(self):
        degree = 4
        graph = experiment.triangle_free_regular_graph(100, degree, 991)
        original_edges = experiment.edge_set_from_graph(graph)
        swapped, completed = experiment.apply_edge_swaps(
            original_edges, 100, np.random.default_rng(992))
        result = experiment.transition.graph_from_edges(graph["n"], swapped)
        self.assertEqual(completed, 100)
        self.assertEqual(len(swapped), len(original_edges))
        self.assertTrue(np.all(result["deg"] == degree))
        self.assertFalse(any(a == b for a, b in swapped))

    def test_irregularity_is_gallai_degree_cv(self):
        degree = 6
        graph = experiment.triangle_free_regular_graph(100, degree, 201)
        swapped, _ = experiment.apply_edge_swaps(
            experiment.edge_set_from_graph(graph), 240, np.random.default_rng(202))
        result = experiment.transition.graph_from_edges(graph["n"], swapped)
        interaction = prepare_wedge_interaction(result, chiba_nishizeki_csr)
        stats = experiment.structural_statistics(result, degree, interaction)
        self.assertAlmostEqual(stats["gallai_irregularity"],
                               stats["gallai_degree_cv"], places=12)

    def test_residual_field_normalization_matches_direct_gradient(self):
        degree = 6
        lambd = 1.0
        graph = experiment.triangle_free_regular_graph(100, degree, 301)
        swapped, _ = experiment.apply_edge_swaps(
            experiment.edge_set_from_graph(graph), 240, np.random.default_rng(302))
        result = experiment.transition.graph_from_edges(graph["n"], swapped)
        interaction = prepare_wedge_interaction(result, chiba_nishizeki_csr)
        stats = experiment.structural_statistics(result, degree, interaction)
        gallai_degrees = np.asarray(interaction.matrix.sum(axis=1)).ravel()
        alpha = lambd * gallai_degrees.mean() / 2.0
        gradient_at_half = -alpha + lambd * gallai_degrees / 2.0
        direct_rms = np.linalg.norm(gradient_at_half) / np.sqrt(result["m"])
        lambda_min = np.linalg.eigvalsh(interaction.matrix.toarray())[0]
        rms, normalized = experiment.residual_field_statistics(
            lambd, stats["std_gallai_degree"], lambda_min)
        self.assertAlmostEqual(rms, direct_rms, places=12)
        self.assertAlmostEqual(normalized, rms / (-lambd * lambda_min / 4.0),
                               places=12)


if __name__ == "__main__":
    unittest.main()
