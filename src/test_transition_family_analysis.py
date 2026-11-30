"""Tests for the family-stratified 90-graph saved-results analysis."""

import collections
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

import transition_experiment as experiment


class TransitionFamilyAnalysisTests(unittest.TestCase):
    def test_real_balanced_comparison_matches_synthetic_start_protocol(self):
        interaction = SimpleNamespace(
            num_wedges=12, matrix=SimpleNamespace(shape=(8, 8)))
        settings = experiment.alpha_settings(
            {"graph_family": "real"}, interaction, 0.05,
            real_balanced_comparison=True)
        self.assertEqual(settings[0][1], "balanced")
        self.assertAlmostEqual(settings[0][0], 0.075)
        starts = experiment.initialization_vectors(
            4, np.asarray([0.5, -0.5, 0.5, -0.5]), "real", 130, "full",
            real_balanced_comparison=True)
        self.assertEqual(
            [name for name, _ in starts],
            ["spectral_plus", "spectral_minus", "random_0"])

    def test_designed80_has_exact_family_and_density_counts(self):
        counts = collections.Counter()
        density_counts = collections.Counter()
        for metadata, graph in experiment.suite(
                "full", [], 130, components=("synthetic",),
                synthetic_design="designed80"):
            reconstructed = experiment.designed_synthetic_graph_from_id(
                metadata["graph_id"])
            self.assertIsNotNone(reconstructed)
            family, _, target_degree = reconstructed
            self.assertEqual(family, metadata["graph_family"])
            self.assertEqual(target_degree, metadata["target_mean_degree"])
            self.assertEqual(graph["n"], 200)
            counts[family] += 1
            density_counts[target_degree] += 1
        self.assertEqual(sum(counts.values()), 80)
        self.assertEqual(counts, {"er": 20, "sbm": 20, "ba": 20, "rgg": 20})
        self.assertEqual(density_counts, {8: 40, 16: 40})

    def test_legacy90_has_exact_family_counts(self):
        counts = collections.Counter()
        for metadata, _ in experiment.suite(
                "full", [], 130, components=("synthetic",),
                synthetic_design="legacy90"):
            counts[metadata["graph_family"]] += 1
        self.assertEqual(sum(counts.values()), 90)
        self.assertEqual(counts, {"er": 45, "sbm": 15, "pa": 30})

    def test_quick_only_sbm_is_excluded_from_full_design(self):
        self.assertIsNone(experiment.full_synthetic_graph_from_id(
            "sbm_n100_mid_s131"))

    def test_curve_dispersion_uses_requested_metric(self):
        curves = pd.DataFrame({
            "graph_id": ["a", "a", "b", "b"],
            "alpha_mode": ["balanced"] * 4,
            "gamma": [1.0, 2.0, 1.0, 2.0],
            "gamma_c_minus": [1.0] * 4,
            "polarization": [0.5] * 4,
            "entropy_deficit": [0.0, 0.0, 1.0, 1.0],
        })
        self.assertAlmostEqual(
            experiment.curve_dispersion(
                curves, "gamma_c_minus", "polarization"), 0.0)
        self.assertAlmostEqual(
            experiment.curve_dispersion(
                curves, "gamma_c_minus", "entropy_deficit"), 0.25)

    def test_absolute_gamma_schedule_is_predictor_independent(self):
        args = SimpleNamespace(
            gamma_grid="absolute", gamma_min=0.05,
            gamma_max=16.0, gamma_points=81)
        first = experiment.gamma_schedule(args, gamma_c=1.0)
        second = experiment.gamma_schedule(args, gamma_c=3.0)
        np.testing.assert_allclose(
            [gamma for _, gamma in first], [gamma for _, gamma in second],
            rtol=0.0, atol=0.0)
        self.assertFalse(np.allclose(
            [tau for tau, _ in first], [tau for tau, _ in second]))

    def test_continuous_onset_refines_absolute_grid_point(self):
        gamma = np.geomspace(0.1, 10.0, 41)
        center = np.log(1.37)
        log_gamma = np.log(gamma)
        metric = 1.0 / (1.0 + np.exp(5.0 * (log_gamma - center)))
        curve = pd.DataFrame({"gamma": gamma, "entropy_deficit": metric})
        discrete = experiment.estimate_onset(
            curve, "entropy_deficit", continuous=False)
        continuous = experiment.estimate_onset(
            curve, "entropy_deficit", continuous=True)
        self.assertLess(abs(np.log(continuous / 1.37)),
                        abs(np.log(discrete / 1.37)))


if __name__ == "__main__":
    unittest.main()
