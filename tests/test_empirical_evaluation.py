import unittest

import torch

from spd_drifting.evaluation import empirical_spd_metrics
from spd_drifting.geometry import matrix_exp


class EmpiricalEvaluationTests(unittest.TestCase):
    def test_identical_samples_match_and_cover_fitted_modes(self):
        centers = torch.stack([torch.eye(2) * x for x in (-1.0, 0.0, 1.0)])
        log_samples = centers.repeat_interleave(16, dim=0)
        samples = matrix_exp(log_samples)
        metrics = empirical_spd_metrics(
            samples, samples,
            mode_centers=centers.flatten(1),
            mode_radii=torch.full((3,), 0.1),
            reference_weights=torch.full((3,), 1 / 3),
        )
        self.assertLess(metrics["log_mmd_sq"], 1e-6)
        self.assertEqual(metrics["mode_coverage"], 1.0)
        self.assertLess(metrics["mode_mass_l1"], 1e-6)
        self.assertEqual(metrics["spd_validity"], 1.0)

    def test_unlabelled_evaluation_does_not_invent_mode_metrics(self):
        raw = torch.randn(8, 2, 2)
        samples = matrix_exp((raw + raw.transpose(-1, -2)) / 2)
        metrics = empirical_spd_metrics(samples, samples)
        self.assertNotIn("mode_coverage", metrics)


if __name__ == "__main__":
    unittest.main()
