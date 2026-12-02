import unittest

import torch

from spd_drifting.drift import manifold_drifting_loss
from spd_drifting.geometry import AIRM, LogEuclidean, matrix_exp


class TargetTrustRadiusTests(unittest.TestCase):
    def test_target_distance_bounded_and_gradient_finite(self):
        torch.manual_seed(7)
        for geometry in (AIRM(1e-12), LogEuclidean(1e-12)):
            generated = torch.eye(3, dtype=torch.float64).repeat(6, 1, 1).requires_grad_()
            positive = matrix_exp(torch.randn(6, 3, 3, dtype=torch.float64) * 4)
            loss, info = manifold_drifting_loss(generated, positive, geometry,
                step_size=10, temperatures=(1.,), normalize_each=False, max_target_distance=.2)
            self.assertLessEqual(float(loss.detach()), .2**2 + 1e-8)
            self.assertGreater(info["target_clipped_fraction"], 0)
            loss.backward()
            self.assertTrue(torch.isfinite(generated.grad).all())


if __name__ == "__main__":
    unittest.main()
