import unittest

import torch

from spd_drifting.drift import manifold_drift
from spd_drifting.geometry import AIRM, matrix_exp, symmetrize
from spd_drifting.simple_spd_drifting import SPDGenerator, spd_drifting_loss


class SimpleSPDTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(83)
        self.model = SPDGenerator(noise_dim=6, matrix_size=3, hidden_dim=16).double()

    def test_one_forward_outputs_spd(self):
        samples = self.model(torch.randn(8, 6, dtype=torch.float64))
        self.assertEqual(tuple(samples.shape), (8, 3, 3))
        self.assertTrue((torch.linalg.eigvalsh(samples) > 0).all())

    def test_loss_matches_log_exp_frozen_target_definition(self):
        generated = self.model(torch.randn(8, 6, dtype=torch.float64))
        positive = matrix_exp(.2 * symmetrize(torch.randn(8, 3, 3, dtype=torch.float64)))
        geometry = AIRM(eps=1e-12)
        velocity = manifold_drift(generated, positive, geometry, temperatures=(.5,), normalize_each=False)
        target = geometry.expmap(generated.detach(), .1 * velocity).detach()
        expected = geometry.distance_sq(generated, target).mean()
        actual, _ = spd_drifting_loss(generated, positive)
        torch.testing.assert_close(actual, expected)

    def test_only_prediction_branch_receives_gradients(self):
        generated = self.model(torch.randn(8, 6, dtype=torch.float64))
        positive = matrix_exp(.2 * symmetrize(torch.randn(8, 3, 3, dtype=torch.float64))).requires_grad_()
        loss, _ = spd_drifting_loss(generated, positive)
        loss.backward()
        self.assertIsNone(positive.grad)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in self.model.parameters()))
        self.assertGreater(sum(float(p.grad.square().sum()) for p in self.model.parameters()), 0)


if __name__ == "__main__":
    unittest.main()
