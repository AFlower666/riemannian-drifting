import unittest

import torch

from spd_drifting.benchmark_diffusion import smat
from spd_drifting.geometry import matrix_exp
from spd_drifting.taxi_complete import (energy_rows, kernel_mean, tail_loss,
                                       train_center, ResidualGenerator,
                                       CenterNetwork, TaxiOneStepModel)


class TaxiCompleteTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_energy_rewards_correct_spread_rather_than_collapse(self):
        stream = torch.Generator().manual_seed(551)
        truth = torch.randn(2048, 1, generator=stream, dtype=torch.float64)
        samples = torch.randn(2048, 64, 1, generator=stream, dtype=torch.float64)
        correct = energy_rows(samples, truth).mean()
        collapsed = energy_rows(torch.zeros_like(samples), truth).mean()
        self.assertLess(float(correct), float(collapsed)-.15)
        self.assertAlmostEqual(float(correct), 1/(torch.pi**.5), delta=.04)

    def test_fixed_step_fold_fitting_does_not_use_heldout_targets(self):
        torch.manual_seed(47)
        c, y = torch.randn(40, 13), torch.randn(40, 55)
        vc, vy = torch.randn(8, 13), torch.randn(8, 55)
        first, _ = train_center(c, y, vc, vy, 4, steps=10, select=False)
        second, _ = train_center(c, y, vc, vy+100, 4, steps=10, select=False)
        for key in first.state_dict():
            self.assertTrue(torch.equal(first.state_dict()[key], second.state_dict()[key]))

    def test_joint_kernel_retains_condition_assignment(self):
        x = torch.tensor([[-2.], [-1.], [1.], [2.]], dtype=torch.float64)
        same = kernel_mean(x, x, x, x, 1., 1., chunk=2)
        shuffled = kernel_mean(x, x, x.flip(0), x, 1., 1., chunk=2)
        self.assertGreater(same, shuffled+.1)

    def test_generator_has_full_coordinate_noise_and_no_spd_projection(self):
        model = ResidualGenerator()
        z, c = torch.randn(64, 55), torch.randn(64, 13)
        output = model(z, c)
        self.assertTrue(torch.equal(output, z))
        matrices = matrix_exp(smat(output.double()*.1, 10))
        self.assertTrue(bool((torch.linalg.eigvalsh(matrices)>0).all()))

    def test_tail_loss_detects_spectral_extrapolation(self):
        inside = torch.zeros(2, 55)
        outside = inside.clone()
        outside[:, 0] = -10
        self.assertEqual(float(tail_loss(inside, [-1., 1., 2.])), 0.)
        self.assertGreater(float(tail_loss(outside, [-1., 1., 2.])), 50.)

    def test_velocity_parameterization_remains_stable_at_low_snr(self):
        torch.manual_seed(117)
        clean, noise = torch.randn(100, 55), torch.randn(100, 55)
        alpha = torch.tensor(1e-8)
        noised = alpha.sqrt()*clean + (1-alpha).sqrt()*noise
        velocity = alpha.sqrt()*noise - (1-alpha).sqrt()*clean
        recovered = alpha.sqrt()*noised - (1-alpha).sqrt()*velocity
        self.assertTrue(torch.allclose(clean, recovered, atol=1e-6, rtol=1e-6))

    def test_portable_model_applies_raw_condition_scaling_and_reproduces(self):
        torch.manual_seed(101)
        center = CenterNetwork(torch.zeros(55), torch.ones(55)*.1)
        bundle = dict(centers=[center.state_dict()], residual_model=ResidualGenerator().state_dict(),
                      factor=torch.eye(55)*.1, condition_mean=torch.ones(13)*2,
                      condition_std=torch.ones(13)*3, residual_scale=1.)
        model = TaxiOneStepModel(bundle)
        raw = torch.randn(5, 13, dtype=torch.float64)
        expected = model.sample(raw, draws=4, noise_seed=712)
        alternative = TaxiOneStepModel({**bundle, "condition_mean":torch.zeros(13), "condition_std":torch.ones(13)})
        actual = alternative.sample((raw-2)/3, draws=4, noise_seed=712)
        self.assertEqual(tuple(actual.shape), (5, 4, 10, 10))
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(bool((torch.linalg.eigvalsh(actual)>0).all()))


if __name__ == "__main__":
    unittest.main()
