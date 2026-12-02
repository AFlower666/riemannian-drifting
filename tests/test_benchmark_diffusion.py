import unittest

import torch

from spd_drifting.benchmark_diffusion import BenchmarkLogDDPM, smat, svec
from spd_drifting.geometry import matrix_exp, symmetrize


class BenchmarkDiffusionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(72)
        raw = 0.2 * torch.randn(24, 3, 3, dtype=torch.float64)
        self.train = matrix_exp(symmetrize(raw))
        self.model = BenchmarkLogDDPM(3, self.train, hidden_dim=24, diffusion_steps=20)

    def test_symmetric_chart_roundtrip_and_isometry(self):
        raw = symmetrize(torch.randn(5, 3, 3, dtype=torch.float64))
        coords = svec(raw)
        self.assertTrue(torch.allclose(raw, smat(coords, 3)))
        self.assertTrue(torch.allclose(raw.square().sum((-2, -1)), coords.square().sum(-1), atol=1e-12, rtol=1e-12))

    def test_train_only_normalization_and_state_restore(self):
        encoded = self.model.encode(self.train)
        self.assertTrue(torch.allclose(encoded.mean(0), torch.zeros(6, dtype=torch.float64), atol=1e-12))
        self.assertTrue(torch.allclose(encoded.std(0, unbiased=False), torch.ones(6, dtype=torch.float64)))
        self.assertTrue(torch.allclose(self.model.decode(encoded), self.train, atol=1e-10))
        before = self.model.chart_mean.clone()
        self.model.encode(self.train * 3)
        self.assertTrue(torch.equal(before, self.model.chart_mean))
        restored = BenchmarkLogDDPM(3, self.train * 2, hidden_dim=24, diffusion_steps=20)
        restored.load_state_dict(self.model.state_dict())
        self.assertTrue(torch.equal(restored.encode(self.train), encoded))

    def test_schedule_and_posterior(self):
        self.assertLess(self.model.alpha_bars[-1].item(), 1e-4)
        self.assertEqual(self.model.posterior_variance[0].item(), 0.0)
        self.assertTrue((self.model.posterior_variance <= self.model.betas).all())
        self.assertAlmostEqual(self.model.posterior_x0_coefficient[0].item(), 1.0, places=12)
        self.assertEqual(self.model.posterior_xt_coefficient[0].item(), 0.0)

    def test_cached_and_uncached_loss_match_and_finite_gradients(self):
        torch.manual_seed(9)
        uncached = self.model.loss(self.train)
        torch.manual_seed(9)
        cached = self.model.loss_coordinates(self.model.encode(self.train).detach())
        self.assertTrue(torch.equal(uncached, cached))
        cached.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.model.parameters()))

    def test_oracle_zero_clean_posterior_and_sample_reproducibility(self):
        # An exact epsilon predictor for a point mass at normalized coordinate 0.
        self.model.predict_noise = lambda noisy, t: noisy / (1 - self.model.alpha_bars[t]).sqrt().unsqueeze(-1)
        generated = self.model.sample_coordinates(8, torch.Generator().manual_seed(20))
        self.assertTrue(torch.allclose(generated, torch.zeros_like(generated), atol=1e-12))
        matrices = self.model.sample(8, torch.Generator().manual_seed(20))
        self.assertTrue(torch.isfinite(matrices).all())
        self.assertTrue((torch.linalg.eigvalsh(matrices) > 0).all())
        self.assertTrue(torch.equal(matrices, self.model.sample(8, torch.Generator().manual_seed(20))))

    def test_untrained_sampler_finite_and_spd(self):
        first = self.model.sample(8, torch.Generator().manual_seed(33))
        second = self.model.sample(8, torch.Generator().manual_seed(33))
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.isfinite(first).all())
        self.assertTrue((torch.linalg.eigvalsh(first) > 0).all())


if __name__ == "__main__":
    unittest.main()
