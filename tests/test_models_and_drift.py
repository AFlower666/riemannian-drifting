import unittest

import torch

from spd_drifting.data import sample_spd_mixture
from spd_drifting.drift import (
    euclidean_drift,
    feature_drifting_loss,
    manifold_drift,
    manifold_drifting_loss,
)
from spd_drifting.geometry import AIRM, LogEuclidean
from spd_drifting.models import CholeskyGenerator, MatrixExponentialGenerator, SPDNetEncoder


class ModelAndDriftTests(unittest.TestCase):
    def test_generator_outputs_spd(self):
        model = CholeskyGenerator(noise_dim=5, matrix_size=3, hidden_dim=16)
        output = model(torch.randn(8, 5))
        eigenvalues = torch.linalg.eigvalsh(output)
        self.assertTrue(torch.all(eigenvalues > 0))

    def test_matrix_exponential_generator_outputs_spd(self):
        model = MatrixExponentialGenerator(noise_dim=5, matrix_size=3, hidden_dim=16)
        output = model(torch.randn(8, 5))
        self.assertTrue(torch.all(torch.linalg.eigvalsh(output) > 0))

    def test_cached_log_euclidean_field_matches_generic_formula(self):
        generated = sample_spd_mixture(5, matrix_size=3)
        positive = sample_spd_mixture(6, matrix_size=3)
        geometry = LogEuclidean()

        class GenericWrapper:
            def distance_sq(self, x, y):
                return geometry.distance_sq(x, y)

            def logmap(self, x, y):
                return geometry.logmap(x, y)

            def tangent_norm_sq(self, x, v):
                return geometry.tangent_norm_sq(x, v)

        for kernel in ("laplace", "gaussian"):
            cached = manifold_drift(
                generated, positive, geometry,
                temperatures=(0.5,), normalize_each=False, kernel=kernel,
            )
            generic = manifold_drift(
                generated, positive, GenericWrapper(),
                temperatures=(0.5,), normalize_each=False, kernel=kernel,
            )
            self.assertTrue(torch.allclose(cached, generic, atol=1e-5, rtol=1e-5))

    def test_spdnet_encoder_shape(self):
        encoder = SPDNetEncoder(input_size=3, feature_size=2)
        output = encoder(sample_spd_mixture(7, matrix_size=3))
        self.assertEqual(output.shape, (7, 4))

    def test_manifold_loss_backpropagates(self):
        for geometry in (LogEuclidean(), AIRM()):
            model = CholeskyGenerator(noise_dim=5, matrix_size=2, hidden_dim=16)
            generated = model(torch.randn(6, 5))
            positive = sample_spd_mixture(7, matrix_size=2)
            loss, _ = manifold_drifting_loss(
                generated,
                positive,
                geometry,
                step_size=0.02,
                temperatures=(0.5,),
            )
            loss.backward()
            gradient_norm = sum(
                parameter.grad.abs().sum().item()
                for parameter in model.parameters()
                if parameter.grad is not None
            )
            self.assertGreater(gradient_norm, 0)

    def test_spdnet_feature_loss_backpropagates_to_generator_only(self):
        model = CholeskyGenerator(noise_dim=5, matrix_size=3, hidden_dim=16)
        encoder = SPDNetEncoder(input_size=3)
        encoder.requires_grad_(False)
        generated = model(torch.randn(6, 5))
        positive = sample_spd_mixture(7, matrix_size=3)
        loss, _ = feature_drifting_loss(
            generated, positive, encoder, temperatures=(0.5,)
        )
        loss.backward()
        self.assertTrue(any(p.grad is not None for p in model.parameters()))
        self.assertTrue(all(p.grad is None for p in encoder.parameters()))

    def test_equal_positive_and_negative_batches_give_zero_drift(self):
        samples = sample_spd_mixture(6, matrix_size=2)
        for geometry in (LogEuclidean(), AIRM()):
            drift = manifold_drift(
                samples,
                samples.clone(),
                geometry,
                negative=samples.clone(),
                temperatures=(0.5,),
                normalize_each=False,
            )
            self.assertTrue(torch.allclose(drift, torch.zeros_like(drift), atol=1e-7))

    def test_equal_batches_zero_for_implicit_negative_and_row_ablation(self):
        samples = sample_spd_mixture(5, matrix_size=2)
        for geometry in (LogEuclidean(), AIRM()):
            drift = manifold_drift(
                samples,
                samples,
                geometry,
                temperatures=(0.2, 0.5),
                affinity_normalization="row",
                normalize_each=False,
            )
            self.assertTrue(torch.equal(drift, torch.zeros_like(drift)))

        vectors = torch.randn(5, 3)
        self.assertTrue(
            torch.equal(
                euclidean_drift(
                    vectors,
                    vectors,
                    temperatures=(0.1, 0.3),
                    affinity_normalization="row",
                    normalize_each=False,
                ),
                torch.zeros_like(vectors),
            )
        )

    def test_temperature_and_step_validation(self):
        generated = sample_spd_mixture(3, matrix_size=2)
        with self.assertRaises(ValueError):
            manifold_drift(generated, generated + 0.1, LogEuclidean(), temperatures=())
        with self.assertRaises(ValueError):
            manifold_drift(generated, generated + 0.1, LogEuclidean(), temperatures=(0.0,))
        with self.assertRaises(ValueError):
            manifold_drifting_loss(generated, generated + 0.1, LogEuclidean(), step_size=0.0)


if __name__ == "__main__":
    unittest.main()
