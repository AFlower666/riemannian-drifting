import unittest

import torch

from spd_drifting.geometry import (
    AIRM,
    LogEuclidean,
    condition_number,
    matrix_exp,
    matrix_log,
    spd_diagnostics,
)


def random_spd(batch: int = 4, size: int = 3) -> torch.Tensor:
    raw = torch.randn(batch, size, size, dtype=torch.float64)
    eye = torch.eye(size, dtype=torch.float64)
    return raw @ raw.transpose(-1, -2) + 0.5 * eye


class GeometryTests(unittest.TestCase):
    def test_log_exp_roundtrip(self):
        x = random_spd()
        recovered = matrix_exp(matrix_log(x))
        self.assertTrue(torch.allclose(x, recovered, atol=1e-8, rtol=1e-7))

    def test_exp_log_roundtrip_for_both_geometries(self):
        x = random_spd()
        y = random_spd()
        for geometry in (LogEuclidean(eps=1e-10), AIRM(eps=1e-10)):
            recovered = geometry.expmap(x, geometry.logmap(x, y))
            self.assertTrue(torch.allclose(y, recovered, atol=1e-7, rtol=1e-6))

    def test_distance_is_symmetric(self):
        x = random_spd()
        y = random_spd()
        for geometry in (LogEuclidean(), AIRM()):
            d_xy = geometry.distance_sq(x, y)
            d_yx = geometry.distance_sq(y, x)
            self.assertTrue(torch.allclose(d_xy, d_yx, atol=1e-7, rtol=1e-6))

    def test_logmap_norm_matches_distance(self):
        x = random_spd()
        y = random_spd()
        for geometry in (LogEuclidean(), AIRM()):
            tangent = geometry.logmap(x, y)
            norm = geometry.tangent_norm_sq(x, tangent)
            distance = geometry.distance_sq(x, y)
            self.assertTrue(torch.allclose(norm, distance, atol=1e-7, rtol=1e-6))

    def test_independent_formula_cross_check(self):
        x = random_spd(batch=3, size=3)
        y = random_spd(batch=3, size=3)
        log_x = matrix_log(x, eps=1e-10)
        log_y = matrix_log(y, eps=1e-10)
        log_euclidean_reference = (log_x - log_y).square().sum((-2, -1))
        self.assertTrue(
            torch.allclose(
                LogEuclidean(eps=1e-10).distance_sq(x, y),
                log_euclidean_reference,
                atol=1e-8,
                rtol=1e-7,
            )
        )

        # AIRM distance is the squared log generalized eigenvalue norm.
        generalized = torch.linalg.eigvals(torch.linalg.solve(x, y)).real
        airm_reference = torch.log(generalized).square().sum(-1)
        self.assertTrue(
            torch.allclose(
                AIRM(eps=1e-10).distance_sq(x, y),
                airm_reference,
                atol=1e-7,
                rtol=1e-6,
            )
        )

    def test_condition_number_and_near_zero_stability(self):
        values = torch.tensor([1e-12, 1.0, 5.0], dtype=torch.float64)
        x = torch.diag(values).unsqueeze(0)
        diagnostics = spd_diagnostics(x, eps=1e-14)
        self.assertTrue(bool(diagnostics["is_spd"].item()))
        self.assertAlmostEqual(condition_number(x, eps=1e-14).item(), 5e12, delta=5e6)
        tangent = AIRM(eps=1e-14).logmap(x, x * 1.01)
        self.assertTrue(torch.isfinite(tangent).all())

    def test_float32_roundtrip_remains_spd(self):
        raw = torch.randn(4, 3, 3, dtype=torch.float32)
        x = raw @ raw.transpose(-1, -2) + 1e-3 * torch.eye(3)
        for geometry in (LogEuclidean(), AIRM()):
            recovered = geometry.expmap(x, geometry.logmap(x, x * 1.1))
            self.assertTrue(torch.isfinite(recovered).all())
            self.assertTrue((torch.linalg.eigvalsh(recovered) > 0).all())

    def test_affine_invariant_distance_survives_congruence(self):
        x = random_spd(batch=3)
        y = random_spd(batch=3)
        transform = torch.tensor(
            [[1.5, 0.2, 0.0], [0.1, 0.8, 0.3], [0.0, 0.2, 1.2]],
            dtype=torch.float64,
        )
        congruence = lambda value: transform @ value @ transform.T
        metric = AIRM(eps=1e-10)
        self.assertTrue(torch.allclose(
            metric.distance_sq(x, y),
            metric.distance_sq(congruence(x), congruence(y)),
            atol=1e-7,
            rtol=1e-6,
        ))
        tangent = metric.logmap(x, y)
        transformed_tangent = metric.logmap(congruence(x), congruence(y))
        self.assertTrue(torch.allclose(
            transformed_tangent, congruence(tangent), atol=1e-7, rtol=1e-6,
        ))
        self.assertTrue(torch.allclose(
            metric.expmap(congruence(x), congruence(tangent)),
            congruence(metric.expmap(x, tangent)),
            atol=1e-7,
            rtol=1e-6,
        ))
        self.assertFalse(torch.allclose(
            LogEuclidean().distance_sq(x, y),
            LogEuclidean().distance_sq(congruence(x), congruence(y)),
            atol=1e-4,
            rtol=1e-4,
        ))

    def test_matrix_exp_backward_at_repeated_eigenvalues(self):
        zero = torch.zeros(2, 3, 3, dtype=torch.float64, requires_grad=True)
        output = matrix_exp(zero)
        output.square().sum().backward()
        self.assertTrue(torch.isfinite(zero.grad).all())


if __name__ == "__main__":
    unittest.main()
