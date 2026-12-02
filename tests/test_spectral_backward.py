import unittest

import torch

from spd_drifting.geometry import matrix_log, matrix_power, project_spd


class SpectralBackwardTests(unittest.TestCase):
    def test_identity_log_derivative_equals_symmetric_perturbation(self):
        x = torch.eye(3, dtype=torch.float64).requires_grad_()
        probe = torch.tensor([[2., 1., 3.], [1., -1., 2.], [3., 2., 0.]], dtype=torch.float64)
        (matrix_log(x) * probe).sum().backward()
        self.assertTrue(torch.allclose(x.grad, probe, atol=1e-10))

    def test_gradcheck_at_repeated_and_distinct_eigenvalues(self):
        for diagonal in ([1., 1., 1.], [0.2, 1., 4.]):
            x = torch.diag(torch.tensor(diagonal, dtype=torch.float64)).requires_grad_()
            for function in (matrix_log, lambda y: matrix_power(y, -0.5), project_spd):
                self.assertTrue(torch.autograd.gradcheck(function, (x,), atol=2e-5, rtol=2e-4))

    def test_floor_gradient_zero_for_clipped_spectrum(self):
        x = (torch.eye(3, dtype=torch.float64) * 1e-8).requires_grad_()
        matrix_log(x, eps=1e-6).sum().backward()
        self.assertTrue(torch.equal(x.grad, torch.zeros_like(x)))


if __name__ == "__main__":
    unittest.main()
