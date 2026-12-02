"""Differentiable SPD matrix functions and geometries."""

from __future__ import annotations

from dataclasses import dataclass

import torch


def symmetrize(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (x + x.transpose(-1, -2))


def _validate_square_matrix(x: torch.Tensor) -> None:
    if x.ndim < 2 or x.shape[-1] != x.shape[-2]:
        raise ValueError("expected a tensor of square matrices")
    if not x.is_floating_point():
        raise TypeError("matrix functions require a floating-point tensor")


def _eigh(x: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_square_matrix(x)
    if eps <= 0:
        raise ValueError("eps must be strictly positive")
    values, vectors = torch.linalg.eigh(symmetrize(x))
    return values.clamp_min(eps), vectors


def matrix_function(x: torch.Tensor, fn, eps: float = 1e-6) -> torch.Tensor:
    values, vectors = _eigh(x, eps)
    transformed = fn(values)
    return symmetrize(vectors @ torch.diag_embed(transformed) @ vectors.transpose(-1, -2))


class _StableSpectral(torch.autograd.Function):
    """First-order spectral derivative via divided differences.

    Differentiating eigenvectors separately introduces 1/(lambda_i-lambda_j)
    singularities even when the matrix function is smooth.  The Loewner
    derivative has a finite limit at repeated eigenvalues.  This also applies
    the derivative of the eigenvalue floor used by the forward pass.
    """

    @staticmethod
    def forward(ctx, x, eps, kind, power):
        _validate_square_matrix(x)
        if eps <= 0:
            raise ValueError("eps must be strictly positive")
        raw_values, vectors = torch.linalg.eigh(symmetrize(x))
        values = raw_values.clamp_min(eps)
        if kind == "log":
            transformed = values.log()
        elif kind == "power":
            transformed = values.pow(power)
        else:
            transformed = values
        ctx.save_for_backward(raw_values, values, transformed, vectors)
        ctx.eps, ctx.kind, ctx.power = eps, kind, power
        return symmetrize(vectors @ torch.diag_embed(transformed) @ vectors.transpose(-1, -2))

    @staticmethod
    def backward(ctx, grad_output):
        raw_values, values, transformed, vectors = ctx.saved_tensors
        active = raw_values > ctx.eps
        gaps = raw_values.unsqueeze(-1) - raw_values.unsqueeze(-2)
        differences = transformed.unsqueeze(-1) - transformed.unsqueeze(-2)
        midpoint = 0.5 * (values.unsqueeze(-1) + values.unsqueeze(-2))
        if ctx.kind == "log":
            limit = midpoint.reciprocal()
        elif ctx.kind == "power":
            limit = ctx.power * midpoint.pow(ctx.power - 1)
        else:
            limit = torch.ones_like(midpoint)
        both_active = active.unsqueeze(-1) & active.unsqueeze(-2)
        both_clipped = ~active.unsqueeze(-1) & ~active.unsqueeze(-2)
        threshold = torch.finfo(values.dtype).eps ** 0.5 * midpoint.clamp_min(ctx.eps)
        close = gaps.abs() <= threshold
        safe_gaps = torch.where(gaps == 0, torch.ones_like(gaps), gaps)
        loewner = differences / safe_gaps
        loewner = torch.where(close & both_active, limit, loewner)
        loewner = torch.where(both_clipped, torch.zeros_like(loewner), loewner)
        rotated = vectors.transpose(-1, -2) @ symmetrize(grad_output) @ vectors
        grad = vectors @ (loewner * rotated) @ vectors.transpose(-1, -2)
        return symmetrize(grad), None, None, None


def matrix_log(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return _StableSpectral.apply(x, eps, "log", 0.0)


def matrix_exp(x: torch.Tensor) -> torch.Tensor:
    _validate_square_matrix(x)
    # Unlike an eigendecomposition, matrix_exp has a well-defined backward pass
    # when the symmetric input has repeated eigenvalues (for example at zero).
    return symmetrize(torch.linalg.matrix_exp(symmetrize(x)))


def matrix_power(x: torch.Tensor, power: float, eps: float = 1e-6) -> torch.Tensor:
    return _StableSpectral.apply(x, eps, "power", power)


def project_spd(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return _StableSpectral.apply(x, eps, "identity", 1.0)


def frobenius_sq(x: torch.Tensor) -> torch.Tensor:
    return x.square().sum(dim=(-2, -1))


def condition_number(x: torch.Tensor, eps: float | None = None) -> torch.Tensor:
    """Spectral condition number for a batch of symmetric matrices.

    The unclamped smallest eigenvalue is deliberately retained in the
    numerator/denominator decision: non-SPD inputs therefore report infinity
    instead of appearing well-conditioned after projection.
    """
    _validate_square_matrix(x)
    if eps is not None and eps <= 0:
        raise ValueError("eps must be strictly positive")
    values = torch.linalg.eigvalsh(symmetrize(x))
    minimum = values[..., 0]
    maximum = values[..., -1]
    floor = torch.finfo(x.dtype).tiny if eps is None else eps
    finite = maximum / minimum.clamp_min(floor)
    return torch.where(minimum > 0, finite, torch.full_like(finite, torch.inf))


def spd_diagnostics(
    x: torch.Tensor, eps: float | None = None
) -> dict[str, torch.Tensor]:
    """Return per-matrix eigenvalue and conditioning diagnostics."""
    _validate_square_matrix(x)
    values = torch.linalg.eigvalsh(symmetrize(x))
    return {
        "min_eigenvalue": values[..., 0],
        "max_eigenvalue": values[..., -1],
        "condition_number": condition_number(x, eps),
        "is_spd": values[..., 0] > 0,
    }


@dataclass(frozen=True)
class LogEuclidean:
    eps: float = 1e-6

    def logmap(self, base: torch.Tensor, point: torch.Tensor) -> torch.Tensor:
        return matrix_log(point, self.eps) - matrix_log(base, self.eps)

    def expmap(self, base: torch.Tensor, tangent: torch.Tensor) -> torch.Tensor:
        return matrix_exp(matrix_log(base, self.eps) + symmetrize(tangent))

    def distance_sq(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return frobenius_sq(matrix_log(x, self.eps) - matrix_log(y, self.eps))

    def tangent_norm_sq(self, base: torch.Tensor, tangent: torch.Tensor) -> torch.Tensor:
        del base
        return frobenius_sq(tangent)


@dataclass(frozen=True)
class AIRM:
    eps: float = 1e-6

    def logmap(self, base: torch.Tensor, point: torch.Tensor) -> torch.Tensor:
        sqrt = matrix_power(base, 0.5, self.eps)
        invsqrt = matrix_power(base, -0.5, self.eps)
        centered = invsqrt @ point @ invsqrt
        return symmetrize(sqrt @ matrix_log(centered, self.eps) @ sqrt)

    def expmap(self, base: torch.Tensor, tangent: torch.Tensor) -> torch.Tensor:
        sqrt = matrix_power(base, 0.5, self.eps)
        invsqrt = matrix_power(base, -0.5, self.eps)
        centered = invsqrt @ symmetrize(tangent) @ invsqrt
        return project_spd(sqrt @ matrix_exp(centered) @ sqrt, self.eps)

    def distance_sq(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        invsqrt = matrix_power(x, -0.5, self.eps)
        centered = invsqrt @ y @ invsqrt
        return frobenius_sq(matrix_log(centered, self.eps))

    def tangent_norm_sq(self, base: torch.Tensor, tangent: torch.Tensor) -> torch.Tensor:
        # ||X^{-1/2} V X^{-1/2}||_F^2 is algebraically equivalent to
        # tr(X^{-1} V X^{-1} V), but is non-negative by construction and is
        # noticeably more stable for ill-conditioned X.
        invsqrt = matrix_power(base, -0.5, self.eps)
        centered = symmetrize(invsqrt @ symmetrize(tangent) @ invsqrt)
        return frobenius_sq(centered)


def pairwise_distance(geometry, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Pairwise distances for batches shaped `[n,d,d]` and `[m,d,d]`."""
    x_pairs = x[:, None, :, :]
    y_pairs = y[None, :, :, :]
    return geometry.distance_sq(x_pairs, y_pairs).clamp_min(0).sqrt()
