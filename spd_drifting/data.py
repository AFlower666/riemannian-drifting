"""Synthetic Euclidean and SPD distributions for correctness experiments."""

from __future__ import annotations

import math

import torch

from .geometry import matrix_exp, symmetrize


def sample_ring_mixture(
    count: int, modes: int = 8, radius: float = 2.0, std: float = 0.08
) -> torch.Tensor:
    labels = torch.randint(modes, (count,))
    angles = 2 * math.pi * labels / modes
    centers = torch.stack([radius * angles.cos(), radius * angles.sin()], dim=1)
    return centers + std * torch.randn_like(centers)


def spd_mixture_log_means(matrix_size: int = 3) -> torch.Tensor:
    """Return the three symmetric log-domain component means."""
    if matrix_size < 2:
        raise ValueError("matrix_size must be at least 2")
    means = torch.zeros(3, matrix_size, matrix_size)
    means[0].diagonal().copy_(torch.linspace(-0.7, 0.7, matrix_size))
    means[1].diagonal().copy_(torch.linspace(0.7, -0.7, matrix_size))
    means[2].fill_diagonal_(0.25)
    means[2, 0, 1] = means[2, 1, 0] = 0.45
    return means


def sample_spd_mixture(
    count: int,
    matrix_size: int = 3,
    std: float = 0.12,
    return_labels: bool = False,
    generator: torch.Generator | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Mixture in the flat space of symmetric matrix logarithms."""
    if matrix_size < 2:
        raise ValueError("matrix_size must be at least 2")
    labels = torch.randint(3, (count,), generator=generator)
    means = spd_mixture_log_means(matrix_size)

    noise = torch.randn(count, matrix_size, matrix_size, generator=generator) * std
    log_matrices = means[labels] + symmetrize(noise)
    matrices = matrix_exp(log_matrices)
    return (matrices, labels) if return_labels else matrices
