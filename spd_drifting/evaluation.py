"""Fixed-reference diagnostics for synthetic SPD generation."""

from __future__ import annotations

import math

import torch

from .data import spd_mixture_log_means
from .geometry import matrix_log


@torch.no_grad()
def empirical_spd_metrics(
    generated: torch.Tensor,
    reference: torch.Tensor,
    *,
    mode_centers: torch.Tensor | None = None,
    mode_radii: torch.Tensor | None = None,
    reference_weights: torch.Tensor | None = None,
) -> dict[str, float]:
    """Held-out log-chart diagnostics; optional modes are fitted on training data only."""
    if generated.shape != reference.shape or generated.ndim != 3:
        raise ValueError("generated and reference must have equal [N, n, n] shapes")
    count = generated.shape[0]
    log_generated = matrix_log(generated).flatten(1)
    log_reference = matrix_log(reference).flatten(1)
    xx = torch.cdist(log_generated, log_generated).square()
    yy = torch.cdist(log_reference, log_reference).square()
    xy = torch.cdist(log_generated, log_reference).square()
    off_diagonal = yy[~torch.eye(count, dtype=torch.bool, device=yy.device)]
    bandwidth_sq = off_diagonal.median().clamp_min(1e-6)
    mmd_sq = (
        torch.exp(-xx / (2 * bandwidth_sq)).mean()
        + torch.exp(-yy / (2 * bandwidth_sq)).mean()
        - 2 * torch.exp(-xy / (2 * bandwidth_sq)).mean()
    ).clamp_min(0)
    eigenvalues = torch.linalg.eigvalsh(generated)
    metrics = {
        "log_mmd_sq": float(mmd_sq),
        "log_mean_error": float((log_generated.mean(0) - log_reference.mean(0)).norm()),
        "log_chamfer": float(0.5 * (xy.min(0).values.sqrt().mean() + xy.min(1).values.sqrt().mean())),
        "min_eigenvalue": float(eigenvalues.min()),
        "max_condition_number": float((eigenvalues[:, -1] / eigenvalues[:, 0]).max()),
        "spd_validity": float((eigenvalues[:, 0] > 0).float().mean()),
    }
    if mode_centers is not None:
        if mode_radii is None or reference_weights is None:
            raise ValueError("mode_radii and reference_weights are required with mode_centers")
        distances = torch.cdist(log_generated, mode_centers.to(log_generated))
        assignments = distances.argmin(dim=1)
        modes = mode_centers.shape[0]
        counts = torch.bincount(assignments, minlength=modes)
        fractions = counts.to(log_generated.dtype) / count
        radii = mode_radii.to(log_generated)
        covered = [
            int(((assignments == mode) & (distances[:, mode] <= radii[mode])).sum())
            >= max(2, math.ceil(0.02 * count))
            for mode in range(modes)
        ]
        metrics["mode_coverage"] = sum(covered) / modes
        metrics["mode_mass_l1"] = float((fractions - reference_weights.to(fractions)).abs().sum())
    return metrics


@torch.no_grad()
def synthetic_spd_metrics(
    generated: torch.Tensor,
    reference: torch.Tensor,
    *,
    mixture_std: float = 0.12,
) -> dict[str, float]:
    """Measure distribution matching in the Log-Euclidean coordinate chart.

    The Gaussian kernel used for MMD is positive definite in this chart.  Its
    bandwidth is determined only from the held-out reference set and does not
    change during training.
    """
    if generated.shape != reference.shape or generated.ndim != 3:
        raise ValueError("generated and reference must have equal [N, n, n] shapes")
    count, size, _ = generated.shape
    log_generated = matrix_log(generated).flatten(1)
    log_reference = matrix_log(reference).flatten(1)
    centers = spd_mixture_log_means(size).to(generated).flatten(1)
    center_distances = torch.cdist(log_generated, centers)
    assignments = center_distances.argmin(dim=1)
    counts = torch.bincount(assignments, minlength=3)
    fractions = counts.to(generated.dtype) / count
    radius = 3 * mixture_std * math.sqrt(size * (size + 1) / 2)
    covered = [
        int(((assignments == mode) & (center_distances[:, mode] <= radius)).sum())
        >= max(2, math.ceil(0.02 * count))
        for mode in range(3)
    ]

    xx = torch.cdist(log_generated, log_generated).square()
    yy = torch.cdist(log_reference, log_reference).square()
    xy = torch.cdist(log_generated, log_reference).square()
    off_diagonal = yy[~torch.eye(count, dtype=torch.bool, device=yy.device)]
    bandwidth_sq = off_diagonal.median().clamp_min(1e-6)
    mmd_sq = (
        torch.exp(-xx / (2 * bandwidth_sq)).mean()
        + torch.exp(-yy / (2 * bandwidth_sq)).mean()
        - 2 * torch.exp(-xy / (2 * bandwidth_sq)).mean()
    ).clamp_min(0)
    eigenvalues = torch.linalg.eigvalsh(generated)
    return {
        "log_mmd_sq": float(mmd_sq),
        "log_mean_error": float((log_generated.mean(0) - log_reference.mean(0)).norm()),
        "log_chamfer": float(0.5 * (xy.min(0).values.sqrt().mean() + xy.min(1).values.sqrt().mean())),
        "mode_coverage": sum(covered) / 3,
        "mode_mass_l1": float((fractions - 1 / 3).abs().sum()),
        "min_eigenvalue": float(eigenvalues.min()),
        "max_condition_number": float((eigenvalues[:, -1] / eigenvalues[:, 0]).max()),
        "spd_validity": float((eigenvalues[:, 0] > 0).float().mean()),
    }
