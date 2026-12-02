"""Original cross-normalized drifting field and its manifold analogue."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

import torch

from .geometry import AIRM, LogEuclidean, condition_number, matrix_log, matrix_power, pairwise_distance, symmetrize

AffinityNormalization = Literal["row", "row_col"]


def _normalization_name(normalization: str) -> AffinityNormalization:
    aliases = {
        "row": "row",
        "row_only": "row",
        "row_col": "row_col",
        "row_column": "row_col",
        "both": "row_col",
    }
    try:
        return aliases[normalization]
    except KeyError as error:
        choices = "row or row_col"
        raise ValueError(f"affinity_normalization must be {choices}, got {normalization!r}") from error


def _temperatures(values: Iterable[float]) -> tuple[float, ...]:
    temperatures = tuple(float(value) for value in values)
    if not temperatures:
        raise ValueError("temperatures must contain at least one value")
    if any(value <= 0 for value in temperatures):
        raise ValueError("all temperatures must be strictly positive")
    return temperatures


def _affinities(
    dist_pos: torch.Tensor,
    dist_neg: torch.Tensor,
    temperature: float,
    mask_self: bool,
    normalization: AffinityNormalization = "row_col",
    kernel: Literal["laplace", "gaussian"] = "laplace",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute cross-normalized positive/negative affinities.

    Distances are concatenated before softmax (shared competition), then the
    positive and negative blocks are split again. ``row_col`` is the geometric
    mean of row-wise and column-wise softmaxes from the reference algorithm;
    ``row`` is the ablation that omits the column normalization.
    """
    normalization = _normalization_name(normalization)
    if mask_self and dist_neg.shape[0] == dist_neg.shape[1]:
        mask = torch.eye(dist_neg.shape[0], device=dist_neg.device, dtype=torch.bool)
        dist_neg = dist_neg.masked_fill(mask, torch.inf)

    distances = torch.cat([dist_pos, dist_neg], dim=1)
    if kernel == "laplace":
        logits = -distances / temperature
    elif kernel == "gaussian":
        logits = -distances.square() / (2 * temperature**2)
    else:
        raise ValueError("kernel must be 'laplace' or 'gaussian'")
    row = torch.softmax(logits, dim=1)
    if normalization == "row":
        affinity = row
    else:
        col = torch.softmax(logits, dim=0)
        # Do not clamp the product: a masked self-interaction must remain
        # exactly zero, including in float64 reference checks.
        affinity = torch.sqrt((row * col).clamp_min(0))
    return affinity[:, : dist_pos.shape[1]], affinity[:, dist_pos.shape[1] :]


def _cross_weights(
    affinity_pos: torch.Tensor, affinity_neg: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    weight_pos = affinity_pos * affinity_neg.sum(dim=1, keepdim=True)
    weight_neg = affinity_neg * affinity_pos.sum(dim=1, keepdim=True)
    return weight_pos, weight_neg


def euclidean_drift(
    generated: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor | None = None,
    temperatures: Iterable[float] = (0.02, 0.05, 0.2),
    normalize_each: bool = True,
    affinity_normalization: AffinityNormalization = "row_col",
    *,
    normalization: str | None = None,
    kernel: Literal["laplace", "gaussian"] = "laplace",
) -> torch.Tensor:
    if normalization is not None:
        affinity_normalization = normalization  # compatibility alias
    generated_negative = negative is None
    if negative is None:
        negative = generated
    base = generated.detach()
    pos = positive.detach()
    neg = negative.detach()
    temperatures = _temperatures(temperatures)
    affinity_normalization = _normalization_name(affinity_normalization)
    if pos.shape == neg.shape and torch.equal(pos, neg):
        return torch.zeros_like(base)
    dist_pos = torch.cdist(base, pos)
    dist_neg = torch.cdist(base, neg)
    scale = torch.cat([dist_pos, dist_neg], dim=1).mean().clamp_min(1e-6)
    dist_pos = dist_pos / scale
    dist_neg = dist_neg / scale
    total = torch.zeros_like(generated)

    for temperature in temperatures:
        affinity_pos, affinity_neg = _affinities(
            dist_pos,
            dist_neg,
            temperature,
            generated_negative,
            affinity_normalization,
            kernel,
        )
        weight_pos, weight_neg = _cross_weights(affinity_pos, affinity_neg)
        drift = weight_pos @ pos - weight_neg @ neg
        if normalize_each:
            drift = drift / drift.square().mean().clamp_min(1e-12).sqrt()
        total = total + drift
    return total


def manifold_drift(
    generated: torch.Tensor,
    positive: torch.Tensor,
    geometry,
    negative: torch.Tensor | None = None,
    temperatures: Iterable[float] = (0.2, 0.5, 1.0),
    normalize_each: bool = True,
    affinity_normalization: AffinityNormalization = "row_col",
    kernel: Literal["laplace", "gaussian"] = "laplace",
    *,
    normalization: str | None = None,
) -> torch.Tensor:
    """Sum normalized multi-temperature tangent fields at ``generated``.

    All matrices used to form each tangent vector are detached, while the
    caller remains responsible for the stop-gradient exponential-map target.
    This mirrors the paper's field/target separation and keeps gradients on
    the generator through the loss distance only.
    """
    if normalization is not None:
        affinity_normalization = normalization  # compatibility alias
    generated_negative = negative is None
    if negative is None:
        negative = generated
    base = generated.detach()
    pos = positive.detach()
    neg = negative.detach()
    temperatures = _temperatures(temperatures)
    affinity_normalization = _normalization_name(affinity_normalization)
    if pos.shape == neg.shape and torch.equal(pos, neg):
        return torch.zeros_like(base)
    if isinstance(geometry, LogEuclidean):
        # The log map is a global Euclidean coordinate chart.  Cache its
        # matrix logarithms instead of doing an eigendecomposition per pair.
        base_log = matrix_log(base, geometry.eps)
        pos_log = matrix_log(pos, geometry.eps)
        neg_log = matrix_log(neg, geometry.eps)
        dist_pos = torch.cdist(base_log.flatten(1), pos_log.flatten(1))
        dist_neg = torch.cdist(base_log.flatten(1), neg_log.flatten(1))
    elif isinstance(geometry, AIRM):
        # Each pair's logarithm is needed for both its distance and direction.
        # Cache it once across temperatures and avoid repeated base powers.
        sqrt = matrix_power(base, 0.5, geometry.eps)
        invsqrt = matrix_power(base, -0.5, geometry.eps)
        pos_centered_log = matrix_log(invsqrt[:, None] @ pos[None] @ invsqrt[:, None], geometry.eps)
        neg_centered_log = matrix_log(invsqrt[:, None] @ neg[None] @ invsqrt[:, None], geometry.eps)
        dist_pos = pos_centered_log.square().sum((-2, -1)).sqrt()
        dist_neg = neg_centered_log.square().sum((-2, -1)).sqrt()
        log_pos = symmetrize(sqrt[:, None] @ pos_centered_log @ sqrt[:, None])
        log_neg = symmetrize(sqrt[:, None] @ neg_centered_log @ sqrt[:, None])
    else:
        dist_pos = pairwise_distance(geometry, base, pos)
        dist_neg = pairwise_distance(geometry, base, neg)
    scale = torch.cat([dist_pos, dist_neg], dim=1).mean().clamp_min(1e-6)
    dist_pos = dist_pos / scale
    dist_neg = dist_neg / scale
    total = torch.zeros_like(base)

    for temperature in temperatures:
        affinity_pos, affinity_neg = _affinities(
            dist_pos,
            dist_neg,
            temperature,
            generated_negative,
            affinity_normalization,
            kernel,
        )
        weight_pos, weight_neg = _cross_weights(affinity_pos, affinity_neg)

        if isinstance(geometry, LogEuclidean):
            log_pos = pos_log[None] - base_log[:, None]
            log_neg = neg_log[None] - base_log[:, None]
        elif not isinstance(geometry, AIRM):
            log_pos = geometry.logmap(base[:, None], pos[None])
            log_neg = geometry.logmap(base[:, None], neg[None])
        drift = torch.einsum("ij,ijab->iab", weight_pos, log_pos)
        drift = drift - torch.einsum("ij,ijab->iab", weight_neg, log_neg)
        if normalize_each:
            if isinstance(geometry, AIRM):
                centered = invsqrt @ drift @ invsqrt
                norm = centered.square().sum((-2, -1)).mean().clamp_min(1e-12).sqrt()
            else:
                norm = geometry.tangent_norm_sq(base, drift).mean().clamp_min(1e-12).sqrt()
            drift = drift / norm
        total = total + drift
    return total


def euclidean_drifting_loss(
    generated: torch.Tensor,
    positive: torch.Tensor,
    temperatures: Iterable[float] = (0.02, 0.05, 0.2),
    affinity_normalization: AffinityNormalization = "row_col",
    *,
    normalization: str | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    if normalization is not None:
        affinity_normalization = normalization
    drift = euclidean_drift(
        generated,
        positive,
        temperatures=temperatures,
        affinity_normalization=affinity_normalization,
    )
    target = (generated.detach() + drift).detach()
    loss = (generated - target).square().mean()
    return loss, {"drift_rms": drift.square().mean().sqrt().item()}


def manifold_drifting_loss(
    generated: torch.Tensor,
    positive: torch.Tensor,
    geometry,
    step_size: float = 0.1,
    temperatures: Iterable[float] = (0.2, 0.5, 1.0),
    affinity_normalization: AffinityNormalization = "row_col",
    kernel: Literal["laplace", "gaussian"] = "laplace",
    normalize_each: bool = True,
    *,
    normalization: str | None = None,
    max_target_distance: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    if normalization is not None:
        affinity_normalization = normalization
    if step_size <= 0:
        raise ValueError("step_size must be strictly positive")
    drift = manifold_drift(
        generated,
        positive,
        geometry,
        temperatures=temperatures,
        affinity_normalization=affinity_normalization,
        kernel=kernel,
        normalize_each=normalize_each,
    )
    displacement = step_size * drift
    clipped_fraction = 0.0
    if max_target_distance is not None:
        if max_target_distance <= 0:
            raise ValueError("max_target_distance must be positive")
        lengths = geometry.tangent_norm_sq(generated.detach(), displacement).clamp_min(0).sqrt()
        factors = (max_target_distance / lengths.clamp_min(1e-12)).clamp_max(1)
        displacement = displacement * factors[..., None, None]
        clipped_fraction = float((factors < 1).double().mean())
    target = geometry.expmap(generated.detach(), displacement).detach()
    loss = geometry.distance_sq(generated, target).mean()
    return loss, {
        "drift_rms": drift.square().mean().sqrt().item(),
        "min_eigenvalue": torch.linalg.eigvalsh(generated.detach()).min().item(),
        "condition_number": condition_number(generated.detach()).max().item(),
        "target_clipped_fraction": clipped_fraction,
    }


def feature_drifting_loss(
    generated: torch.Tensor,
    positive: torch.Tensor,
    feature_encoder,
    temperatures: Iterable[float] = (0.02, 0.05, 0.2),
    affinity_normalization: AffinityNormalization = "row_col",
    *,
    normalization: str | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Original feature-space objective using an SPDNet-style encoder."""
    if normalization is not None:
        affinity_normalization = normalization
    generated_features = feature_encoder(generated)
    with torch.no_grad():
        positive_features = feature_encoder(positive)
    loss, info = euclidean_drifting_loss(
        generated_features,
        positive_features,
        temperatures=temperatures,
        affinity_normalization=affinity_normalization,
    )
    info["min_eigenvalue"] = torch.linalg.eigvalsh(generated.detach()).min().item()
    info["condition_number"] = condition_number(generated.detach()).max().item()
    return loss, info
