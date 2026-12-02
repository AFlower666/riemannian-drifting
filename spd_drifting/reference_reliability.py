"""Exploratory cross-fitted reference reliability, shared across geometries.

This does not correct the minibatch bias of the input field or guarantee a
variance reduction. Four i.i.d. field replicates at the SAME fixed queries
are required for the conditional mean-direction identity in the research note.
"""
from __future__ import annotations

from collections.abc import Callable
import torch


def crossfit_reliability(
    fields: torch.Tensor,
    inner_product: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """fields has shape [4, B, ...]; inner_product returns shape [B].

    For SPD LE coordinates, use Frobenius products (the default). For AIRM
    tangent matrices at fixed X, supply tr(X^-1 U X^-1 V) via stable whitening.
    Gates and reference fields should be detached when constructing targets.
    """
    if fields.ndim < 3 or fields.shape[0] != 4 or fields.shape[1] == 0:
        raise ValueError("four nonempty field replicates [4,B,...] required")
    if not fields.is_floating_point() or not bool(torch.isfinite(fields).all()):
        raise ValueError("finite floating-point fields required")
    if inner_product is None:
        def inner_product(a, b):
            return (a * b).flatten(1).sum(1)

    def gate(a, b):
        # E<a,b> = ||E a||^2 and E||a-b||^2/4 = tr(Cov(a))/2.
        # The latter is the noise energy of a two-replicate mean.
        signal = inner_product(a, b).clamp_min(0)
        noise = (inner_product(a - b, a - b) / 4).clamp_min(0)
        denominator = signal + noise
        weight = signal / denominator.clamp_min(torch.finfo(fields.dtype).tiny)
        return weight.clamp(0, 1), signal, noise

    a, b, c, d = fields.unbind(0)
    gate_a, signal_a, noise_a = gate(a, b)
    gate_b, signal_b, noise_b = gate(c, d)
    shape = (fields.shape[1],) + (1,) * (a.ndim - 1)
    # Each gate is independent of the field mean it multiplies, conditional
    # on the fixed query batch and model. Both halves contribute to the update.
    value = .25 * (gate_a.reshape(shape) * (c + d)
                   + gate_b.reshape(shape) * (a + b))
    return value, {
        "gate": .5 * (gate_a + gate_b),
        "gate_a": gate_a, "gate_b": gate_b,
        "signal": .5 * (signal_a + signal_b),
        "noise_pair_mean": .5 * (noise_a + noise_b),
    }


def airm_tangent_inner_product(base: torch.Tensor):
    """Cache the fixed-base metric for four tangent-matrix replicates.

    This is for AIRM tangent matrices, not the current global LE coordinates.
    A global LE coordinate field should use the default Frobenius product.
    """
    from .geometry import matrix_power
    inverse_sqrt = matrix_power(base.detach(), -.5, eps=1e-12)

    def inner(a, b):
        white_a = inverse_sqrt @ a @ inverse_sqrt
        white_b = inverse_sqrt @ b @ inverse_sqrt
        return (white_a * white_b).sum((-2, -1))

    return inner
