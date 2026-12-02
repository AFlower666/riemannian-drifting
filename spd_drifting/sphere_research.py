"""Sphere extension of the existing drifting code; research, not SOTA claims.

The inherited affinity field, sphere geometry, and residual generator are
baseline components. Cross-fitted reference reliability is the experimental
addition. Historical SPD implementations are not changed.
"""
from __future__ import annotations

import math
import torch
from torch import nn

from .drift import euclidean_drift, _affinities, _cross_weights
from .independent_reference_drift import reference_count_factor
from .reference_reliability import crossfit_reliability


def unit_vector(value: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    norm = value.norm(dim=-1, keepdim=True)
    fallback = torch.zeros_like(value)
    fallback[..., 0] = 1
    return torch.where(norm > eps, value / norm.clamp_min(eps), fallback)


def tangent_projection(base, vector):
    return vector - (base * vector).sum(-1, keepdim=True) * base


def sphere_exp(base, vector):
    vector = tangent_projection(base, vector)
    length = vector.norm(dim=-1, keepdim=True)
    result = length.cos() * base + torch.sinc(length / math.pi) * vector
    return unit_vector(result)


def sphere_log(base, point):
    dot = (base * point).sum(-1, keepdim=True).clamp(-1, 1)
    tangent = point - dot * base
    sine = tangent.norm(dim=-1, keepdim=True)
    if bool(((sine < 1e-10) & (dot < 0)).any()):
        raise ValueError("sphere Log is not unique at antipodal pairs")
    angle = torch.atan2(sine, dot)
    return torch.where(sine > 1e-7, angle / sine.clamp_min(1e-12),
                       torch.ones_like(sine)) * tangent


def latitude_longitude_to_unit(coordinates):
    radians = coordinates * math.pi / 180
    lat, lon = radians.unbind(-1)
    return torch.stack((lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()), -1)


class SphereGenerator(nn.Module):
    """A common baseline architecture with a uniform-sphere initialization."""
    def __init__(self, noise_dim=8, hidden_dim=64, condition_dim=0):
        super().__init__()
        if noise_dim < 3:
            raise ValueError("at least three noise coordinates required")
        self.noise_dim, self.condition_dim = noise_dim, condition_dim
        self.net = nn.Sequential(
            nn.Linear(noise_dim + condition_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 3))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, noise, condition=None):
        if self.condition_dim:
            if condition is None or condition.shape != (len(noise), self.condition_dim):
                raise ValueError("matching condition vectors required")
            value = torch.cat((noise, condition), -1)
        else:
            if condition is not None:
                raise ValueError("unconditional generator received conditions")
            value = noise
        return unit_vector(noise[:, :3] + self.net(value))


@torch.no_grad()
def sphere_field(query, positive, negative, temperatures=(.1,), geometry="smooth"):
    """Inherited cross-normalized field, no RMS normalization.

    smooth: project the existing Euclidean chordal field to T_x S². For a
    Gaussian chordal kernel these directions are proportional to intrinsic
    kernel gradients. This geometry choice is not claimed as new.
    log: use geodesic affinities and exact sphere Log directions; cut locus
    raises rather than silently inventing a unique antipodal logarithm.
    """
    if geometry == "smooth":
        raw = euclidean_drift(query, positive, negative=negative,
                              temperatures=temperatures, normalize_each=False)
        result = tangent_projection(query, raw)
    elif geometry == "log":
        log_pos = sphere_log(query[:, None], positive[None])
        log_neg = sphere_log(query[:, None], negative[None])
        dp, dn = log_pos.norm(dim=-1), log_neg.norm(dim=-1)
        scale = torch.cat((dp, dn), 1).mean().clamp_min(1e-6)
        result = torch.zeros_like(query)
        for temperature in temperatures:
            ap, an = _affinities(dp / scale, dn / scale, temperature, False)
            wp, wn = _cross_weights(ap, an)
            result += torch.einsum("ij,ijk->ik", wp, log_pos)
            result -= torch.einsum("ij,ijk->ik", wn, log_neg)
    else:
        raise ValueError("geometry must be smooth or log")
    # Exactly inherit the count-balance convention. It is only a common
    # deterministic scale, not a universal finite-batch bias correction.
    return reference_count_factor(len(query), len(positive), len(negative)) * result


@torch.no_grad()
def make_sphere_target(query, positive, negative, method="crossfit", *,
                       temperature=.1, eta=1., radius=.25):
    if not 0 < radius < math.pi or eta <= 0:
        raise ValueError("eta>0 and 0<radius<pi required")
    if positive.shape[0] != 4 or negative.shape[0] != 4:
        raise ValueError("four independently sampled positive/negative banks required")
    gate = torch.ones(len(query), dtype=query.dtype, device=query.device)
    extra = {}
    if method in ("pooled", "log_pooled"):
        field = sphere_field(query, positive.flatten(0, 1), negative.flatten(0, 1),
                             (temperature,), "log" if method == "log_pooled" else "smooth")
    else:
        fields = torch.stack([sphere_field(query, p, n, (temperature,))
                              for p, n in zip(positive, negative)])
        if method == "crossfit":
            field, extra = crossfit_reliability(fields)
            gate = extra["gate"]
        elif method == "split_mean":
            field = fields.mean(0)
        elif method in ("quarter_step", "half_step", "three_quarter_step"):
            scale = {"quarter_step": .25, "half_step": .5, "three_quarter_step": .75}[method]
            field = scale * fields.mean(0)
        else:
            raise ValueError("unknown sphere research method")
    displacement = eta * field
    length = displacement.norm(dim=-1)
    factors = (radius / length.clamp_min(1e-12)).clamp_max(1)
    target = sphere_exp(query, displacement * factors[:, None])
    diagnostics = {
        "gate_mean": float(gate.mean()),
        "gate_zero_fraction": float((gate == 0).float().mean()),
        "target_step_mean": float((length * factors).mean()),
        "target_clipped_fraction": float((factors < 1).float().mean()),
        "tangency_max": float((field * query).sum(-1).abs().max()),
    }
    if extra:
        diagnostics["estimated_signal_mean"] = float(extra["signal"].mean())
        diagnostics["estimated_noise_mean"] = float(extra["noise_pair_mean"].mean())
    return target, diagnostics


def frozen_sphere_loss(prediction, target):
    # Squared chordal regression has a finite derivative at identical points;
    # it agrees to second order with squared geodesic loss near the target.
    return .5 * (prediction - target.detach()).square().sum(-1).mean()
