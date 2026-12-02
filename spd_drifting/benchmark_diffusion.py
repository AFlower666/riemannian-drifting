"""Internal DDPM in train-standardized, isometric symmetric log coordinates.

This is a controlled log-space baseline, not the official SPD-DDPM model.
The svec chart preserves the Frobenius inner product before standardization.
Sampling clips predicted clean standardized coordinates to +/-8 by default;
the clip is explicit and can be disabled for an unclipped ablation.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .geometry import matrix_exp, matrix_log, symmetrize


def svec(matrices: torch.Tensor) -> torch.Tensor:
    """Upper-triangle coordinates with sqrt(2)-weighted off-diagonals."""
    if matrices.ndim < 2 or matrices.shape[-1] != matrices.shape[-2]:
        raise ValueError("expected square matrices")
    size = matrices.shape[-1]
    rows, cols = torch.triu_indices(size, size, device=matrices.device)
    weights = torch.where(rows == cols, matrices.new_tensor(1.0), matrices.new_tensor(math.sqrt(2.0)))
    return symmetrize(matrices)[..., rows, cols] * weights


def smat(coordinates: torch.Tensor, matrix_size: int) -> torch.Tensor:
    """Inverse of svec, including arbitrary leading batch dimensions."""
    expected = matrix_size * (matrix_size + 1) // 2
    if coordinates.shape[-1] != expected:
        raise ValueError(f"expected {expected} symmetric coordinates")
    rows, cols = torch.triu_indices(matrix_size, matrix_size, device=coordinates.device)
    weights = torch.where(rows == cols, coordinates.new_tensor(1.0), coordinates.new_tensor(math.sqrt(2.0)))
    values = coordinates / weights
    result = coordinates.new_zeros(*coordinates.shape[:-1], matrix_size, matrix_size)
    result[..., rows, cols] = values
    result[..., cols, rows] = values
    return result


class BenchmarkLogDDPM(nn.Module):
    def __init__(
        self,
        matrix_size: int,
        train_matrices: torch.Tensor,
        hidden_dim: int = 128,
        diffusion_steps: int = 100,
        x0_clip: float | None = 8.0,
    ):
        super().__init__()
        if matrix_size < 1 or diffusion_steps < 2:
            raise ValueError("matrix_size >= 1 and diffusion_steps >= 2 required")
        if train_matrices.ndim != 3 or train_matrices.shape[1:] != (matrix_size, matrix_size):
            raise ValueError("train_matrices must have shape [count, matrix_size, matrix_size]")
        if train_matrices.shape[0] < 2 or not torch.isfinite(train_matrices).all():
            raise ValueError("at least two finite training matrices required")
        if not (torch.linalg.eigvalsh(symmetrize(train_matrices)) > 0).all():
            raise ValueError("training matrices must be strictly positive definite")
        if x0_clip is not None and x0_clip <= 0:
            raise ValueError("x0_clip must be positive or None")
        self.matrix_size = matrix_size
        self.coordinate_dim = matrix_size * (matrix_size + 1) // 2
        self.diffusion_steps = diffusion_steps
        self.x0_clip = x0_clip
        self.denoiser = nn.Sequential(
            nn.Linear(self.coordinate_dim + 3, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, self.coordinate_dim),
        ).to(train_matrices)
        with torch.no_grad():
            train_coords = svec(matrix_log(train_matrices, eps=torch.finfo(train_matrices.dtype).tiny))
            self.register_buffer("chart_mean", train_coords.mean(0).detach())
            self.register_buffer("chart_std", train_coords.std(0, unbiased=False).clamp_min(1e-4).detach())

        # Nichol-Dhariwal cosine schedule; calculate accurately before casting.
        times = torch.linspace(0, 1, diffusion_steps + 1, dtype=torch.float64)
        cumulative = torch.cos((times + 0.008) / 1.008 * math.pi / 2).square()
        cumulative = cumulative / cumulative[0]
        betas = (1 - cumulative[1:] / cumulative[:-1]).clamp(max=0.999)
        alphas = 1 - betas
        alpha_bars = torch.cumprod(alphas, 0)
        previous = torch.cat([torch.ones(1, dtype=alphas.dtype), alpha_bars[:-1]])
        posterior_variance = betas * (1 - previous) / (1 - alpha_bars)
        values = {
            "betas": betas,
            "alphas": alphas,
            "alpha_bars": alpha_bars,
            "posterior_variance": posterior_variance,
            "posterior_x0_coefficient": betas * previous.sqrt() / (1 - alpha_bars),
            "posterior_xt_coefficient": (1 - previous) * alphas.sqrt() / (1 - alpha_bars),
        }
        for name, value in values.items():
            self.register_buffer(name, value.to(train_matrices))

    def encode(self, matrices: torch.Tensor) -> torch.Tensor:
        """Return normalized svec(log(X)); cache this once for repeated training."""
        if matrices.shape[-2:] != (self.matrix_size, self.matrix_size):
            raise ValueError("incorrect matrix dimensions")
        chart = svec(matrix_log(matrices, eps=torch.finfo(matrices.dtype).tiny))
        return (chart - self.chart_mean) / self.chart_std

    def decode(self, coordinates: torch.Tensor) -> torch.Tensor:
        chart = coordinates * self.chart_std + self.chart_mean
        return matrix_exp(smat(chart, self.matrix_size))

    def predict_noise(self, noisy: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        scaled = t.to(noisy.dtype) / (self.diffusion_steps - 1)
        features = torch.stack([scaled, torch.sin(math.pi * scaled), torch.cos(math.pi * scaled)], -1)
        return self.denoiser(torch.cat([noisy, features], -1))

    def loss(self, matrices: torch.Tensor) -> torch.Tensor:
        return self.loss_coordinates(self.encode(matrices))

    def loss_coordinates(self, coordinates: torch.Tensor) -> torch.Tensor:
        """Epsilon-prediction MSE for previously encoded normalized coordinates."""
        if coordinates.ndim != 2 or coordinates.shape[1] != self.coordinate_dim:
            raise ValueError("expected [batch, coordinate_dim] normalized coordinates")
        times = torch.randint(self.diffusion_steps, (coordinates.shape[0],), device=coordinates.device)
        noise = torch.randn_like(coordinates)
        abar = self.alpha_bars[times].unsqueeze(-1)
        noisy = abar.sqrt() * coordinates + (1 - abar).sqrt() * noise
        return nn.functional.mse_loss(self.predict_noise(noisy, times), noise)

    @torch.no_grad()
    def sample_coordinates(self, count: int, generator: torch.Generator | None = None) -> torch.Tensor:
        """Sample normalized coordinates using ancestral posterior variance."""
        if count < 1:
            raise ValueError("count must be positive")
        random = lambda: torch.randn(
            count, self.coordinate_dim, device=self.chart_mean.device,
            dtype=self.chart_mean.dtype, generator=generator,
        )
        x = random()
        for step in reversed(range(self.diffusion_steps)):
            times = torch.full((count,), step, device=x.device, dtype=torch.long)
            abar = self.alpha_bars[step]
            epsilon = self.predict_noise(x, times)
            clean = (x - (1 - abar).sqrt() * epsilon) / abar.sqrt()
            if self.x0_clip is not None:
                clean = clean.clamp(-self.x0_clip, self.x0_clip)
            mean = self.posterior_x0_coefficient[step] * clean + self.posterior_xt_coefficient[step] * x
            x = mean if step == 0 else mean + self.posterior_variance[step].sqrt() * random()
        return x

    @torch.no_grad()
    def sample(self, count: int, generator: torch.Generator | None = None) -> torch.Tensor:
        return self.decode(self.sample_coordinates(count, generator=generator))
