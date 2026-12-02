"""Small generators and SPDNet-style layers for controlled experiments."""

from __future__ import annotations

import torch
from torch import nn

from .geometry import matrix_exp, matrix_log, project_spd, symmetrize


def _fill_lower(values: torch.Tensor, size: int) -> torch.Tensor:
    result = values.new_zeros(values.shape[0], size, size)
    indices = torch.tril_indices(size, size, device=values.device)
    result[:, indices[0], indices[1]] = values
    return result


class MLPGenerator(nn.Module):
    def __init__(self, noise_dim: int = 8, output_dim: int = 2, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(noise_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        return self.net(noise)


class CholeskyGenerator(nn.Module):
    """One-step noise-to-SPD generator with an optional condition.

    ``condition_dim`` accepts a continuous condition vector.  Set
    ``num_classes`` to use an integer categorical condition instead.  In
    either case ``forward`` has the reserved ``f(noise, y)`` interface while
    preserving the original unconditional ``f(noise)`` call.
    """

    def __init__(
        self,
        noise_dim: int = 16,
        matrix_size: int = 3,
        hidden_dim: int = 128,
        condition_dim: int = 0,
        num_classes: int | None = None,
        condition_embedding_dim: int = 8,
    ):
        super().__init__()
        if condition_dim and num_classes is not None:
            raise ValueError("use either condition_dim or num_classes, not both")
        self.matrix_size = matrix_size
        self.noise_dim = noise_dim
        self.condition_dim = condition_dim
        self.num_classes = num_classes
        self.condition_embedding = (
            nn.Embedding(num_classes, condition_embedding_dim)
            if num_classes is not None
            else None
        )
        net_input_dim = noise_dim + (condition_embedding_dim if num_classes is not None else condition_dim)
        output_dim = matrix_size * (matrix_size + 1) // 2
        self.net = nn.Sequential(
            nn.Linear(net_input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, noise: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        if self.condition_embedding is not None:
            if y is None:
                raise ValueError("categorical conditional generator requires y")
            condition = self.condition_embedding(y.long().reshape(-1))
        elif self.condition_dim:
            if y is None:
                raise ValueError("conditional generator requires y")
            if y.ndim == 1:
                y = y.unsqueeze(-1)
            condition = y.to(dtype=noise.dtype, device=noise.device)
            if condition.shape[0] != noise.shape[0] or condition.shape[1] != self.condition_dim:
                raise ValueError(f"expected y with shape [batch, {self.condition_dim}]")
        else:
            condition = None
        model_input = noise if condition is None else torch.cat([noise, condition], dim=-1)
        raw = _fill_lower(self.net(model_input), self.matrix_size)
        diagonal = torch.diagonal(raw, dim1=-2, dim2=-1)
        positive_diagonal = torch.nn.functional.softplus(diagonal) + 1e-3
        raw = raw - torch.diag_embed(diagonal) + torch.diag_embed(positive_diagonal)
        eye = torch.eye(self.matrix_size, device=noise.device, dtype=noise.dtype)
        return symmetrize(raw @ raw.transpose(-1, -2) + 1e-5 * eye)


class MatrixExponentialGenerator(nn.Module):
    """One-step noise-to-SPD generator in global logarithmic coordinates."""

    def __init__(self, noise_dim: int = 16, matrix_size: int = 3, hidden_dim: int = 128):
        super().__init__()
        self.noise_dim = noise_dim
        self.matrix_size = matrix_size
        self.net = nn.Sequential(
            nn.Linear(noise_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, matrix_size * matrix_size),
        )

    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        raw = self.net(noise).reshape(-1, self.matrix_size, self.matrix_size)
        return matrix_exp(symmetrize(raw))


class ConditionalCholeskyGenerator(CholeskyGenerator):
    """Named convenience wrapper for the future taxi conditional experiment."""

    def __init__(self, noise_dim: int = 16, matrix_size: int = 3, hidden_dim: int = 128, condition_dim: int = 1):
        super().__init__(
            noise_dim=noise_dim,
            matrix_size=matrix_size,
            hidden_dim=hidden_dim,
            condition_dim=condition_dim,
        )


class BiMap(nn.Module):
    """SPDNet bilinear mapping `X -> W^T X W`."""

    def __init__(self, input_size: int, output_size: int):
        super().__init__()
        if output_size > input_size:
            raise ValueError("BiMap currently supports output_size <= input_size")
        self.weight = nn.Parameter(torch.empty(input_size, output_size))
        nn.init.orthogonal_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # QR keeps the columns on the Stiefel manifold without a custom optimizer.
        weight, _ = torch.linalg.qr(self.weight, mode="reduced")
        return symmetrize(weight.transpose(0, 1) @ x @ weight)


class ReEig(nn.Module):
    def __init__(self, eps: float = 1e-4):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return project_spd(x, self.eps)


class SPDNetEncoder(nn.Module):
    """Two-layer SPDNet feature encoder: BiMap-ReEig-BiMap-ReEig-LogEig.

    ``hidden_size`` controls the intermediate SPD dimension and
    ``feature_size`` the final dimension.  The old ``bimap`` and ``reeig``
    attributes remain aliases to the second layer for backwards compatibility.
    """

    def __init__(
        self,
        input_size: int,
        feature_size: int | None = None,
        hidden_size: int | None = None,
        eps: float = 1e-4,
    ):
        super().__init__()
        hidden_size = hidden_size or input_size
        feature_size = feature_size or hidden_size
        if hidden_size > input_size or feature_size > hidden_size:
            raise ValueError("SPDNet dimensions must be non-increasing")
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.feature_size = feature_size
        self.bimap1 = BiMap(input_size, hidden_size)
        self.reeig1 = ReEig(eps)
        self.bimap2 = BiMap(hidden_size, feature_size)
        self.reeig2 = ReEig(eps)

    @property
    def bimap(self) -> BiMap:
        """Compatibility alias for the final BiMap layer."""
        return self.bimap2

    @property
    def reeig(self) -> ReEig:
        """Compatibility alias for the final ReEig layer."""
        return self.reeig2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.reeig1(self.bimap1(x))
        x = self.reeig2(self.bimap2(x))
        return matrix_log(x).flatten(start_dim=1)
