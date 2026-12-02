"""Shared-center empirical controls and bounded-memory forecast scoring."""
from __future__ import annotations
import torch
from .benchmark_diffusion import smat
from .taxi_complete import energy_rows, nearest_indices


@torch.no_grad()
def prepare_control(kind, conditions, train_conditions, reference, *, neighbors=128, shrinkage=.1):
    """Fit no target-dependent query parameters; keep the common center fixed.

    Local diagonal Gaussian uses uncentered local second moments in globally
    whitened coordinates and shrinks them towards one. Local empirical samples
    retain observed residual means, which is intrinsic to residual bootstrap.
    """
    if kind == "global_empirical":
        return dict(kind=kind, residual=reference["residual"], count=len(conditions))
    idx = nearest_indices(conditions, train_conditions, neighbors)
    if kind == "local_empirical":
        return dict(kind=kind, residual=reference["residual"], indices=idx, count=len(conditions))
    if kind == "local_gaussian":
        second = reference["whitened"][idx].square().mean(1)
        variance = (1-shrinkage)*second + shrinkage
        return dict(kind=kind, std=variance.sqrt(), factor=reference["factor"], count=len(conditions))
    raise ValueError(kind)


@torch.no_grad()
def sample_control(prepared, draws, seed):
    rng = torch.Generator().manual_seed(seed)
    n = prepared["count"]
    kind = prepared["kind"]
    if kind == "global_empirical":
        idx = torch.randint(len(prepared["residual"]), (n, draws), generator=rng)
        return prepared["residual"][idx]
    if kind == "local_empirical":
        idx = prepared["indices"]
        select = torch.randint(idx.shape[1], (n, draws), generator=rng)
        return prepared["residual"][idx.gather(1, select)]
    if kind == "local_gaussian":
        z = torch.randn(n, draws, prepared["factor"].shape[0], generator=rng)
        return (z*prepared["std"][:, None]) @ prepared["factor"].T
    raise ValueError(kind)


@torch.no_grad()
def score_rows(samples, truth, chunk=32):
    """Exact U-statistic energy and proper 90% interval score, per query.

    Chunking only over query rows preserves all draw pairs, bounding cdist
    memory at chunk * draws**2. Intervals are marginal log-svec intervals.
    """
    pieces = {k: [] for k in ("energy", "coordinate_coverage", "interval_score", "interval_width", "mean_le_sq", "logdet_coverage")}
    condition = []
    for part, y in zip(samples.split(chunk), truth.split(chunk)):
        part, y = part.double(), y.double()
        low, high = torch.quantile(part, .05, dim=1), torch.quantile(part, .95, dim=1)
        pieces["energy"].append(energy_rows(part, y))
        pieces["coordinate_coverage"].append(((y >= low)&(y <= high)).double().mean(1))
        pieces["interval_width"].append((high-low).mean(1))
        pieces["interval_score"].append((high-low+20*(low-y).relu()+20*(y-high).relu()).mean(1))
        pieces["mean_le_sq"].append((part.mean(1)-y).square().sum(1))
        logs = smat(part, 10)
        ld = logs.diagonal(dim1=-2, dim2=-1).sum(-1)
        yld = smat(y, 10).diagonal(dim1=-2, dim2=-1).sum(-1)
        pieces["logdet_coverage"].append(((yld >= torch.quantile(ld,.05,dim=1))&(yld <= torch.quantile(ld,.95,dim=1))).double())
        eigen = torch.linalg.eigvalsh(logs)
        # exp(lambda_max(log X)-lambda_min(log X)) computes SPD condition
        # exactly without unnecessary matrix exponentiation or clipping.
        condition.append((eigen[..., -1]-eigen[..., 0]).exp().flatten())
    rows = {k: torch.cat(v) for k,v in pieces.items()}
    kappas = torch.cat(condition)
    if not torch.isfinite(kappas).all():
        raise RuntimeError("Nonfinite generated condition numbers")
    metrics = {k: float(v.mean()) for k,v in rows.items()}
    metrics.update(draws=samples.shape[1], count=len(samples), condition_quantiles=torch.quantile(kappas, torch.tensor([.5,.95,.99,1.],dtype=kappas.dtype)).tolist())
    return metrics, rows
