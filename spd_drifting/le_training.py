"""Reusable CPU float64 trainer for the independent-reference LE baseline.

Historical experiment entry points remain immutable. A snapshot includes Adam,
EMA, and both RNG streams so schedules can share an identical training prefix.
"""
from __future__ import annotations

import copy
import math
import torch

from .geometry import symmetrize
from .independent_reference_drift import independent_reference_field
from .models import MatrixExponentialGenerator


def cosine_late_lr(step, end_lr=1e-4, *, initial_lr=1e-3,
                   decay_start=3000, total_steps=4000):
    if not 0 <= end_lr <= initial_lr:
        raise ValueError("end_lr must be between zero and initial_lr")
    if not 0 <= decay_start < total_steps or not 1 <= step <= total_steps:
        raise ValueError("invalid schedule position")
    if step <= decay_start:
        return initial_lr
    position = (step-decay_start)/(total_steps-decay_start)
    return end_lr + .5*(initial_lr-end_lr)*(1+math.cos(math.pi*position))


class IndependentLETrainer:
    def __init__(self, train_log, seed, *, batch=256, positive=1024,
                 negative=1024, eta=.1):
        self.train_log = train_log
        self.seed = seed
        self.size = int(round(train_log.shape[1]**.5))
        self.noise_dim = self.size*(self.size+1)//2
        self.batch, self.positive, self.negative = batch, positive, negative
        self.eta = eta
        torch.manual_seed(seed)
        self.model = MatrixExponentialGenerator(
            self.noise_dim, self.size, 128).double()
        self.ema = copy.deepcopy(self.model).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=.001)
        torch.manual_seed(seed+1000)
        self.reference_rng = torch.Generator().manual_seed(seed+4100000)
        self.step = 0

    def log_output(self, z):
        return symmetrize(
            self.model.net(z).reshape(-1, self.size, self.size)).flatten(1)

    def advance(self, lr):
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        z = torch.randn(self.batch, self.noise_dim, dtype=torch.float64)
        positive = self.train_log[
            torch.randint(len(self.train_log), (self.positive,))]
        query = self.log_output(z)
        with torch.no_grad():
            noise = torch.randn(
                self.negative, self.noise_dim,
                generator=self.reference_rng, dtype=torch.float64)
            negative = self.log_output(noise)
            field = independent_reference_field(query.detach(), positive, negative)
            target = query.detach()+self.eta*field
        loss = (query-target).square().sum(1).mean()
        self.optimizer.zero_grad()
        loss.backward()
        if not torch.isfinite(loss) or any(
            p.grad is not None and not torch.isfinite(p.grad).all()
            for p in self.model.parameters()
        ):
            raise FloatingPointError(f"nonfinite training at {self.step+1}")
        self.optimizer.step()
        self.step += 1
        with torch.no_grad():
            for a, b in zip(self.ema.parameters(), self.model.parameters()):
                if self.step <= 1000:
                    a.copy_(b)
                else:
                    a.lerp_(b, .01)
        return float(loss.detach())

    def snapshot(self):
        return copy.deepcopy(dict(
            model=self.model.state_dict(), ema=self.ema.state_dict(),
            optimizer=self.optimizer.state_dict(), step=self.step,
            rng=torch.get_rng_state(),
            reference_rng=self.reference_rng.get_state()))

    def restore(self, state):
        self.model.load_state_dict(state["model"])
        self.ema.load_state_dict(state["ema"])
        self.optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
        self.step = state["step"]
        torch.set_rng_state(state["rng"])
        self.reference_rng.set_state(state["reference_rng"])
