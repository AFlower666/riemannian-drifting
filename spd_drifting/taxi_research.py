"""Exploratory proper-score conditional residual training with frozen centers.

All targets used in fitting are out-of-fold residuals.  Diagonal conditional
scales in white coordinates induce correlated log-coordinate covariance
L diag(s(c)^2) L.T; this is not a diagonal SPD-matrix forecast.
"""
from __future__ import annotations
import copy
import time
import torch
from torch import nn
from .taxi_complete import ResidualGenerator, residual_samples, validation_energy
from .drift import euclidean_drift


class ConditionalScale(nn.Module):
    def __init__(self, dim=55, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(13, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def log_scale(self, c):
        # Smooth bound concerns model parameterization, not output spectra.
        return 2 * torch.tanh(self.net(torch.asinh(c.float())) / 2)

    def forward(self, z, c):
        return z * self.log_scale(c).exp()


class ConditionalLocationScale(ConditionalScale):
    def __init__(self, dim=55, hidden=64):
        super().__init__(dim=2*dim, hidden=hidden)

    def moments(self, c):
        location, raw_scale = self.net(torch.asinh(c.float())).chunk(2, dim=-1)
        return location, 2*torch.tanh(raw_scale/2)

    def forward(self, z, c):
        location, log_scale = self.moments(c)
        return location + z*log_scale.exp()


class ScaleThenDrift(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = ConditionalScale()
        self.residual = ResidualGenerator()
        for p in self.scale.parameters():
            p.requires_grad_(False)

    def forward(self, z, c):
        return self.scale.log_scale(c).exp() * self.residual(z, c)


def proper_energy(samples, truth):
    """Differentiable unbiased U-statistic score; targets are not paired to z."""
    k = samples.shape[1]
    if k < 2:
        raise ValueError("energy training requires at least two independent draws")
    first = (samples - truth[:, None]).norm(dim=-1).mean(1)
    # Off-diagonal differences avoid zero-distance derivative ambiguities.
    i, j = torch.triu_indices(k, k, offset=1, device=samples.device)
    second = (samples[:, i] - samples[:, j]).norm(dim=-1).sum(1) / (k*(k-1))
    return (first-second).mean()


def make_model(config):
    if config["family"] == "scaled_drift":
        return ScaleThenDrift()
    if config["family"].startswith("location_scale"):
        return ConditionalLocationScale()
    return ConditionalScale() if config["family"].startswith("scale") else ResidualGenerator()


def fit_model(c, reference, vc, center_val, truth_val, config, seed, *,
              steps=5000, initial_state=None, val_draws=64, eval_every=500):
    """Reusable across splits; function has no access to test observations."""
    torch.manual_seed(seed)
    model = make_model(config)
    if initial_state is not None:
        model.load_state_dict(initial_state)
    factor, white = reference["factor"], reference["whitened"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"],
                                  weight_decay=config.get("weight_decay", .001))
    stream = torch.Generator().manual_seed(seed+330000)
    history, best = [], float("inf")
    best_state, chosen, selected_scale = None, 0, 1.
    start = time.perf_counter()

    def validate(step, loss=None):
        nonlocal best, best_state, chosen, selected_scale
        with torch.no_grad():
            residual = residual_samples(model, vc, 820000, val_draws) @ factor.T
            score, beta = min((validation_energy(center_val[:, None]+b*residual, truth_val), b)
                              for b in (.5, .75, 1., 1.25))
        history.append(dict(step=step, validation_energy=score, residual_scale=beta, loss=loss))
        if score < best:
            best, chosen, selected_scale = score, step, beta
            best_state = copy.deepcopy(model.state_dict())

    validate(0)
    for step in range(1, steps+1):
        idx = torch.randint(len(c), (96,), generator=stream)
        conditions, target = c[idx], white[idx]
        if config["family"] in ("scale_nll", "location_scale_nll"):
            if config["family"] == "scale_nll":
                location, log_scale = 0., model.log_scale(conditions)
            else:
                location, log_scale = model.moments(conditions)
            loss = (.5*(target-location).square()*(-2*log_scale).exp()+log_scale).mean()
        else:
            draws = 8
            z = torch.randn(len(idx)*draws, 55, generator=stream)
            generated = model(z, conditions.repeat_interleave(draws, 0)).reshape(len(idx), draws, 55)
            loss = proper_energy(generated @ factor.T, target @ factor.T)
        if not torch.isfinite(loss):
            raise RuntimeError(f"nonfinite loss at step {step}")
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        if step % eval_every == 0 or step == steps:
            validate(step, float(loss.detach()))
    model.load_state_dict(best_state)
    return model.eval(), dict(config=config, seed=seed, selected_step=chosen,
        requested_steps=steps, residual_scale=selected_scale, validation_energy=best,
        parameter_count=sum(p.numel() for p in model.parameters()), sampling_nfe=1,
        train_seconds=time.perf_counter()-start, history=history,
        initial_state="frozen Drifting" if initial_state is not None else "Gaussian identity",
        train_target="cross-fitted residual; no final-center in-sample target")


def fit_scaled_drift(c, reference, vc, center_val, truth_val, scale_state, seed, *, steps=6000):
    from .taxi_complete import nearest_indices
    torch.manual_seed(seed)
    model=ScaleThenDrift();model.scale.load_state_dict(scale_state)
    with torch.no_grad():
        standardized=reference["whitened"]/model.scale.log_scale(c).exp()
    neighbors=nearest_indices(c,c,128)
    optimizer=torch.optim.AdamW(model.residual.parameters(),lr=.0005,weight_decay=.0001)
    stream=torch.Generator().manual_seed(seed+110000)
    history=[];best=float("inf");state=None;chosen=0;scale=1.
    start=time.perf_counter()
    def validate(step,loss=None):
        nonlocal best,state,chosen,scale
        with torch.no_grad():
            samples=residual_samples(model,vc,820000,64)@reference["factor"].T
            score,beta=min((validation_energy(center_val[:,None]+b*samples,truth_val),b) for b in (.5,.75,1.,1.25))
        history.append(dict(step=step,validation_energy=score,residual_scale=beta,loss=loss))
        if score<best:
            best,state,chosen,scale=score,copy.deepcopy(model.state_dict()),step,beta
    validate(0)
    for step in range(1,steps+1):
        idx=torch.randint(len(c),(8,),generator=stream)
        z=torch.randn(8,24,55,generator=stream)
        samples=model.residual(z.flatten(0,1),c[idx].repeat_interleave(24,0)).reshape(8,24,55)
        choices=torch.randint(128,(8,24),generator=stream)
        positives=standardized[neighbors[idx[:,None],choices]]
        drift=torch.stack([euclidean_drift(g,p,temperatures=[.05,.1,.2],normalize_each=False) for g,p in zip(samples,positives)])
        loss=(samples-(samples.detach()+.25*drift)).square().mean()
        optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.residual.parameters(),5.);optimizer.step()
        if step%500==0 or step==steps:
            validate(step,float(loss.detach()))
    model.load_state_dict(state)
    return model.eval(),dict(config=dict(family="scaled_drift",neighbors=128,temperatures=[.05,.1,.2],eta=.25,lr=.0005,normalize=False),
        seed=seed,selected_step=chosen,requested_steps=steps,residual_scale=scale,validation_energy=best,
        parameter_count=sum(p.numel() for p in model.parameters()),trainable_parameter_count=sum(p.numel() for p in model.parameters() if p.requires_grad),
        sampling_nfe=1,train_seconds=time.perf_counter()-start,history=history,initial_state="same-seed fitted scale Gaussian",
        train_target="OOF white residual divided by frozen scale at its own condition")
