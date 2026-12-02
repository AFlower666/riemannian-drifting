"""Conditional log-SPD forecasts with cross-fitted residual Drifting.

All fitting and tuning functions accept training/validation coordinates only.
The log chart is isometric; outputs are exponentiated without spectral clipping.
The residual reference uses out-of-fold predictions, rather than optimistic
in-sample regression errors. This is an engineering method, not a reproduction
of official SPD-DDPM or a proof of conditional distribution identification.
"""
from __future__ import annotations

import copy
import math
import time

import torch
from torch import nn

from .benchmark_diffusion import smat, svec
from .drift import euclidean_drift
from .geometry import AIRM, matrix_exp, matrix_log


class CenterNetwork(nn.Module):
    def __init__(self, mean, scale, hidden=192):
        super().__init__()
        self.register_buffer("mean", mean.float().clone())
        self.register_buffer("scale", scale.float().clone())
        self.net = nn.Sequential(nn.Linear(13, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, len(mean)))

    def forward(self, conditions):
        return self.mean + self.scale * self.net(torch.asinh(conditions.float()))


def train_center(c, y, vc, vy, seed, *, steps=6000, select=True):
    torch.manual_seed(seed)
    model = CenterNetwork(y.mean(0), y.std(0).clamp_min(.03))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    generator = torch.Generator().manual_seed(seed + 93001)
    history, best, state, chosen = [], math.inf, None, steps
    start = time.perf_counter()
    for step in range(1, steps + 1):
        idx = torch.randint(len(c), (256,), generator=generator)
        loss = (model(c[idx]) - y[idx]).square().sum(1).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.)
        opt.step()
        if step % 500 == 0 or step == steps:
            with torch.no_grad():
                score = float((model(vc) - vy).square().sum(1).mean())
            history.append(dict(step=step, val_le_sq=score, loss=float(loss.detach())))
            if score < best:
                best = score
                if select:
                    state, chosen = copy.deepcopy(model.state_dict()), step
    if state is not None:
        model.load_state_dict(state)
    return model.eval(), dict(seed=seed, requested_steps=steps, selected_step=chosen,
                             train_seconds=time.perf_counter()-start, history=history,
                             selection="validation LE2" if select else "fixed steps; fold targets not used for selection")


@torch.no_grad()
def center_predict(models, c):
    return torch.stack([model(c) for model in models]).mean(0)


def center_from_state(state):
    model = CenterNetwork(state["mean"], state["scale"])
    model.load_state_dict(state)
    return model.eval()


@torch.no_grad()
def energy_rows(samples, truth):
    """Unbiased-in-draws energy score in Frobenius-isometric log coordinates."""
    first = (samples - truth[:, None]).norm(dim=-1).mean(1)
    k = samples.shape[1]
    if k == 1:
        return first
    distances = torch.cdist(samples, samples)
    return first - distances.sum((1, 2)) / (2 * k * (k-1))


def validation_energy(samples, truth):
    return float(energy_rows(samples.double(), truth.double()).mean())


@torch.no_grad()
def nearest_indices(query, reference, count):
    return torch.cat([torch.cdist(part.double(), reference.double()).topk(count, largest=False).indices
                      for part in query.split(256)])


def crossfit_residuals(c, y, *, folds=4, seed=910, steps=5000):
    order = torch.randperm(len(c), generator=torch.Generator().manual_seed(seed))
    assignment = torch.empty(len(c), dtype=torch.long)
    assignment[order] = torch.arange(len(c)) % folds
    out, records, states = torch.empty_like(y), [], []
    for fold in range(folds):
        held = assignment == fold
        model, record = train_center(c[~held], y[~held], c[held], y[held],
                                     seed+fold+1, steps=steps, select=False)
        with torch.no_grad():
            out[held] = model(c[held])
        records.append({**record, "fold": fold, "fit_count": int((~held).sum()), "held_count": int(held.sum())})
        states.append(model.state_dict())
    # Center noise independently of the final mean; uncertainty scale is tuned
    # later on validation, to account for the ensemble vs single-fold fit.
    residual = y - out
    bias = residual.mean(0)
    residual = residual - bias
    from sklearn.covariance import LedoitWolf
    estimate = LedoitWolf().fit(residual.double().numpy())
    covariance = torch.from_numpy(estimate.covariance_).float()
    factor = torch.linalg.cholesky(covariance)
    white = torch.linalg.solve_triangular(factor, residual.T, upper=False).T
    return dict(residual=residual, whitened=white, factor=factor, bias_removed=bias,
                assignment=assignment, fold_states=states, fold_records=records,
                shrinkage=float(estimate.shrinkage_), oof_le_sq=float((y-out).square().sum(1).mean()))


class ResidualGenerator(nn.Module):
    def __init__(self, dim=55, hidden=128):
        super().__init__()
        self.dim = dim
        self.net = nn.Sequential(nn.Linear(dim+13, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z, c):
        return z + self.net(torch.cat([z, torch.asinh(c.float())], dim=1))


class TaxiOneStepModel(nn.Module):
    """Portable inference model: raw author-ordered conditions to SPD draws."""
    def __init__(self, bundle):
        super().__init__()
        self.centers = nn.ModuleList([center_from_state(state) for state in bundle["centers"]])
        self.residual = ResidualGenerator()
        self.residual.load_state_dict(bundle["residual_model"])
        self.register_buffer("factor", bundle["factor"].float().clone())
        self.register_buffer("condition_mean", bundle["condition_mean"].double().clone())
        self.register_buffer("condition_std", bundle["condition_std"].double().clone())
        self.scale = float(bundle["residual_scale"])
        self.eval()

    @torch.no_grad()
    def sample(self, raw_conditions, *, draws=32, noise_seed=1234):
        if raw_conditions.ndim != 2 or raw_conditions.shape[1] != 13 or draws < 1:
            raise ValueError("raw [N,13] conditions and draws>=1 required")
        if not torch.isfinite(raw_conditions).all():
            raise ValueError("conditions must be finite")
        c = ((raw_conditions.double()-self.condition_mean)/self.condition_std).float()
        mean = center_predict(self.centers, c)
        residual = residual_samples(self.residual, c, noise_seed, draws) @ self.factor.T
        coords = mean[:, None] + self.scale*residual
        result = matrix_exp(smat(coords.double(), 10))
        if not torch.isfinite(result).all() or not (torch.linalg.eigvalsh(result) > 0).all():
            raise RuntimeError("invalid model output; no post-hoc projection")
        return result


@torch.no_grad()
def residual_samples(model, conditions, noise_seed, draws):
    c = conditions.repeat_interleave(draws, dim=0)
    z = torch.randn(len(c), 55, generator=torch.Generator().manual_seed(noise_seed))
    return torch.cat([model(zi, ci) for zi, ci in zip(z.split(2048), c.split(2048))]).reshape(len(conditions), draws, 55)


def tail_loss(coords, limits):
    eig = torch.linalg.eigvalsh(smat(coords, 10))
    return ((limits[0]-eig[:, 0]).relu().square() +
            (eig[:, -1]-limits[1]).relu().square() +
            (eig[:, -1]-eig[:, 0]-limits[2]).relu().square()).mean()


def train_residual(c, white, factor, neighbors, center_train, vc, center_val, vy,
                   config, seed, *, steps=6000, eval_every=1000, val_draws=12):
    torch.manual_seed(seed)
    model = ResidualGenerator()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=1e-4)
    stream = torch.Generator().manual_seed(seed+110000)
    start = time.perf_counter()
    best, selected, best_state, history = math.inf, 0, None, []
    # Noise spread is selected using a proper forecast score, not squared
    # single-response error (which rewards deterministic collapse).
    scales = (.5, .75, 1., 1.25)
    best_scale = 1.

    def validate(step, loss=None):
        nonlocal best, selected, best_state, best_scale
        white_samples = residual_samples(model, vc, seed+710000, val_draws)
        residual = white_samples @ factor.T
        scores = [(validation_energy(center_val[:, None]+scale*residual, vy), scale) for scale in scales]
        score, scale = min(scores)
        history.append(dict(step=step, validation_energy=score, residual_scale=scale, loss=loss))
        if score < best:
            best, selected, best_scale = score, step, scale
            best_state = copy.deepcopy(model.state_dict())

    validate(0)
    for step in range(1, steps+1):
        anchors = torch.randint(len(c), (8,), generator=stream)
        count = 24
        anchor_conditions = c[anchors]
        noise = torch.randn(8, count, 55, generator=stream)
        generated = model(noise.flatten(0, 1), anchor_conditions.repeat_interleave(count, 0)).reshape(8, count, 55)
        choices = torch.randint(neighbors.shape[1], (8, count), generator=stream)
        positives = white[neighbors[anchors[:, None], choices]]
        drifts = torch.stack([euclidean_drift(g, p, temperatures=config["temperatures"],
                                             normalize_each=config["normalize"])
                              for g, p in zip(generated, positives)])
        targets = generated.detach() + config["eta"] * drifts
        drift_loss = (generated-targets).square().mean()
        regularization = generated.new_tensor(0.)
        if config["tail_weight"]:
            coords = center_train[anchors].repeat_interleave(count, 0) + generated.flatten(0, 1) @ factor.T
            regularization = tail_loss(coords, config["tail_limits"])
        loss = drift_loss + config["tail_weight"] * regularization
        if not torch.isfinite(loss):
            raise RuntimeError(f"nonfinite residual loss at step {step}")
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        if step % eval_every == 0 or step == steps:
            validate(step, float(loss.detach()))
    model.load_state_dict(best_state)
    return model.eval(), dict(seed=seed, config=config, steps_requested=steps, selected_step=selected,
                             residual_scale=best_scale, validation_energy=best,
                             train_seconds=time.perf_counter()-start, history=history)


class ConditionalResidualDDPM(nn.Module):
    """Cosine-schedule v-prediction with unclipped deterministic DDIM sampling."""
    def __init__(self, dim=55, hidden=192, steps=100):
        super().__init__()
        self.steps = steps
        self.net = nn.Sequential(nn.Linear(dim+13+3, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, dim))
        t = torch.linspace(0, 1, steps+1, dtype=torch.float64)
        cumulative = torch.cos((t+.008)/1.008*math.pi/2).square()
        cumulative = cumulative/cumulative[0]
        betas = (1-cumulative[1:]/cumulative[:-1]).clamp(max=.999)
        self.register_buffer("alpha_bars", torch.cumprod(1-betas, 0).float())

    def forward(self, x, c, timestep):
        t = timestep.float().reshape(-1, 1)/self.steps
        features = torch.cat([t, torch.sin(2*math.pi*t), torch.cos(2*math.pi*t)], dim=1)
        return self.net(torch.cat([x, torch.asinh(c.float()), features], dim=1))

    @torch.no_grad()
    def sample(self, c, seed, draws, nfe=50):
        all_c = c.repeat_interleave(draws, 0)
        noise = torch.randn(len(all_c), 55, generator=torch.Generator().manual_seed(seed))
        outputs = []
        schedule = torch.linspace(self.steps-1, 0, nfe).round().long().unique_consecutive()
        for x, part in zip(noise.split(2048), all_c.split(2048)):
            for index, timestep in enumerate(schedule):
                a = self.alpha_bars[timestep]
                velocity = self(x, part, torch.full((len(x),), int(timestep), dtype=torch.long))
                # v prediction avoids division by sqrt(alpha_bar), which is
                # ill-conditioned at the nearly zero terminal signal-to-noise.
                x0 = a.sqrt()*x - (1-a).sqrt()*velocity
                prediction = (1-a).sqrt()*x + a.sqrt()*velocity
                # Explicitly no x0 or spectrum clipping; tails are evaluated.
                if index+1 < len(schedule):
                    previous = self.alpha_bars[schedule[index+1]]
                    x = previous.sqrt()*x0 + (1-previous).sqrt()*prediction
                else:
                    x = x0
            outputs.append(x)
        return torch.cat(outputs).reshape(len(c), draws, 55)


def train_ddpm(c, white, factor, vc, center_val, vy, seed, *, steps=8000, eval_every=1000):
    torch.manual_seed(seed)
    model = ConditionalResidualDDPM()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    stream = torch.Generator().manual_seed(seed+330000)
    best, state, selected, scale, history = math.inf, None, 0, 1., []
    start = time.perf_counter()
    for step in range(1, steps+1):
        idx = torch.randint(len(c), (256,), generator=stream)
        t = torch.randint(model.steps, (256,), generator=stream)
        noise = torch.randn(256, 55, generator=stream)
        a = model.alpha_bars[t, None]
        noised = a.sqrt()*white[idx] + (1-a).sqrt()*noise
        velocity = a.sqrt()*noise - (1-a).sqrt()*white[idx]
        loss = (model(noised, c[idx], t)-velocity).square().mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.)
        opt.step()
        if step % eval_every == 0 or step == steps:
            samples = model.sample(vc, seed+710000, 12) @ factor.T
            score, chosen_scale = min((validation_energy(center_val[:, None]+beta*samples, vy), beta)
                                     for beta in (.5, .75, 1., 1.25))
            history.append(dict(step=step, validation_energy=score, residual_scale=chosen_scale, loss=float(loss.detach())))
            if score < best:
                best, state, selected, scale = score, copy.deepcopy(model.state_dict()), step, chosen_scale
    model.load_state_dict(state)
    return model.eval(), dict(seed=seed, steps_requested=steps, selected_step=selected,
                             residual_scale=scale, validation_energy=best, history=history,
                             train_seconds=time.perf_counter()-start, sampling_nfe=50, prediction_type="v")


@torch.no_grad()
def kernel_mean(x, c, y, d, bandwidth_x, bandwidth_c, chunk=256):
    total = 0.
    for xx, cc in zip(x.split(chunk), c.split(chunk)):
        kx = torch.exp(-torch.cdist(xx, y).square()/(2*bandwidth_x))
        kc = torch.exp(-torch.cdist(cc, d).square()/(2*bandwidth_c))
        total += float((kx*kc).sum())
    return total/(len(x)*len(y))


@torch.no_grad()
def full_metrics(log_samples, truth, c, *, train_logs, train_c):
    """Full-test scoring, uncertainty calibration and unmodified spectrum."""
    logs = log_samples.double()
    truth = truth.double()
    n, draws, _ = logs.shape
    energy = energy_rows(logs, truth)
    mean = logs.mean(1)
    le_rows = (mean-truth).square().sum(1)
    pred_matrices = matrix_exp(smat(logs, 10))
    truth_matrices = matrix_exp(smat(truth, 10))
    mean_matrices = matrix_exp(smat(mean, 10))
    ai = AIRM(eps=1e-12)
    airm_rows = ai.distance_sq(mean_matrices, truth_matrices)
    single_ai = torch.cat([ai.distance_sq(part, reference[:, None])
                           for part, reference in zip(pred_matrices.split(128), truth_matrices.split(128))])
    eig = torch.linalg.eigvalsh(pred_matrices)
    if not torch.isfinite(eig).all() or not (eig > 0).all():
        raise RuntimeError("invalid generated matrix; no silent spectral repair")
    condition = eig[..., -1]/eig[..., 0]
    truth_eig = torch.linalg.eigvalsh(truth_matrices)
    truth_condition = truth_eig[:, -1]/truth_eig[:, 0]
    # For covariance matrices, per-coordinate intervals are meaningful but
    # are not simultaneous matrix-valued coverage guarantees.
    lower, upper = torch.quantile(logs, .05, dim=1), torch.quantile(logs, .95, dim=1)
    coverage_rows = ((truth >= lower)&(truth <= upper)).double().mean(1)
    scalar_logdet = smat(logs, 10).diagonal(dim1=-2, dim2=-1).sum(-1)
    true_logdet = smat(truth, 10).diagonal(dim1=-2, dim2=-1).sum(-1)
    ld_lower, ld_upper = torch.quantile(scalar_logdet, .05, dim=1), torch.quantile(scalar_logdet, .95, dim=1)
    ld_cover = (true_logdet >= ld_lower)&(true_logdet <= ld_upper)
    # Fixed four draws for every method, including deterministic duplicates.
    # This remains an empirical biased V-statistic, not a distribution proof.
    gx = logs[:, :4].flatten(0, 1)
    gc = c.double().repeat_interleave(min(4, draws), 0)
    bwx = float(torch.pdist(train_logs[:512].double()).square().median())
    bwc = float(torch.pdist(train_c[:512].double()).square().median())
    mmd = (kernel_mean(gx, gc, gx, gc, bwx, bwc)+kernel_mean(truth, c.double(), truth, c.double(), bwx, bwc)
           -2*kernel_mean(gx, gc, truth, c.double(), bwx, bwc))
    q = torch.tensor([.5, .95, .99, 1.], dtype=torch.float64)
    result = dict(condition_count=n, draws_per_condition=draws, energy_score=float(energy.mean()),
                  mean_le_error_sq=float(le_rows.mean()), mean_airm_error_sq=float(airm_rows.mean()),
                  single_le_error_sq=float((logs-truth[:, None]).square().sum(-1).mean()),
                  single_airm_error_sq=float(single_ai.mean()), joint_log_mmd_sq=float(mmd),
                  conditional_log_diversity_sq=float((logs-mean[:, None]).square().sum(-1).mean()),
                  coordinate_90_coverage=float(coverage_rows.mean()), coordinate_90_width=float((upper-lower).mean()),
                  logdet_90_coverage=float(ld_cover.double().mean()), logdet_90_width=float((ld_upper-ld_lower).mean()),
                  spd_validity=1., min_eigenvalue=float(eig.min()),
                  condition_quantiles=torch.quantile(condition.flatten(), q).tolist(),
                  truth_condition_quantiles=torch.quantile(truth_condition, q).tolist())
    rows = dict(energy=energy, mean_le_sq=le_rows, mean_airm_sq=airm_rows, coordinate_coverage=coverage_rows)
    return result, rows, pred_matrices


def paired_bootstrap(values, reference, seed=819, repetitions=2000):
    differences = (values-reference).double()
    rng = torch.Generator().manual_seed(seed)
    indexes = torch.randint(len(differences), (repetitions, len(differences)), generator=rng)
    bootstrap = differences[indexes].mean(1)
    return dict(mean_difference=float(differences.mean()), ci95=torch.quantile(bootstrap, torch.tensor([.025, .975], dtype=torch.float64)).tolist(),
                interpretation="paired condition-level bootstrap; fixed split; no multiple-comparison correction")
