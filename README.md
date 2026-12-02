# One-Step Generation on Riemannian Manifolds

**English** | [简体中文](README.zh-CN.md)

A PyTorch research prototype for training with a drifting field and sampling with one generator forward pass. The main experiments use symmetric positive-definite (SPD) matrices. A spherical branch evaluates unconditional generation on Earthquake and Fire.

## Quick start

Run from the repository root. The included checkpoint makes 8×8 SPD sampling possible without the training data.

```bash
python -m pip install -r requirements.txt
```

```python
import torch
from spd_drifting.models import MatrixExponentialGenerator

state = torch.load("results/spd/seed25201/final.pt", map_location="cpu", weights_only=True)
generator = MatrixExponentialGenerator(noise_dim=36, matrix_size=8, hidden_dim=128).double()
generator.load_state_dict(state["model"])
generator.eval()

with torch.inference_mode():
    noise = torch.randn(16, 36, dtype=torch.float64)
    factor = state["factor"]
    samples = factor @ generator(noise) @ factor.mT

print(samples.shape)  # torch.Size([16, 8, 8])
```

Run the following commands to check the numerical implementation.

```bash
python -m unittest discover -s tests
python -X utf8 -B -c "import runpy; runpy.run_path('tests/test_sphere_reference_research.py', run_name='__main__')"
```

## Repository layout

| Directory | Contents |
| --- | --- |
| [`spd_drifting/`](spd_drifting/) | Manifold geometry, drift objectives, generators, and SPD, Taxi, and sphere implementations. |
| [`synthetic_datasets/`](synthetic_datasets/) | A 3×3 SPD mixture, uniform sphere data, and a sphere mixture, with labels and generation scripts. |
| [`results/`](results/) | Selected experiment tables, protocols, and one pretrained SPD checkpoint. |
| [`tests/`](tests/) | Numerical checks for geometry, training objectives, generation, and evaluation. |

## Methods and results

### SPD

The [Log-Euclidean trainer](spd_drifting/le_training.py) learns a stop-gradient target in symmetric log coordinates using [independent negative references](spd_drifting/independent_reference_drift.py). Sampling uses one forward pass with a matrix exponential and a fixed congruence transform, $`C\exp(S_\theta(z))C^\top`$. The repository also includes the [AIRM implementation](spd_drifting/simple_spd_drifting.py).

On the reused official 8×8 benchmark, the five-seed independent-reference comparison obtained mean unbiased Energy of **0.000346** versus **0.001162** for within-batch LE. At matched wall-clock time, within-batch LE approached the independent-reference result with the same late-stage schedule. A separate five-seed ablation found mean biased MMD² of **0.000476848** versus **0.000745144** for within-batch references with a constant learning rate. The outcome is specific to the benchmark and evaluation protocol. [Independent-reference comparison](results/spd/independent_reference.json) · [Time-matched comparison](results/spd/fair_comparison.json) · [Ablation table](results/spd/ablation_results.csv)

### Taxi

On the Taxi development split, mean conditional energy scores were **0.297360** for LE with independent negative references and late decay, **0.297309** for budget-matched within-batch LE, **0.297089** for the original conditional LE, and **0.298251** for log-v-DDPM. The new LE and log-v-DDPM took about **2.36 ms** and **20.83 ms**, respectively, to generate 256 matrices in the same CPU timing protocol. [Transfer results](results/taxi/transfer_summary.json) · [Timing](results/taxi/transfer_timing.json)

### Sphere

The [sphere implementation](spd_drifting/sphere_research.py) produces unit vectors and learns a frozen target from tangent-space drift. The v2 configuration compares seven methods over five training seeds per dataset. The table shows development-validation averages.

| Data and method | Validation MMD² × 1,000 | Validation geodesic $`W_2^2`$ |
| --- | ---: | ---: |
| Earthquake, pooled references | 1.0804 | 0.05693 |
| Earthquake, cross-fitted reliability | 1.2143 | 0.05719 |
| Fire, pooled references | 1.6755 | 0.07072 |
| Fire, cross-fitted reliability | 0.9699 | 0.07387 |

Cross-fitted reliability improved MMD² on Fire while the geodesic score increased. Both metrics increased on Earthquake. The base sphere method remains the default. The test sets and comparisons with published methods under a shared protocol remain open. [Configuration and results](results/README.md#sphere)

## Data

The [bundled synthetic datasets](synthetic_datasets/README.md) can be regenerated locally. The official 8×8 benchmark, raw Taxi inputs, and Earthquake and Fire inputs are separate from this release. The saved configurations and summaries document the experiments. Full retraining also requires the original experiment runners. [Official 8×8 data provenance](results/spd/official8_data_audit.json) · [Earth data source documentation](https://github.com/facebookresearch/riemannian-fm#data)

## Research references

- [Generative Modeling via Drifting](https://github.com/lambertae/drifting)
- [Riemannian Flow Matching on General Geometries](https://github.com/facebookresearch/riemannian-fm)
- [Kernel-Gradient Drifting Models](https://github.com/jcarrascopollo/kgd_thesis)
