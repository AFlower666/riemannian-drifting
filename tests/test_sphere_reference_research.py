import itertools
import math
import unittest
import torch

from spd_drifting.reference_reliability import crossfit_reliability, airm_tangent_inner_product
from spd_drifting.sphere_research import (
    unit_vector, tangent_projection, sphere_exp, sphere_log,
    latitude_longitude_to_unit, sphere_field, make_sphere_target,
    SphereGenerator, frozen_sphere_loss,
)


def test_sphere_log_exp_and_zero_limit():
    torch.manual_seed(1)
    base = unit_vector(torch.randn(20, 3, dtype=torch.double))
    v = .15 * tangent_projection(base, torch.randn_like(base))
    target = sphere_exp(base, v)
    assert torch.allclose(target.norm(dim=-1), torch.ones(20, dtype=torch.double))
    assert torch.allclose(sphere_log(base, target), v, atol=1e-12)
    assert torch.allclose(sphere_exp(base, torch.zeros_like(base)), base, atol=1e-14)
    with unittest.TestCase().assertRaisesRegex(ValueError, "antipodal"):
        sphere_log(base[:1], -base[:1])


def test_coordinates_and_dateline():
    value = latitude_longitude_to_unit(torch.tensor([[0., 0.], [0., 180.],
                                                    [0., -180.], [90., 21.]], dtype=torch.double))
    assert torch.allclose(value[0], torch.tensor([1., 0., 0.], dtype=torch.double))
    assert torch.allclose(value[1], value[2], atol=1e-14)
    assert torch.allclose(value[3], torch.tensor([0., 0., 1.], dtype=torch.double), atol=1e-14)


def test_crossfit_exact_mean_direction_for_iid_discrete_fields():
    # Exhaust the finite probability space, rather than using a noisy
    # Monte Carlo assertion for the conditional independence identity.
    support = torch.tensor([[1., .2], [-.4, 1.1], [.7, -.8]], dtype=torch.double)
    values, gates = [], []
    for indices in itertools.product(range(3), repeat=4):
        result, info = crossfit_reliability(support[list(indices), None])
        values.append(result[0])
        gates.append(info["gate"][0])
    observed = torch.stack(values).mean(0)
    expected = torch.stack(gates).mean() * support.mean(0)
    assert torch.allclose(observed, expected, atol=1e-13)


def test_null_symmetry_and_nonconstant_reliability():
    direction = torch.tensor([1., 0.], dtype=torch.double)
    result = []
    for signs in itertools.product((-1., 1.), repeat=4):
        f = torch.tensor(signs, dtype=torch.double)[:, None, None] * direction[None, None]
        value, _ = crossfit_reliability(f)
        result.append(value)
    assert torch.stack(result).mean(0).abs().max() < 1e-14
    aligned = torch.ones(4, 2, 3, dtype=torch.double)
    actual, info = crossfit_reliability(aligned)
    assert torch.equal(actual, aligned.mean(0))
    assert bool((info["gate"] == 1).all())
    zero, _ = crossfit_reliability(torch.zeros_like(aligned))
    assert torch.equal(zero, torch.zeros_like(actual))


def test_metric_callback_matches_whitened_coordinates():
    torch.manual_seed(12)
    fields = torch.randn(4, 5, 3, dtype=torch.double)
    transform = torch.tensor([[2., .1, 0.], [0., .7, .2], [0., 0., 1.3]], dtype=torch.double)
    result, info = crossfit_reliability(fields, lambda a, b: ((a @ transform) * (b @ transform)).sum(-1))
    whitened, other = crossfit_reliability(fields @ transform)
    assert torch.allclose(result @ transform, whitened, atol=1e-13)
    assert torch.allclose(info["gate"], other["gate"], atol=1e-13)


def test_exact_symmetric_null_variance_identity():
    support = torch.tensor([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]], dtype=torch.double)
    raw_energy, shrunk_energy, gate_square = [], [], []
    for indices in itertools.product(range(4), repeat=4):
        fields = support[list(indices), None]
        value, info = crossfit_reliability(fields)
        raw_energy.append(fields.mean(0).square().sum())
        shrunk_energy.append(value.square().sum())
        gate_square.append(info["gate_a"].square().mean())
    ratio = torch.stack(shrunk_energy).mean() / torch.stack(raw_energy).mean()
    assert torch.allclose(ratio, torch.stack(gate_square).mean(), atol=1e-13)
    assert float(ratio) < 1


def test_actual_spd_airm_metric_matches_whitening():
    torch.manual_seed(15)
    base = torch.diag_embed(torch.tensor([[.3, 2.], [1.1, 4.]], dtype=torch.double))
    fields = torch.randn(4, 2, 2, 2, dtype=torch.double)
    fields = .5 * (fields + fields.transpose(-1, -2))
    inverse = torch.diag_embed(torch.diagonal(base, dim1=-2, dim2=-1).rsqrt())
    actual, info = crossfit_reliability(fields, airm_tangent_inner_product(base))
    expected, white_info = crossfit_reliability(inverse @ fields @ inverse)
    assert torch.allclose(inverse @ actual @ inverse, expected, atol=1e-13)
    assert torch.allclose(info["gate"], white_info["gate"], atol=1e-13)
    assert torch.allclose(actual, actual.transpose(-1, -2), atol=1e-13)


def test_field_rotation_equivariance_and_tangency():
    torch.manual_seed(4)
    q = unit_vector(torch.randn(8, 3, dtype=torch.double))
    p = unit_vector(torch.randn(4, 16, 3, dtype=torch.double))
    n = unit_vector(torch.randn(4, 16, 3, dtype=torch.double))
    rotation, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.double))
    target, info = make_sphere_target(q, p, n)
    rotated, _ = make_sphere_target(q @ rotation, p @ rotation, n @ rotation)
    assert torch.allclose(rotated, target @ rotation, atol=1e-12)
    assert info["tangency_max"] < 1e-13
    assert torch.allclose(target.norm(dim=-1), torch.ones(8, dtype=torch.double))
    assert torch.equal(sphere_field(q, p[0], p[0]), torch.zeros_like(q))


def test_frozen_target_gradient_only_reaches_generator():
    torch.manual_seed(7)
    model = SphereGenerator().double()
    z = torch.randn(12, 8, dtype=torch.double)
    prediction = model(z)
    target = unit_vector(torch.randn_like(prediction)).requires_grad_()
    loss = frozen_sphere_loss(prediction, target)
    loss.backward()
    assert target.grad is None
    assert all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())
    assert sum(float(p.grad.norm()) for p in model.parameters() if p.grad is not None) > 0


def test_target_radius_and_antipodal_smooth_field():
    q = torch.tensor([[1., 0., 0.]], dtype=torch.double)
    p = torch.tensor([[-1., 0., 0.]], dtype=torch.double)
    assert torch.isfinite(sphere_field(q, p, q)).all()
    torch.manual_seed(10)
    p4 = unit_vector(torch.randn(4, 10, 3, dtype=torch.double))
    n4 = unit_vector(torch.randn(4, 10, 3, dtype=torch.double))
    target, _ = make_sphere_target(q, p4, n4, eta=1e5, radius=.2)
    angle = torch.acos((q * target).sum(-1).clamp(-1, 1))
    assert float(angle.max()) <= .2 + 1e-12


if __name__ == "__main__":
    torch.set_num_threads(2)
    checks = [(name, value) for name, value in list(globals().items())
              if name.startswith("test_") and callable(value)]
    for name, check in checks:
        check()
        print("PASS", name, flush=True)
    print(f"{len(checks)} sphere research checks passed")
