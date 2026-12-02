import itertools

import torch

from spd_drifting.drift import euclidean_drift
from spd_drifting.independent_reference_drift import independent_reference_field, reference_count_factor


def test_label_exchangeability_gives_zero_conditional_field():
    """Exact finite label enumeration, unequal P/N and nonuniform affinities."""
    query = torch.tensor([[-1.,.7],[.8,-.3]],dtype=torch.float64)
    pool = torch.tensor([[-2.,0.],[.5,.3],[1.,2.],[-.3,-1.],[.9,.4]],dtype=torch.float64)
    values = []
    for chosen in itertools.combinations(range(5),2):
        other = [i for i in range(5) if i not in chosen]
        values.append(independent_reference_field(query,pool[list(chosen)],pool[other]))
    assert torch.stack(values).mean(0).abs().max() < 1e-13
    assert torch.stack(values).abs().max() > 1e-4


def test_count_balance_in_uniform_kernel_limit():
    query = torch.tensor([[-1.,.5],[.8,-.3]],dtype=torch.float64)
    positive = torch.tensor([[-2.,0.],[.5,.3],[1.,2.]],dtype=torch.float64)
    negative = torch.tensor([[.2,-.1],[1.1,.4],[-.9,.8],[.5,-.2]],dtype=torch.float64)
    field = independent_reference_field(query,positive,negative,temperatures=(1e15,))
    expected = len(positive)/(len(positive)+len(query))*(positive.mean(0)-negative.mean(0))
    assert (field-expected).abs().max() < 1e-13
    assert reference_count_factor(256,1024,256) == 1.
    assert reference_count_factor(256,1024,1024) == .4


def test_equal_count_field_matches_frozen_original_reference_api():
    generator = torch.Generator().manual_seed(712003)
    query = torch.randn(4,3,generator=generator,dtype=torch.float64)
    positive = torch.randn(7,3,generator=generator,dtype=torch.float64)
    negative = torch.randn(4,3,generator=generator,dtype=torch.float64)
    expected = euclidean_drift(query,positive,negative,temperatures=(.1,),normalize_each=False)
    actual = independent_reference_field(query,positive,negative)
    assert torch.equal(actual,expected)
    assert not actual.requires_grad
