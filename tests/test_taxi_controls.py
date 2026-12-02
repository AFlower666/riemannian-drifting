import unittest
import torch
from spd_drifting.taxi_controls import sample_control, score_rows
from spd_drifting.taxi_complete import energy_rows


def check_chunked_scores_match_energy_and_interval_definition():
    torch.manual_seed(10)
    x=torch.randn(7,12,55,dtype=torch.float64)
    y=torch.randn(7,55,dtype=torch.float64)
    _, rows=score_rows(x,y,chunk=2)
    torch.testing.assert_close(rows["energy"],energy_rows(x,y))
    lo,hi=torch.quantile(x,.05,dim=1),torch.quantile(x,.95,dim=1)
    torch.testing.assert_close(rows["interval_score"],(hi-lo+20*(lo-y).relu()+20*(y-hi).relu()).mean(1))


def check_empirical_sampling_uses_only_allowed_neighbors():
    reference=torch.arange(20.).reshape(10,2)
    prepared=dict(kind="local_empirical",residual=reference,indices=torch.tensor([[1,3],[5,9]]),count=2)
    x=sample_control(prepared,100,4)
    assert set(x[0,:,0].tolist())=={2.,6.}
    assert set(x[1,:,0].tolist())=={10.,18.}
    torch.testing.assert_close(x,sample_control(prepared,100,4))


class TaxiControlTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_chunked_scores_match_energy_and_interval_definition(self):
        check_chunked_scores_match_energy_and_interval_definition()

    def test_empirical_sampling_uses_only_allowed_neighbors(self):
        check_empirical_sampling_uses_only_allowed_neighbors()
