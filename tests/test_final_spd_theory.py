import unittest
import torch
from spd_drifting.geometry import AIRM,LogEuclidean,matrix_exp,symmetrize
from spd_drifting.drift import manifold_drift,_affinities,_cross_weights


class FinalSPDTheoryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(3871)

    def test_cross_weights_have_equal_mass_and_no_self(self):
        positive=torch.rand(5,7,dtype=torch.float64)
        negative=torch.rand(5,5,dtype=torch.float64);negative.fill_diagonal_(0.)
        ap,an=_affinities(positive,negative,.1,True)
        wp,wn=_cross_weights(ap,an)
        self.assertTrue(torch.equal(torch.diagonal(wn),torch.zeros(5,dtype=torch.float64)))
        torch.testing.assert_close(wp.sum(1),wn.sum(1),atol=1e-14,rtol=1e-14)

    def test_frozen_target_metric_gradient_identity(self):
        geometry=AIRM(eps=1e-12)
        x=matrix_exp(.25*symmetrize(torch.randn(5,3,3,dtype=torch.float64))).requires_grad_(True)
        v=.03*symmetrize(torch.randn(5,3,3,dtype=torch.float64));eta=.1
        target=geometry.expmap(x.detach(),eta*v).detach()
        loss=geometry.distance_sq(x,target).mean();gradient=torch.autograd.grad(loss,x)[0]
        inverse=torch.linalg.inv(x.detach());expected=-2*eta/len(x)*(inverse@v@inverse)
        torch.testing.assert_close(gradient,expected,atol=1e-10,rtol=1e-8)
        torch.testing.assert_close(loss.detach(),eta**2*geometry.tangent_norm_sq(x.detach(),v).mean(),atol=1e-12,rtol=1e-9)

    def test_common_eigenbasis_airm_le_targets_agree(self):
        q,_=torch.linalg.qr(torch.randn(3,3,dtype=torch.float64))
        a=.4*torch.randn(6,3,dtype=torch.float64);b=.4*torch.randn(9,3,dtype=torch.float64)
        x=q@torch.diag_embed(a.exp())@q.T;y=q@torch.diag_embed(b.exp())@q.T
        ga=AIRM(eps=1e-12);gl=LogEuclidean(eps=1e-12)
        va=manifold_drift(x,y,ga,temperatures=(.1,),normalize_each=False)
        vl=manifold_drift(x,y,gl,temperatures=(.1,),normalize_each=False)
        ta=ga.expmap(x,.1*va);tl=gl.expmap(x,.1*vl)
        torch.testing.assert_close(ta,tl,atol=1e-10,rtol=1e-10)
        torch.testing.assert_close(ga.distance_sq(x,ta),gl.distance_sq(x,tl),atol=1e-12,rtol=1e-8)


if __name__=='__main__':unittest.main()
