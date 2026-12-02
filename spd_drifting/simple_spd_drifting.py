"""Current main method: SPD output, Log drift, Exp target, SPD loss."""

from .drift import manifold_drifting_loss
from .geometry import AIRM
from .models import MatrixExponentialGenerator


SPDGenerator = MatrixExponentialGenerator


def spd_drifting_loss(generated, positive, step_size=0.1, temperature=0.5):
    """Original Drifting affinities with AIRM directions and regression.

    One temperature, no extra losses, clipping, target inner loops, or
    acceptance rules. The entire exponential target is stop-gradient.
    """
    return manifold_drifting_loss(
        generated,
        positive,
        AIRM(eps=1e-12),
        step_size=step_size,
        temperatures=(temperature,),
        affinity_normalization="row_col",
        kernel="laplace",
        normalize_each=False,
        max_target_distance=None,
    )
