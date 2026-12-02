"""Independent-reference LE field with analytical reference-count balancing."""
import torch

from .drift import euclidean_drift


def reference_count_factor(batch, positive, negative):
    if min(batch, positive, negative) < 1:
        raise ValueError('nonempty query, positive and negative batches required')
    return batch*(positive+negative)/(negative*(positive+batch))


@torch.no_grad()
def independent_reference_field(query, positive, negative, temperatures=(.1,)):
    factor = reference_count_factor(len(query),len(positive),len(negative))
    return factor*euclidean_drift(query,positive,negative=negative,
                                 temperatures=temperatures,normalize_each=False)
