import numpy as np


def generate(start, chunk, seed):
    """Blind the order of recorded targets, a hold and a reduced excursion."""
    q = np.asarray(chunk, dtype=np.float32)
    if not len(q) or q.shape[1:] != (14,) or not np.isfinite(q).all():
        raise ValueError('expected nonempty joint sequence')
    options = [q, np.broadcast_to(start, q.shape), start + .5*(q-start)]
    return {key: options[i].copy() for key,i in zip('ABC', np.random.default_rng(seed).permutation(3))}
