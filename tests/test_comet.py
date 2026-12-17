"""Check that COMET runs with its defaults and gives a faithful embedding."""

import numpy as np
from sklearn.manifold import trustworthiness

from comet import COMET


def test_fit_transform_recovers_the_disc():
    # 1200 points drawn uniformly from a unit disc and rotated into 3-D. The disc
    # is flat, so a faithful 2-D embedding keeps local neighborhoods.
    rng = np.random.default_rng(0)
    n = 1200
    radius = np.sqrt(rng.random(n))
    angle = rng.uniform(0, 2 * np.pi, n)
    flat = np.column_stack([radius * np.cos(angle), radius * np.sin(angle), np.zeros(n)])
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    X = flat @ rotation

    Y = COMET(random_state=0).fit_transform(X)

    assert Y.shape == (n, 2)
    assert np.isfinite(Y).all()
    assert trustworthiness(X, Y, n_neighbors=15) > 0.99
