"""Embed a swiss roll with a hole and plot it next to its COMET embedding.

Run from the repository root after ``pip install ".[examples]"``::

    python examples/swiss_roll.py

The figure is written to ``examples/swiss_roll.png``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.datasets import make_swiss_roll
from sklearn.decomposition import PCA

from comet import COMET

X, position = make_swiss_roll(n_samples=4000, hole=True, noise=0.1, random_state=0)
Y = COMET(n_components=2, random_state=0).fit_transform(X)

# Rotate the embedding so its long side is horizontal. A rotation leaves every
# distance in the embedding unchanged; it only makes the figure easier to read.
Y = PCA(n_components=2).fit_transform(Y)

fig = plt.figure(figsize=(10, 4.4))
style = {'c': position, 'cmap': 'viridis', 's': 4, 'linewidths': 0}

ax = fig.add_subplot(1, 2, 1, projection='3d')
ax.scatter(X[:, 0], X[:, 1], X[:, 2], **style)
ax.view_init(elev=20, azim=70)
ax.set_box_aspect(None, zoom=1.2)
ax.set_axis_off()
ax.set_title('Swiss roll with a hole (3-D)')

ax = fig.add_subplot(1, 2, 2)
ax.scatter(Y[:, 0], Y[:, 1], **style)
ax.set_aspect('equal', adjustable='datalim')
ax.set_axis_off()
ax.set_title('COMET embedding (2-D)')

fig.tight_layout()
fig.savefig(
    Path(__file__).with_suffix('.png'),
    dpi=150,
    facecolor='white',
    bbox_inches='tight',
    pad_inches=0.1,
)
