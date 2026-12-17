# COMET

[![CI](https://github.com/Nik-Tavakolian/COMET/actions/workflows/ci.yml/badge.svg)](https://github.com/Nik-Tavakolian/COMET/actions/workflows/ci.yml)
[![Paper](https://img.shields.io/badge/ICLR-2027-blue)](https://openreview.net/forum?id=8V4ajsbf8X)
[![License: GPL v3](https://img.shields.io/badge/license-GPLv3-blue)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)](pyproject.toml)

## Getting Started

COMET (Commute-Order Mapping of Expected Topology) embeds high-dimensional data
in two or three dimensions for visualization. It is described in the ICLR 2027
paper [COMET: Commute-Order Mapping of Expected Topology for Faithful Data
Visualization](https://openreview.net/forum?id=8V4ajsbf8X). It builds a
k-nearest-neighbor graph of the data and uses commute times on that graph,
which follow the manifold, to rank each point's sampled non-neighbors. Every
neighbor and non-neighbor then gets its own target probability in a
cross-entropy objective, so the repulsive forces are calibrated along with the
attractive ones. COMET scales to large datasets and is designed to be used with its
default parameters across datasets, which reduces the need for per-dataset
tuning.

### Installation

Clone the repository and install the package, which also installs its
dependencies (NumPy, SciPy, scikit-learn, Numba and PyNNDescent):

```bash
git clone https://github.com/Nik-Tavakolian/COMET.git
cd COMET
pip install .
```

COMET runs on any computer with Python 3.10 or later.

### Usage

`COMET` is a scikit-learn style estimator with the same interface as UMAP and
PaCMAP:

```python
from sklearn.datasets import make_swiss_roll

from comet import COMET

X, _ = make_swiss_roll(n_samples=4000, hole=True, noise=0.1, random_state=0)
Y = COMET(n_components=2).fit_transform(X)
```

![A swiss roll with a hole in 3-D and its COMET embedding in 2-D, colored by position along the roll](examples/swiss_roll.png)

COMET unrolls the swiss roll into a flat sheet and keeps the hole. Colors show
each point's position along the roll. To make this figure, run
[examples/swiss_roll.py](examples/swiss_roll.py) after installing with
`pip install ".[examples]"`.

`X` is an array of shape `(n_samples, n_features)` and `Y` the embedding, of
shape `(n_samples, n_components)`, with the rows in the same order. The first
call takes a few extra seconds while Numba compiles the optimizer.

As a general recommendation, use COMET with its default parameters. One
default configuration was used unchanged for every dataset in the paper. The
parameters still matter, though: the number of neighbors and of negative
samples affect the embedding, and their defaults were validated on the datasets
studied in the paper. The main parameters are:

| parameter | default | meaning |
|---|---|---|
| `n_components` | 2 | dimension of the embedding |
| `n_neighbors` | 15 | neighbors per point in the k-NN graph |
| `n_negative_samples` | 15 | non-neighbors sampled per point, also the dimension of the spectral embedding |
| `n_epochs` | 2000 | optimization epochs |
| `init` | `'spectral'` | `'spectral'` or `'pca'`; COMET switches to PCA by itself when the k-NN graph had to be bridged |
| `metric` | `'euclidean'` | distance used for the k-NN graph |
| `random_state` | `None` | seed for the graph construction and the sampling |
| `verbose` | `False` | print progress and the loss |

After fitting, the estimator also holds the k-NN graph (`graph_`), the affinity
graph (`affinity_graph_`), the spectral embedding (`spectral_embedding_`) and its
eigenvalues (`eigenvalues_`). With `save_history=True`, `history_` holds a
snapshot of the layout every `print_every` epochs, which is useful for
animations.

COMET does not embed new points into an existing embedding: `transform` raises
`NotImplementedError`, so fit on the full dataset with `fit_transform`.

**Reproducibility.** The optimizer updates the layout from several threads at
once (Hogwild-style SGD), so two runs differ slightly even with the same
`random_state`. Set `NUMBA_NUM_THREADS=1` to make a seeded run repeatable, at
the cost of speed.

## License

Copyright (C) 2026 Nik Tavakolian

COMET is free software: you can redistribute it and/or modify it under the
terms of the GNU General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version. It is distributed in the hope that it will be useful, but without any
warranty. See [LICENSE](LICENSE) for the full text.
