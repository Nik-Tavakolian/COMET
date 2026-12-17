"""COMET estimator.

Provides ``fit_visualization``, the functional end-to-end pipeline
(graph -> affinities -> spectral embedding -> optimized layout), and the
``COMET`` class, a scikit-learn style wrapper with the same interface as
UMAP / PaCMAP (``fit`` / ``fit_transform``).
"""

import numpy as np
from sklearn.base import BaseEstimator

from .graph import X_to_KNN_graph, assign_edge_weights
from .optimization import (
    precompute_target_probabilities,
    precompute_topk_neighbors,
    train,
)
from .spectral import axis_dominated, get_spectral_embedding, normalize_embedding


def fit_visualization(
    X: np.ndarray,
    d: int = 2,
    k: int = 15,
    s: int = 15,
    kappa: float = 5000.0,
    epochs: int = 2000,
    lr0: float = 2.0,
    print_every: int = 100,
    resample_every: int = 10,
    seed: int | None = None,
    dist_metric: str = 'euclidean',
    pca_init: bool = False,
    save_history: bool = True,
    verbose: bool = False,
) -> tuple[np.ndarray, dict, list]:
    """Run the full COMET pipeline on a data matrix.

    Args:
        X: Data matrix of shape (n_samples, n_features).
        d: Output dimensionality of the visualization.
        k: Number of nearest neighbors for the graph.
        s: Number of negative samples (also the spectral dimensionality).
        kappa: Condition bound used to regularize the spectral embedding.
        epochs: Number of SGD epochs.
        lr0: Initial learning rate.
        print_every: Logging / snapshot interval in epochs.
        resample_every: Negative-resampling interval in epochs.
        seed: Random seed for reproducibility.
        dist_metric: Distance metric for the k-NN graph.
        pca_init: Initialize the layout with PCA instead of the spectral
            embedding. Forced on when the graph needed bridging.
        save_history: Keep layout snapshots for animation/inspection.
        verbose: Print progress information.

    Returns:
        A tuple ``(Y, info, history)`` with the (n, d) layout, a dict of
        intermediate objects (graphs, spectral embedding, eigenvalues, ...),
        and the list of layout snapshots.
    """
    n = X.shape[0]
    if n <= k + s + 1:
        raise ValueError(
            f'COMET needs more than k + s + 1 = {k + s + 1} samples '
            f'(n_neighbors + n_negative_samples + 1), got {n}.'
        )

    # 1. Build the symmetric k-NN graph and turn distances into affinities
    A_sym, k, bridge_edges, knn_idx = X_to_KNN_graph(
        X, k=k, dist_metric=dist_metric, seed=seed, verbose=verbose
    )
    S = assign_edge_weights(A_sym)

    # 2. Spectral embedding used for negative-sample ranking (and init)
    B, eigenvalues = get_spectral_embedding(S, s=s, kappa=kappa, verbose=verbose)
    B = normalize_embedding(B, A_sym)

    # 3. Precompute the static parts of the objective
    topk_neighbors = precompute_topk_neighbors(S, knn_idx)
    P_row = precompute_target_probabilities(n, k, s)

    # 4. Initialize the layout (PCA if requested or if the graph was bridged,
    #    since the spectral init is unreliable on bridged graphs)
    if bridge_edges or pca_init or d > s or axis_dominated(B[:, :d]):
        if verbose:
            print('PCA initialization')
        from sklearn.decomposition import PCA

        Y0 = PCA(n_components=d, random_state=seed).fit_transform(X.astype(np.float64))
        Y0 = normalize_embedding(Y0, A_sym)
    else:
        Y0 = B[:, :d].copy()

    # 5. Optimize the layout
    Y, hist = train(
        Y0,
        B,
        s,
        n,
        k,
        topk_neighbors,
        P_row,
        epochs=epochs,
        lr0=lr0,
        print_every=print_every,
        resample_every=resample_every,
        verbose=verbose,
        seed=seed,
        save_history=save_history,
    )

    info = {
        'A_sym': A_sym,
        'knn_indices': knn_idx,
        'S': S,
        'B': B,
        'eigenvalues': eigenvalues,
        'k': k,
        'topk_neighbors': topk_neighbors,
    }
    return Y, info, hist


class COMET(BaseEstimator):
    """COMET: spectrally-guided visualization of high-dimensional data.

    Scikit-learn style estimator with the same usage pattern as UMAP and
    PaCMAP::

        from comet import COMET

        reducer = COMET(n_components=2, random_state=42)
        Y = reducer.fit_transform(X)

    Parameters
    ----------
    n_components : int
        Dimensionality of the output layout (usually 2).
    n_neighbors : int
        Number of nearest neighbors used to build the graph.
    n_negative_samples : int
        Number of negative samples per node; also sets the dimensionality
        of the spectral embedding.
    kappa : float
        Condition bound used to regularize the spectral embedding.
    n_epochs : int
        Number of SGD epochs.
    learning_rate : float
        Initial learning rate (linearly decayed to zero).
    metric : str
        Distance metric for the k-NN graph.
    init : str
        Layout initialization, "spectral" or "pca". Falls back to PCA
        automatically when the k-NN graph required bridging.
    resample_every : int
        Interval (in epochs) at which negatives are resampled.
    print_every : int
        Interval (in epochs) for logging and history snapshots.
    save_history : bool
        Keep intermediate layouts in ``history_`` (useful for animations).
    random_state : int or None
        Seed for reproducibility.
    verbose : bool
        Print progress information.

    Attributes
    ----------
    embedding_ : np.ndarray of shape (n_samples, n_components)
        The optimized layout after calling ``fit``.
    graph_ : scipy.sparse.csr_matrix
        The symmetric k-NN distance graph.
    affinity_graph_ : scipy.sparse.csr_matrix
        The weighted affinity graph.
    spectral_embedding_ : np.ndarray
        The spectral embedding used to guide negative sampling.
    eigenvalues_ : np.ndarray
        Non-trivial Laplacian eigenvalues.
    history_ : list of (epoch, np.ndarray)
        Layout snapshots taken during optimization.
    """

    def __init__(
        self,
        n_components: int = 2,
        n_neighbors: int = 15,
        n_negative_samples: int = 15,
        kappa: float = 5000.0,
        n_epochs: int = 2000,
        learning_rate: float = 2.0,
        metric: str = 'euclidean',
        init: str = 'spectral',
        resample_every: int = 10,
        print_every: int = 100,
        save_history: bool = False,
        random_state: int | None = None,
        verbose: bool = False,
    ):
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.n_negative_samples = n_negative_samples
        self.kappa = kappa
        self.n_epochs = n_epochs
        self.learning_rate = learning_rate
        self.metric = metric
        self.init = init
        self.resample_every = resample_every
        self.print_every = print_every
        self.save_history = save_history
        self.random_state = random_state
        self.verbose = verbose

    def fit(self, X: np.ndarray, y: object = None) -> 'COMET':
        """Fit the visualization to X. y is ignored (kept for API parity)."""
        if self.init not in ('spectral', 'pca'):
            raise ValueError(f"init must be 'spectral' or 'pca', got {self.init!r}")

        X = np.asarray(X, dtype=np.float64)

        Y, info, hist = fit_visualization(
            X,
            d=self.n_components,
            k=self.n_neighbors,
            s=self.n_negative_samples,
            kappa=self.kappa,
            epochs=self.n_epochs,
            lr0=self.learning_rate,
            print_every=self.print_every,
            resample_every=self.resample_every,
            seed=self.random_state,
            dist_metric=self.metric,
            pca_init=(self.init == 'pca'),
            save_history=self.save_history,
            verbose=self.verbose,
        )

        self.embedding_ = Y
        self.graph_ = info['A_sym']
        self.affinity_graph_ = info['S']
        self.spectral_embedding_ = info['B']
        self.eigenvalues_ = info['eigenvalues']
        self.history_ = hist

        return self

    def fit_transform(self, X: np.ndarray, y: object = None) -> np.ndarray:
        """Fit the visualization to X and return the embedding."""
        self.fit(X, y)
        return self.embedding_

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Not supported: COMET has no out-of-sample extension yet."""
        raise NotImplementedError(
            'COMET does not support transforming unseen data. '
            'Use fit_transform on the full dataset instead.'
        )
