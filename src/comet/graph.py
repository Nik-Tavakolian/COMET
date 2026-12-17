"""Graph construction for COMET.

Builds a symmetrized k-nearest-neighbor distance graph from the input data,
bridges disconnected components so the graph is globally connected, and
converts distances into similarities to form a symmetric weighted graph.
"""

import numpy as np
import pynndescent
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.neighbors import NearestNeighbors


def bridge_disconnected_components(
    X: np.ndarray,
    A_sym: csr_matrix,
    n_comp: int,
    labels: np.ndarray,
    dist_metric: str = 'euclidean',
    unweighted: bool = False,
    verbose: bool = True,
) -> csr_matrix:
    """Connect the components of a disconnected k-NN graph.

    For every component, the single shortest edge to any point outside the
    component is added. This is repeated until only one component remains,
    which approximates a minimum-spanning-tree style bridging.

    Args:
        X: Data matrix of shape (n_samples, n_features).
        A_sym: Symmetrized k-NN distance graph.
        n_comp: Number of connected components in ``A_sym``.
        labels: Component label per node, as returned by ``connected_components``.
        dist_metric: Metric used to find the bridging edges.
        unweighted: If True, bridging edges get weight 1 instead of distance.
        verbose: Print progress information.

    Returns:
        A globally connected copy of ``A_sym`` with bridging edges added.
    """
    if verbose:
        print(f'Graph disconnected ({n_comp} components). Bridging via spatial trees...')

    n = X.shape[0]
    current_A_sym = A_sym.copy()
    current_n_comp = n_comp
    current_labels = labels

    iteration = 1
    while current_n_comp > 1:
        if verbose:
            print(f'  Iteration {iteration}: {current_n_comp} components remaining...')

        new_rows, new_cols, new_data = [], [], []
        seen_edges = set()

        for comp_id in range(current_n_comp):
            in_comp = current_labels == comp_id

            idx_in = np.where(in_comp)[0]
            idx_out = np.where(~in_comp)[0]

            # Strict 0-sample safety gate for both sides of the bridge
            if len(idx_in) == 0 or len(idx_out) == 0:
                continue

            X_in = X[in_comp]
            X_out = X[~in_comp]

            # Shortest edge from this component to the rest of the graph
            nn = NearestNeighbors(n_neighbors=1, metric=dist_metric).fit(X_out)
            distances, neighbors = nn.kneighbors(X_in)

            distances = distances.ravel()
            neighbors = neighbors.ravel()

            min_idx = np.argmin(distances)
            best_u = idx_in[min_idx]
            best_v = idx_out[neighbors[min_idx]]
            best_dist = distances[min_idx]

            edge = (min(best_u, best_v), max(best_u, best_v))

            if edge not in seen_edges:
                seen_edges.add(edge)

                new_rows.extend([edge[0], edge[1]])
                new_cols.extend([edge[1], edge[0]])

                weight = 1 if unweighted else best_dist
                new_data.extend([weight, weight])

        bridging_edges = coo_matrix((new_data, (new_rows, new_cols)), shape=(n, n)).tocsr()
        current_A_sym = current_A_sym + bridging_edges

        if unweighted:
            current_A_sym.data = np.ones_like(current_A_sym.data)

        current_n_comp, current_labels = connected_components(
            csgraph=current_A_sym, directed=False, return_labels=True
        )
        iteration += 1

    if verbose:
        print('Components successfully bridged. Graph is now globally connected.')

    return current_A_sym


def X_to_KNN_graph(
    X: np.ndarray,
    k: int = 15,
    dist_metric: str = 'euclidean',
    seed: int | None = None,
    verbose: bool = False,
) -> tuple[csr_matrix, int, bool, np.ndarray]:
    """Construct a symmetrized k-NN distance graph.

    Uses PyNNDescent (approximate) for large inputs and scikit-learn (exact)
    otherwise. If the resulting graph is disconnected, components are bridged
    with minimum-distance edges.

    Returns:
        A tuple ``(A_sym, k, bridged, knn_indices)`` where ``A_sym`` is the
        symmetric distance graph, ``k`` is the neighbor count used, ``bridged``
        indicates whether bridging edges were added, and ``knn_indices`` is the
        (n, k) array of each node's OWN k nearest neighbors, ordered by
        increasing distance. Note that ``knn_indices`` reflects the directed
        k-NN relation only: it excludes reverse-k-NN edges introduced by
        symmetrization and any edges added by bridging, both of which appear in
        ``A_sym`` but do not make a node one of the k nearest.
    """
    n = X.shape[0]
    p = X.shape[1]

    if n + p > 20000:
        if verbose:
            print(f'Building base approximate k-NN graph at k={k} using PyNNDescent...')

        index = pynndescent.NNDescent(
            X, n_neighbors=k + 1, metric=dist_metric, random_state=seed, n_jobs=-1
        )
        knn_indices, knn_distances = index.neighbor_graph

        # Drop the self-neighbor in the first column
        knn_indices = knn_indices[:, 1:]
        knn_distances = knn_distances[:, 1:]

        rows = np.repeat(np.arange(n), k)
        cols = knn_indices.ravel()
        data = knn_distances.ravel()
        A = csr_matrix((data, (rows, cols)), shape=(n, n))

    else:
        if verbose:
            print(f'Building base exact k-NN graph at k={k} using Scikit-Learn...')

        # NearestNeighbors rather than kneighbors_graph: the latter returns the
        # graph but discards the neighbor indices, which are needed downstream.
        nn = NearestNeighbors(n_neighbors=k + 1, metric=dist_metric).fit(X)
        knn_distances, knn_indices = nn.kneighbors(X)

        # Drop the self-neighbor in the first column
        knn_indices = knn_indices[:, 1:]
        knn_distances = knn_distances[:, 1:]

        rows = np.repeat(np.arange(n), k)
        cols = knn_indices.ravel()
        data = knn_distances.ravel()
        A = csr_matrix((data, (rows, cols)), shape=(n, n))

    A_sym = A.maximum(A.T).tocsr()

    # Check connectivity on the unweighted structure of the graph
    A_unw = A_sym.copy()
    A_unw.data[:] = 1.0
    n_comp, labels = connected_components(A_unw, directed=False, return_labels=True)

    if n_comp == 1:
        if verbose:
            print('Graph is already fully connected.')
        return A_sym, k, False, knn_indices

    A_bridged = bridge_disconnected_components(
        X, A_sym, n_comp, labels, dist_metric=dist_metric, verbose=verbose
    )

    return A_bridged, k, True, knn_indices


def assign_edge_weights(A: csr_matrix) -> csr_matrix:
    """Convert a k-NN distance graph into a symmetric weighted affinity graph.

    Each row's distances are rescaled by the row's local scale
    (mean minus min) before applying an exponential kernel, and the result
    is symmetrized via the elementwise geometric mean.
    """
    A = A.tocsr()
    n = A.shape[0]
    indptr, indices, data = A.indptr, A.indices, A.data

    row_counts = np.diff(indptr)
    row_sums = np.add.reduceat(data, indptr[:-1])
    row_means = row_sums / np.maximum(row_counts, 1)
    row_mins = np.minimum.reduceat(data, indptr[:-1])

    mean_rep = np.repeat(row_means, row_counts)
    min_rep = np.repeat(row_mins, row_counts)

    denom = mean_rep - min_rep
    denom = np.where(denom > 1e-12, denom, 1e-12)
    weights_data = np.exp(-(data - min_rep) / denom)

    W = csr_matrix((weights_data, indices, indptr), shape=(n, n))

    # Symmetrize: geometric mean of the two directed weights
    S = W.multiply(W.T)
    S.data = np.sqrt(S.data)

    return S.tocsr()
