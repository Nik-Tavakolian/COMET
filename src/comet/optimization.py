"""Layout optimization for COMET.

Contains the Numba-accelerated kernels (negative sampling, Hogwild-style SGD
step, loss evaluation), the learning-rate/momentum schedules, and the main
training loop that iteratively refines the low-dimensional layout.
"""

import numba as nb
import numpy as np
from scipy.sparse import csr_matrix


def precompute_target_probabilities(n: int, k: int, s: int) -> np.ndarray:
    """Precompute a single 1D prototype row of target probabilities.

    The first k entries correspond to the (positive) graph neighbors and the
    remaining s entries to distance-ranked negative samples.
    """
    sigma = k + (n - k) / (s + 1)

    pos_ranks = np.arange(1, k + 1)
    span = n - k
    neg_ranks = k + np.arange(1, s + 1) * span / (s + 1)

    all_ranks = np.concatenate([pos_ranks, neg_ranks])
    P_row = 1.0 / np.square(1.0 + all_ranks * (1.0 / (2.0 * sigma)))

    return P_row


def precompute_topk_neighbors(S: csr_matrix, knn_indices: np.ndarray) -> np.ndarray:
    """Order each node's own k nearest neighbors by decreasing symmetric weight.

    The set is fixed by the directed k-NN relation (``knn_indices``); the
    symmetric weight only determines the order within it, demoting edges that
    are not reciprocated. Reverse-k-NN and bridging edges present in S are
    deliberately not included: they make a node adjacent, not one of the k
    nearest, and are therefore eligible to be drawn as non-neighbors.
    """
    S = S.tocsr()
    S.sort_indices()
    n, k = knn_indices.shape
    out = np.empty((n, k), dtype=np.int64)

    indptr, indices, data = S.indptr, S.indices, S.data

    for i in range(n):
        start, end = indptr[i], indptr[i + 1]
        cols = knn_indices[i]

        # Locate the k columns within row i. S carries the union sparsity
        # pattern, which contains every directed k-NN edge, so each column is
        # present; the check guards against a dropped explicit zero.
        pos = start + np.searchsorted(indices[start:end], cols)
        if not np.array_equal(indices[pos], cols):
            raise ValueError(f'Row {i}: a k-NN edge is missing from the affinity graph.')

        out[i] = cols[np.argsort(-data[pos])]

    return out


@nb.njit(parallel=True)
def set_numba_seed(seed: int) -> None:
    for t in nb.prange(nb.get_num_threads()):
        np.random.seed(seed + t)


@nb.njit(parallel=True, fastmath=True)
def update_J_in_place(
    J: np.ndarray,
    B: np.ndarray,
    n: int,
    k: int,
    s: int,
    topk_neighbors: np.ndarray,
    work_nodes: np.ndarray,
    work_dists: np.ndarray,
) -> None:
    """Resample the per-node interaction list J in place.

    For each node, J holds its k positive neighbors followed by s negatives
    drawn uniformly from the n - k - 1 nodes that are neither the anchor nor
    among its own k nearest, sorted by squared distance in the spectral
    embedding B so they align with the ranked target probabilities. The pool is
    therefore the same size for every node regardless of its degree, which is
    what makes the expected-rank formula exact.
    """
    d_dim = B.shape[1]

    for i in nb.prange(n):
        # Exclude only the node's own k nearest, not the full union neighborhood
        neigh = topk_neighbors[i]

        sampled_nodes = work_nodes[i]
        sampled_dists = work_dists[i]

        # Rejection-sample s distinct negatives: not self, not a neighbor
        chosen_count = 0
        while chosen_count < s:
            cand = np.random.randint(0, n)

            if cand == i:
                continue

            is_neigh = False
            for j in range(len(neigh)):
                if neigh[j] == cand:
                    is_neigh = True
                    break
            if is_neigh:
                continue

            is_chosen = False
            for j in range(chosen_count):
                if sampled_nodes[j] == cand:
                    is_chosen = True
                    break
            if is_chosen:
                continue

            r2 = 0.0
            for dim in range(d_dim):
                diff = B[i, dim] - B[cand, dim]
                r2 += diff * diff

            sampled_nodes[chosen_count] = cand
            sampled_dists[chosen_count] = r2
            chosen_count += 1

        # Insertion sort of the negatives by spectral distance
        for j in range(1, s):
            key_dist = sampled_dists[j]
            key_node = sampled_nodes[j]
            prev = j - 1
            while prev >= 0 and sampled_dists[prev] > key_dist:
                sampled_dists[prev + 1] = sampled_dists[prev]
                sampled_nodes[prev + 1] = sampled_nodes[prev]
                prev -= 1
            sampled_dists[prev + 1] = key_dist
            sampled_nodes[prev + 1] = key_node

        base_idx = i * (k + s)
        for j in range(k):
            J[base_idx + j] = topk_neighbors[i, j]
        for j in range(s):
            J[base_idx + k + j] = sampled_nodes[j]


@nb.njit(nogil=True, parallel=True, fastmath=True)
def sgd_step(
    Y: np.ndarray,
    J: np.ndarray,
    P_row: np.ndarray,
    lr: float,
    n: int,
    k: int,
    s: int,
    work_y: np.ndarray,
) -> np.ndarray:
    """One Hogwild-style SGD epoch over all nodes and their interactions.

    Gradients of the cross-entropy between target probabilities P_row and
    the Cauchy similarity q = 1/(1+r^2) are applied symmetrically to both
    endpoints, with per-dimension gradient clipping at +-4.
    """
    d_dim = Y.shape[1]

    for i in nb.prange(n):
        # L1 cache workspace: operate on a local copy of y_i
        y_i = work_y[i]
        for d in range(d_dim):
            y_i[d] = Y[i, d]

        base_idx = i * (k + s)

        for step in range(k + s):
            j = J[base_idx + step]
            p_val = P_row[step]

            r2 = 0.0
            for d in range(d_dim):
                diff = y_i[d] - Y[j, d]
                r2 += diff * diff

            q = 1.0 / (1.0 + r2)

            if q < 1e-12:
                q = 1e-12
            elif q > 1.0 - 1e-12:
                q = 1.0 - 1e-12

            coef = 2.0 * (p_val - q) * q / (1.0 - q)

            for d in range(d_dim):
                g = coef * (y_i[d] - Y[j, d])

                if g > 4:
                    g = 4
                elif g < -4:
                    g = -4

                step_val = lr * g
                y_i[d] -= step_val
                Y[j, d] += step_val

        # Write back to RAM once per node
        for d in range(d_dim):
            Y[i, d] = y_i[d]

    return Y


@nb.njit(parallel=True, fastmath=True)
def edge_loss(Y: np.ndarray, J: np.ndarray, P_row: np.ndarray, n: int, k: int, s: int) -> float:
    """Mean cross-entropy loss over all sampled interactions."""
    M = n * (k + s)
    total_loss = 0.0
    d_dim = Y.shape[1]

    for i in nb.prange(n):
        base_idx = i * (k + s)
        for step in range(k + s):
            j = J[base_idx + step]
            p_val = P_row[step]

            r2 = 0.0
            for d in range(d_dim):
                diff = Y[i, d] - Y[j, d]
                r2 += diff * diff

            q = 1.0 / (1.0 + r2)
            if q < 1e-12:
                q = 1e-12
            elif q > 1.0 - 1e-12:
                q = 1.0 - 1e-12

            loss = -p_val * np.log(q) - (1.0 - p_val) * np.log(1.0 - q)
            total_loss += loss

    return total_loss / M


def get_momentum_t(m0: float, epoch: int, epochs: int, max_momentum: float = 0.8) -> float:
    """Linearly ramp momentum from m0 to max_momentum over training."""
    return m0 + (max_momentum - m0) * (epoch / epochs)


def get_lr_t(lr0: float, epoch: int, epochs: int, min_lr: float = 0.0) -> float:
    """Linearly decay the learning rate from lr0 to min_lr over training."""
    frac = max(0.0, 1.0 - epoch / epochs)
    return min_lr + (lr0 - min_lr) * frac


def train(
    Y: np.ndarray,
    B: np.ndarray,
    s: int,
    n: int,
    k: int,
    topk_neighbors: np.ndarray,
    P_row: np.ndarray,
    epochs: int = 2000,
    lr0: float = 2.0,
    momentum0: float = 0.5,
    print_every: int = 100,
    resample_every: int = 10,
    verbose: bool = False,
    seed: int | None = None,
    save_history: bool = True,
) -> tuple[np.ndarray, list[tuple[int, np.ndarray]]]:
    """Optimize the layout Y with resampled negatives and heavy-ball momentum.

    Args:
        Y: Initial layout of shape (n, d); optimized in place and returned.
        B: Spectral embedding used to rank the negative samples.
        s, n, k: Negative-sample count, node count, and neighbor count.
        topk_neighbors: Precomputed (n, k) array of strongest neighbors.
        P_row: Prototype row of target probabilities of length k + s.
        epochs: Number of SGD epochs.
        lr0: Initial learning rate (linearly decayed to 0).
        momentum0: Initial momentum (linearly ramped to 0.8).
        print_every: Interval (in epochs) for logging / history snapshots.
        resample_every: Interval (in epochs) for resampling negatives.
        verbose: Print the loss at each logging interval.
        seed: Seed for the sampling RNG.
        save_history: Keep snapshots of Y for animation/inspection.

    Returns:
        A tuple ``(Y, history)`` with the final layout and the list of
        ``(epoch, Y_snapshot)`` pairs (empty if ``save_history`` is False).
    """
    rng = np.random.default_rng(seed)
    history: list[tuple[int, np.ndarray]] = []
    if save_history:
        history.append((0, Y.copy()))

    # Preallocated buffers reused across epochs
    J_static = np.empty(n * (k + s), dtype=np.int64)
    work_nodes = np.empty((n, s), dtype=np.int64)
    work_dists = np.empty((n, s), dtype=np.float64)
    work_y = np.empty((n, Y.shape[1]), dtype=np.float64)

    # Heavy-ball momentum buffers
    Y_prev = np.empty_like(Y)
    V = np.zeros_like(Y)

    set_numba_seed(int(rng.integers(0, 2**31 - 1)))

    for epoch in range(1, epochs + 1):
        lr_t = get_lr_t(lr0, epoch, epochs=epochs)
        momentum_t = get_momentum_t(momentum0, epoch, epochs)

        if epoch == 1 or epoch % resample_every == 0:
            set_numba_seed(int(rng.integers(0, 2**31 - 1)))
            update_J_in_place(J_static, B, n, k, s, topk_neighbors, work_nodes, work_dists)

        # Hogwild pass, then epoch-level heavy-ball momentum
        Y_prev[:] = Y
        Y = sgd_step(Y, J_static, P_row, lr_t, n, k, s, work_y)  # in place
        if momentum_t > 0.0:
            V *= momentum_t
            V += Y - Y_prev  # V = mu*V + delta_Y
            Y[:] = Y_prev + V  # Y = Y_prev + V

        if epoch % print_every == 0 or epoch == 1 or epoch == epochs:
            if save_history:
                history.append((epoch, Y.copy()))
            if verbose:
                L = edge_loss(Y, J_static, P_row, n, k, s)
                print(
                    f'epoch {epoch:4d} | loss {L:.6f} | lr {lr_t:.6f} | momentum {momentum_t:.6f}'
                )

    return Y, history
