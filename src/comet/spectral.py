"""Spectral embedding for COMET.

Computes the normalized graph Laplacian, extracts its bottom eigenvectors,
and rescales them into the spectral embedding used both as reference space
for negative sampling and (optionally) as the initialization of the layout.
"""

import time

import numpy as np
from scipy.sparse import csr_matrix, diags, eye
from scipy.sparse.linalg import eigsh


def normalized_symmetric_laplacian(W: csr_matrix) -> tuple[csr_matrix, np.ndarray, np.ndarray]:
    """Build the symmetric normalized Laplacian L = I - D^{-1/2} W D^{-1/2}.

    Returns:
        A tuple ``(L_sym, D, D_inv_sqrt)`` with the Laplacian, the degree
        vector, and the inverse square-root degrees.
    """
    W = W.tocsr()
    D = np.asarray(W.sum(axis=1)).ravel()

    if np.any(D <= 0):
        raise ValueError('Graph contains zero-degree nodes; cannot form normalized Laplacian.')

    D_inv_sqrt = 1.0 / np.sqrt(D)
    D_inv_sqrt_mat = diags(D_inv_sqrt)
    W_norm = D_inv_sqrt_mat @ W @ D_inv_sqrt_mat
    L_sym = eye(W.shape[0], format='csr') - W_norm

    return L_sym, D, D_inv_sqrt


def get_spectral_embedding(
    W: csr_matrix,
    s: int,
    kappa: float = 5000.0,
    verbose: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the s-dimensional spectral embedding of the affinity graph.

    Computes exactly s+1 eigenvectors to yield s non-trivial degrees of
    freedom, perfectly matching the spatial resolution to the negative
    sampling bounds. Eigenvectors are rescaled by 1/sqrt(lambda + eps),
    where eps is derived from the spectral gap and the condition bound kappa.

    Args:
        W: Symmetric weighted affinity graph.
        s: Number of non-trivial embedding dimensions (= negative samples).
        kappa: Condition-number bound controlling the regularization eps.
        verbose: Print solver timing and the chosen eps.

    Returns:
        A tuple ``(B, eigenvalues)`` with the (n, s) embedding and the
        corresponding non-trivial eigenvalues.
    """
    n = W.shape[0]

    target_l = s + 1
    if target_l >= n:
        target_l = n - 1

    L_sym, _, D_inv_sqrt = normalized_symmetric_laplacian(W)

    t0 = time.perf_counter()
    eigenvalues, eigenvectors = eigsh(
        L_sym.astype(np.float64),
        k=target_l,
        which='SA',
        tol=1e-7,
        v0=np.linspace(1.0, 2.0, n),
    )

    total_time = time.perf_counter() - t0
    if verbose:
        print(f'EIGSH solved for l={target_l} in {total_time:.4f} seconds')

    order = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    # Regularization derived from the spectral gap and the bound kappa
    lambda_2 = eigenvalues[1]
    eps = max(0.0, (2.0 - kappa * lambda_2) / (kappa - 1.0))

    # Drop the trivial first eigenvalue/vector
    eigenvalues = eigenvalues[1:]
    U = eigenvectors[:, 1:]

    if verbose:
        print('eps', eps)

    inv_eigenvalues = 1.0 / (eigenvalues + eps) ** (1 / 2)
    B = D_inv_sqrt.reshape(-1, 1) * (U * inv_eigenvalues)

    return B, eigenvalues


def normalize_embedding(B: np.ndarray, W: csr_matrix) -> np.ndarray:
    """Rescale an embedding so the median graph-edge length equals 1."""
    rows, cols = W.nonzero()
    mask = rows < cols
    dists = np.linalg.norm(B[rows[mask]] - B[cols[mask]], axis=1)
    scale = np.median(dists)
    if scale <= 1e-12:
        raise ValueError('Median edge distance is too close to zero; cannot normalize embedding.')
    return B / scale


def axis_dominated(Y0: np.ndarray, cutoff: float = 7.0) -> bool:
    """True if any axis is stretched by a few isolated points."""
    return any((v.max() - v.min()) / v.std() > cutoff for v in Y0.T)
