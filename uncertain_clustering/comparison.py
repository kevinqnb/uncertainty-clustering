"""Metrics for comparing clustering results to ground truth."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def centroid_distance(
    C: np.ndarray,
    C_prime: np.ndarray,
    X_aug: np.ndarray,
) -> float:
    """Normalized centroid distance between two sets of cluster centers.

    Uses optimal bipartite matching (Hungarian algorithm) to align the two
    sets of centers, then normalizes by the sum of maximum per-center
    distances to any point in X_aug.

    Parameters
    ----------
    C : np.ndarray of shape (k, n_features)
        Ground-truth cluster centers.
    C_prime : np.ndarray of shape (k, n_features)
        Predicted cluster centers.
    X_aug : np.ndarray of shape (n_points, n_features)
        The full augmented dataset (used for normalization).

    Returns
    -------
    float
        Normalized centroid distance in [0, 1].  Lower is better; 0 means
        perfect centroid recovery.
    """
    cost_matrix = cdist(C, C_prime, metric="euclidean")
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    matched_cost = cost_matrix[row_ind, col_ind].sum()

    # Normalization: sum of max distance from each center in C to any point
    dists_to_data = cdist(C, X_aug, metric="euclidean")  # (k, n_points)
    normalization = dists_to_data.max(axis=1).sum()

    if normalization < 1e-12:
        return 0.0

    return float(matched_cost / normalization)


def pairwise_distance(
    labels_true: np.ndarray,
    labels_pred: np.ndarray,
    real_mask: np.ndarray,
) -> float:
    """Normalized pairwise disagreement between two label assignments.

    Restricted to ground-truth (real) points only.  For each pair of real
    points, counts a disagreement when one labeling puts them in the same
    cluster and the other does not.

    Parameters
    ----------
    labels_true : np.ndarray of shape (n_aug,)
        Ground-truth cluster labels for the augmented dataset.
    labels_pred : np.ndarray of shape (n_aug,)
        Predicted cluster labels for the augmented dataset.
    real_mask : np.ndarray of shape (n_aug,), dtype bool
        True for original real points, False for noise.

    Returns
    -------
    float
        Normalized pairwise disagreement in [0, 1].  Lower is better; 0
        means complete agreement on all pairs.
    """
    lt = labels_true[real_mask]
    lp = labels_pred[real_mask]
    n_real = lt.shape[0]

    if n_real < 2:
        return 0.0

    # Pairwise same-cluster indicators
    same_true = (lt[:, None] == lt[None, :])   # (n_real, n_real)
    same_pred = (lp[:, None] == lp[None, :])   # (n_real, n_real)

    # Symmetric difference: XOR on the upper triangle
    disagreements = np.logical_xor(same_true, same_pred)
    upper = np.triu(disagreements, k=1)
    n_disagree = upper.sum()

    n_pairs = n_real * (n_real - 1) // 2
    return float(n_disagree / n_pairs)
