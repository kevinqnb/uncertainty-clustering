"""Weighted and unweighted k-means clustering wrappers."""

from __future__ import annotations

import numpy as np
from numpy.random import Generator
from sklearn.cluster import KMeans


def cluster_ground_truth(
    X: np.ndarray,
    n_clusters: int,
    random_state: int | Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit k-means on X without sample weights.

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
        Data to cluster.
    n_clusters : int
        Number of clusters.
    random_state : int, Generator, or None
        Seed for reproducibility.

    Returns
    -------
    labels : np.ndarray of shape (n_samples,)
        Cluster assignment for each point.
    centers : np.ndarray of shape (n_clusters, n_features)
        Cluster centroids.
    """
    seed = _extract_seed(random_state)
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init="auto")
    km.fit(X)
    return km.labels_, km.cluster_centers_


def weighted_kmeans(
    X: np.ndarray,
    n_clusters: int,
    weights: np.ndarray,
    random_state: int | Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit k-means on X with per-sample weights.

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
        Data to cluster.
    n_clusters : int
        Number of clusters.
    weights : np.ndarray of shape (n_samples,)
        Non-negative sample weights.
    random_state : int, Generator, or None
        Seed for reproducibility.

    Returns
    -------
    labels : np.ndarray of shape (n_samples,)
        Cluster assignment for each point.
    centers : np.ndarray of shape (n_clusters, n_features)
        Cluster centroids.
    """
    seed = _extract_seed(random_state)
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init="auto")
    km.fit(X, sample_weight=weights)
    return km.labels_, km.cluster_centers_


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _extract_seed(random_state: int | Generator | None) -> int | None:
    if random_state is None:
        return None
    if isinstance(random_state, int):
        return random_state
    return int(random_state.integers(0, 2**31 - 1))
