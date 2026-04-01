"""Synthetic data and noise generation for uncertain clustering experiments."""

from __future__ import annotations

import numpy as np
from numpy.random import Generator
from sklearn.datasets import make_blobs


def generate_ground_truth(
    n_samples: int,
    n_features: int,
    n_clusters: int,
    random_state: int | Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate ground-truth clustered data using isotropic Gaussian blobs.

    Parameters
    ----------
    n_samples : int
        Number of data points to generate.
    n_features : int
        Dimensionality of each data point.
    n_clusters : int
        Number of clusters (blob centers).
    random_state : int, Generator, or None
        Seed or RNG for reproducibility.

    Returns
    -------
    X : np.ndarray of shape (n_samples, n_features)
        Data matrix.
    y : np.ndarray of shape (n_samples,)
        Integer cluster labels in [0, n_clusters).
    """
    seed = _extract_seed(random_state)
    X, y = make_blobs(
        n_samples=n_samples,
        n_features=n_features,
        centers=n_clusters,
        random_state=seed,
    )
    return X, y


def assign_existence_probabilities(
    n_points: int,
    lambda_param: float = 5.0,
    random_state: int | Generator | None = None,
) -> np.ndarray:
    """Assign existence probabilities via an exponential transform of Uniform draws.

    Draws u ~ Uniform(0, 1) and returns p = 1 - exp(-lambda_param * u), so
    scores are concentrated near 1 for large lambda and near 0 for small lambda.

    Parameters
    ----------
    n_points : int
        Number of probabilities to generate.
    lambda_param : float
        Rate parameter controlling distribution skew.
    random_state : int, Generator, or None
        Seed or RNG for reproducibility.

    Returns
    -------
    scores : np.ndarray of shape (n_points,)
        Existence probabilities in (0, 1).
    """
    rng = _to_rng(random_state)
    u = rng.uniform(0.0, 1.0, size=n_points)
    return 1.0 - np.exp(-lambda_param * u)


def generate_calibrated_noise(
    X: np.ndarray,
    real_scores: np.ndarray,
    n_bins: int = 10,
    random_state: int | Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate calibrated noise points that match the real-score histogram.

    For each probability bin, the bin center represents the expected fraction
    of real points among all points whose score falls in that bin.  We
    back-calculate how many noise points are needed to achieve that fraction
    and sample them uniformly inside the data's bounding box (padded by 2 std).

    Parameters
    ----------
    X : np.ndarray of shape (n_real, n_features)
        Real data matrix.
    real_scores : np.ndarray of shape (n_real,)
        Existence probabilities of the real points.
    n_bins : int
        Number of equal-width bins over [0, 1].
    random_state : int, Generator, or None
        Seed or RNG for reproducibility.

    Returns
    -------
    noise_points : np.ndarray of shape (n_noise, n_features)
        Uniformly sampled noise points.
    noise_scores : np.ndarray of shape (n_noise,)
        Existence probabilities assigned to noise points.
    """
    rng = _to_rng(random_state)
    n_features = X.shape[1]

    lo = X.min(axis=0) - 2.0 * X.std(axis=0)
    hi = X.max(axis=0) + 2.0 * X.std(axis=0)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    all_noise_points: list[np.ndarray] = []
    all_noise_scores: list[np.ndarray] = []

    for i in range(n_bins):
        target_fraction = bin_centers[i]
        if target_fraction < 0.05:
            continue

        mask = (real_scores >= bin_edges[i]) & (real_scores < bin_edges[i + 1])
        n_real_in_bin = int(mask.sum())

        expected_total = n_real_in_bin / target_fraction
        n_noise_in_bin = max(0, int(round(expected_total - n_real_in_bin)))

        if n_noise_in_bin == 0:
            continue

        noise_pts = rng.uniform(lo, hi, size=(n_noise_in_bin, n_features))
        noise_sc = rng.uniform(bin_edges[i], bin_edges[i + 1], size=n_noise_in_bin)

        all_noise_points.append(noise_pts)
        all_noise_scores.append(noise_sc)

    if all_noise_points:
        noise_points = np.vstack(all_noise_points)
        noise_scores = np.concatenate(all_noise_scores)
    else:
        noise_points = np.empty((0, n_features))
        noise_scores = np.empty(0)

    return noise_points, noise_scores


def build_augmented_dataset(
    X: np.ndarray,
    real_scores: np.ndarray,
    noise_points: np.ndarray,
    noise_scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate real and noise data into a single augmented dataset.

    Parameters
    ----------
    X : np.ndarray of shape (n_real, n_features)
        Real data points.
    real_scores : np.ndarray of shape (n_real,)
        Existence probabilities of real points.
    noise_points : np.ndarray of shape (n_noise, n_features)
        Noise data points.
    noise_scores : np.ndarray of shape (n_noise,)
        Existence probabilities of noise points.

    Returns
    -------
    X_aug : np.ndarray of shape (n_real + n_noise, n_features)
        Concatenated data matrix.
    scores_aug : np.ndarray of shape (n_real + n_noise,)
        Concatenated existence probabilities.
    is_real : np.ndarray of shape (n_real + n_noise,), dtype bool
        True for real points, False for noise.
    """
    if noise_points.shape[0] > 0:
        X_aug = np.vstack([X, noise_points])
        scores_aug = np.concatenate([real_scores, noise_scores])
    else:
        X_aug = X.copy()
        scores_aug = real_scores.copy()

    is_real = np.zeros(X_aug.shape[0], dtype=bool)
    is_real[: X.shape[0]] = True

    return X_aug, scores_aug, is_real


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _to_rng(random_state: int | Generator | None) -> Generator:
    if isinstance(random_state, Generator):
        return random_state
    return np.random.default_rng(random_state)


def _extract_seed(random_state: int | Generator | None) -> int | None:
    """Convert a Generator or int into an integer seed for sklearn."""
    if random_state is None:
        return None
    if isinstance(random_state, int):
        return random_state
    # Extract a seed from the Generator's bit-generator state
    return int(random_state.integers(0, 2**31 - 1))
