"""High-level experiment runner: sweep logic, sampling, and aggregation."""

from __future__ import annotations

import numpy as np
from numpy.random import Generator
from tqdm.auto import tqdm

from uncertain_clustering.data_generation import (
    assign_existence_probabilities,
    build_augmented_dataset,
    generate_calibrated_noise,
    generate_ground_truth,
)
from uncertain_clustering.clustering import cluster_ground_truth, weighted_kmeans
from uncertain_clustering.comparison import centroid_distance, pairwise_distance


def run_single_experiment(
    X: np.ndarray,
    y: np.ndarray,
    n_clusters: int,
    lambda_param: float,
    gamma_values: np.ndarray,
    n_clustering_samples: int,
    n_bins: int = 10,
    random_state: int | Generator | None = None,
) -> dict:
    """Run a single-dataset gamma-sweep experiment.

    Steps
    -----
    1. Assign existence probabilities to the real points.
    2. Generate calibrated noise and build the augmented dataset.
    3. Obtain ground-truth cluster centers by running k-means on the real data.
    4. For each gamma, repeat k-means `n_clustering_samples` times (varying the
       random seed) and record centroid and pairwise distances.

    Parameters
    ----------
    X : np.ndarray of shape (n_real, n_features)
        Real data matrix.
    y : np.ndarray of shape (n_real,)
        Ground-truth cluster labels.
    n_clusters : int
        Number of clusters.
    lambda_param : float
        Rate parameter for existence probability generation.
    gamma_values : np.ndarray of shape (n_gamma,)
        Exponents for reweighting scores.
    n_clustering_samples : int
        Number of independent k-means fits per gamma value.
    n_bins : int
        Number of calibration bins for noise generation.
    random_state : int, Generator, or None
        Seed or RNG for reproducibility.

    Returns
    -------
    dict with keys:
        gamma_values, centroid_means, centroid_stds,
        pairwise_means, pairwise_stds,
        X_aug, scores_aug, is_real, real_scores,
        ground_truth_centers, X, y
    """
    rng = _to_rng(random_state)

    real_scores = assign_existence_probabilities(
        len(X), lambda_param=lambda_param, random_state=rng
    )
    noise_points, noise_scores = generate_calibrated_noise(
        X, real_scores, n_bins=n_bins, random_state=rng
    )
    X_aug, scores_aug, is_real = build_augmented_dataset(
        X, real_scores, noise_points, noise_scores
    )

    _, gt_centers = cluster_ground_truth(X, n_clusters, random_state=rng)

    centroid_means = np.empty(len(gamma_values))
    centroid_stds = np.empty(len(gamma_values))
    pairwise_means = np.empty(len(gamma_values))
    pairwise_stds = np.empty(len(gamma_values))

    # Ground-truth labels on the augmented dataset (only real points matter
    # for pairwise_distance, but we need labels aligned with X_aug)
    n_real = X.shape[0]
    y_aug = np.zeros(X_aug.shape[0], dtype=int)
    y_aug[:n_real] = y

    for gi, gamma in enumerate(gamma_values):
        weights = np.power(scores_aug, float(gamma))
        # Avoid all-zero weights when gamma is very large and scores are small
        weights = np.clip(weights, 1e-10, None)

        c_dists = np.empty(n_clustering_samples)
        p_dists = np.empty(n_clustering_samples)

        for si in range(n_clustering_samples):
            seed_i = int(rng.integers(0, 2**31 - 1))
            labels_pred, pred_centers = weighted_kmeans(
                X_aug, n_clusters, weights, random_state=seed_i
            )
            c_dists[si] = centroid_distance(gt_centers, pred_centers, X_aug)
            p_dists[si] = pairwise_distance(y_aug, labels_pred, is_real)

        centroid_means[gi] = c_dists.mean()
        centroid_stds[gi] = c_dists.std()
        pairwise_means[gi] = p_dists.mean()
        pairwise_stds[gi] = p_dists.std()

    return {
        "gamma_values": gamma_values,
        "centroid_means": centroid_means,
        "centroid_stds": centroid_stds,
        "pairwise_means": pairwise_means,
        "pairwise_stds": pairwise_stds,
        "X_aug": X_aug,
        "scores_aug": scores_aug,
        "is_real": is_real,
        "real_scores": real_scores,
        "ground_truth_centers": gt_centers,
        "X": X,
        "y": y,
        "y_aug": y_aug,
    }


def run_multi_dataset_experiment(
    n_datasets: int,
    n_samples: int,
    n_features: int,
    n_clusters: int,
    lambda_param: float,
    gamma_values: np.ndarray,
    n_clustering_samples: int,
    n_bins: int = 10,
    random_state: int | Generator | None = None,
    desc: str = "Datasets",
) -> dict:
    """Run the gamma-sweep experiment over multiple independent datasets.

    For each randomly generated dataset, runs `run_single_experiment` and
    collects per-dataset results.  Returns means averaged across datasets and
    propagated uncertainty (std of per-dataset means, i.e., between-dataset
    variability).

    Parameters
    ----------
    n_datasets : int
        Number of independent ground-truth datasets.
    n_samples : int
        Real points per dataset.
    n_features : int
        Dimensionality.
    n_clusters : int
        Number of clusters.
    lambda_param : float
        Rate parameter for existence probability generation.
    gamma_values : np.ndarray of shape (n_gamma,)
        Gamma exponents.
    n_clustering_samples : int
        Independent k-means fits per gamma per dataset.
    n_bins : int
        Calibration bins.
    random_state : int, Generator, or None
        Seed or RNG for reproducibility.
    desc : str
        Label for the tqdm progress bar.

    Returns
    -------
    dict with keys:
        gamma_values,
        centroid_means, centroid_stds,    # averaged over datasets
        pairwise_means, pairwise_stds,
        per_dataset_results               # list of individual result dicts
    """
    rng = _to_rng(random_state)

    all_c_means = np.empty((n_datasets, len(gamma_values)))
    all_p_means = np.empty((n_datasets, len(gamma_values)))
    per_dataset_results: list[dict] = []

    for di in tqdm(range(n_datasets), desc=desc, leave=False):
        seed_i = int(rng.integers(0, 2**31 - 1))
        X, y = generate_ground_truth(n_samples, n_features, n_clusters, random_state=seed_i)
        res = run_single_experiment(
            X,
            y,
            n_clusters=n_clusters,
            lambda_param=lambda_param,
            gamma_values=gamma_values,
            n_clustering_samples=n_clustering_samples,
            n_bins=n_bins,
            random_state=rng,
        )
        all_c_means[di] = res["centroid_means"]
        all_p_means[di] = res["pairwise_means"]
        per_dataset_results.append(res)

    return {
        "gamma_values": gamma_values,
        "centroid_means": all_c_means.mean(axis=0),
        "centroid_stds": all_c_means.std(axis=0),
        "pairwise_means": all_p_means.mean(axis=0),
        "pairwise_stds": all_p_means.std(axis=0),
        "per_dataset_results": per_dataset_results,
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _to_rng(random_state: int | Generator | None) -> Generator:
    if isinstance(random_state, Generator):
        return random_state
    return np.random.default_rng(random_state)
