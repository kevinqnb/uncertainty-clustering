"""Uncertain Clustering: experiments on clustering under existential uncertainty."""

from uncertain_clustering.data_generation import (
    generate_ground_truth,
    assign_existence_probabilities,
    generate_calibrated_noise,
    build_augmented_dataset,
)
from uncertain_clustering.clustering import cluster_ground_truth, weighted_kmeans
from uncertain_clustering.comparison import centroid_distance, pairwise_distance
from uncertain_clustering.experiment import run_single_experiment, run_multi_dataset_experiment

__all__ = [
    "generate_ground_truth",
    "assign_existence_probabilities",
    "generate_calibrated_noise",
    "build_augmented_dataset",
    "cluster_ground_truth",
    "weighted_kmeans",
    "centroid_distance",
    "pairwise_distance",
    "run_single_experiment",
    "run_multi_dataset_experiment",
]
