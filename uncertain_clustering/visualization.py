"""Plotting utilities for uncertain clustering experiments."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from sklearn.decomposition import PCA


_STYLE = "seaborn-v0_8-whitegrid"


def _use_style() -> None:
    try:
        plt.style.use(_STYLE)
    except OSError:
        pass  # Fall back to default if style not available


def plot_dataset_2d(
    X: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray | None = None,
    ax: Axes | None = None,
    title: str | None = None,
    cmap: str = "viridis",
) -> Axes:
    """2D scatter plot colored by existence probability.

    Parameters
    ----------
    X : np.ndarray of shape (n, 2)
        2D data matrix.
    scores : np.ndarray of shape (n,)
        Existence probabilities used for color mapping.
    labels : np.ndarray of shape (n,) or None
        If provided, each unique label gets a distinct marker shape.
    ax : Axes or None
        Axes to draw on; created if None.
    title : str or None
        Optional plot title.
    cmap : str
        Colormap for the probability color axis.

    Returns
    -------
    ax : Axes
    """
    _use_style()
    if ax is None:
        _, ax = plt.subplots()

    markers = ["o", "s", "^", "D", "v", "P", "*"]

    if labels is not None:
        unique_labels = np.unique(labels)
        for i, lbl in enumerate(unique_labels):
            mask = labels == lbl
            sc = ax.scatter(
                X[mask, 0],
                X[mask, 1],
                c=scores[mask],
                cmap=cmap,
                vmin=0.0,
                vmax=1.0,
                marker=markers[i % len(markers)],
                alpha=0.7,
                edgecolors="none",
                label=f"Cluster {lbl}",
            )
        plt.colorbar(sc, ax=ax, label="Existence probability")
        ax.legend(loc="best", fontsize=8)
    else:
        sc = ax.scatter(
            X[:, 0],
            X[:, 1],
            c=scores,
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
            alpha=0.7,
            edgecolors="none",
        )
        plt.colorbar(sc, ax=ax, label="Existence probability")

    if title:
        ax.set_title(title)
    return ax


def plot_weight_distribution(
    scores: np.ndarray,
    gamma_values: Sequence[float],
    ax: Axes | None = None,
) -> Axes:
    """Histogram of score^gamma for several gamma values on the same axes.

    Parameters
    ----------
    scores : np.ndarray of shape (n,)
        Base existence probabilities.
    gamma_values : sequence of float
        Gamma exponents to display.
    ax : Axes or None
        Axes to draw on; created if None.

    Returns
    -------
    ax : Axes
    """
    _use_style()
    if ax is None:
        _, ax = plt.subplots()

    colors = plt.colormaps["plasma"](np.linspace(0.1, 0.9, len(gamma_values)))

    for gamma, color in zip(gamma_values, colors):
        weights = np.power(scores, gamma)
        ax.hist(
            weights,
            bins=30,
            alpha=0.5,
            color=color,
            density=True,
            label=f"γ={gamma}",
        )

    ax.set_xlabel("Weight $p(x)^\\gamma$")
    ax.set_ylabel("Density")
    ax.set_title("Weight distributions for varying γ")
    ax.legend(fontsize=8)
    return ax


def plot_sweep_results(
    gamma_values: np.ndarray,
    centroid_means: np.ndarray | list[np.ndarray],
    centroid_stds: np.ndarray | list[np.ndarray],
    pairwise_means: np.ndarray | list[np.ndarray],
    pairwise_stds: np.ndarray | list[np.ndarray],
    labels: Sequence[str] | None = None,
    ax: tuple[Axes, Axes] | None = None,
) -> tuple[Figure, tuple[Axes, Axes]]:
    """Two-panel figure: centroid distance and pairwise distance vs. gamma.

    Supports a single curve (1D arrays) or multiple overlaid curves (lists of
    1D arrays).  Each curve gets mean ± 1 std shaded bands, a vertical dashed
    line at γ=1, and an annotated marker at its minimum.

    Parameters
    ----------
    gamma_values : np.ndarray of shape (n_gamma,)
        Gamma values on the x-axis.
    centroid_means : array or list of arrays
        Mean centroid distances per gamma (one array per curve).
    centroid_stds : array or list of arrays
        Std of centroid distances per gamma (one array per curve).
    pairwise_means : array or list of arrays
        Mean pairwise distances per gamma (one array per curve).
    pairwise_stds : array or list of arrays
        Std of pairwise distances per gamma (one array per curve).
    labels : sequence of str or None
        Curve labels for the legend.
    ax : tuple (ax_centroid, ax_pairwise) or None
        Existing axes pair; created if None.

    Returns
    -------
    fig : Figure
    axes : tuple of (ax_centroid, ax_pairwise)
    """
    _use_style()

    # Normalise inputs to lists of arrays
    def _listify(x: np.ndarray | list) -> list[np.ndarray]:
        if isinstance(x, np.ndarray) and x.ndim == 1:
            return [x]
        return [np.asarray(v) for v in x]

    c_means = _listify(centroid_means)
    c_stds = _listify(centroid_stds)
    p_means = _listify(pairwise_means)
    p_stds = _listify(pairwise_stds)
    n_curves = len(c_means)

    if labels is None:
        labels = [None] * n_curves

    if ax is None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    else:
        axes = ax
        fig = axes[0].get_figure()

    colors = plt.colormaps["tab10"](np.linspace(0, 0.9, max(n_curves, 1)))

    for panel_idx, (ax_panel, means_list, stds_list, metric_name) in enumerate(
        [
            (axes[0], c_means, c_stds, "Centroid distance"),
            (axes[1], p_means, p_stds, "Pairwise distance"),
        ]
    ):
        ax_panel.axvline(x=1.0, color="gray", linestyle="--", linewidth=1.2, label="γ=1 (unweighted)")

        for i, (mu, sigma, lbl) in enumerate(zip(means_list, stds_list, labels)):
            mu = np.asarray(mu)
            sigma = np.asarray(sigma)
            color = colors[i]

            line_kwargs: dict = dict(color=color, linewidth=2.0)
            if lbl is not None:
                line_kwargs["label"] = lbl

            ax_panel.plot(gamma_values, mu, **line_kwargs)
            ax_panel.fill_between(gamma_values, mu - sigma, mu + sigma, alpha=0.2, color=color)

            # Annotate minimum
            best_idx = int(np.argmin(mu))
            best_gamma = float(gamma_values[best_idx])
            best_val = float(mu[best_idx])
            ax_panel.scatter([best_gamma], [best_val], color=color, zorder=5, s=80)
            ax_panel.annotate(
                f"γ*={best_gamma:.1f}\n({best_val:.3f})",
                xy=(best_gamma, best_val),
                xytext=(8, 8),
                textcoords="offset points",
                fontsize=7,
                color=color,
                ha="left",
            )

        ax_panel.set_xlabel("γ")
        ax_panel.set_ylabel(metric_name)
        ax_panel.set_title(metric_name + " vs. γ")
        if any(lbl is not None for lbl in labels) or True:
            ax_panel.legend(fontsize=8)

    fig.tight_layout()
    return fig, (axes[0], axes[1])


def plot_pca_projection(
    X: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray | None = None,
    n_components: int = 2,
    ax: Axes | None = None,
) -> Axes:
    """PCA projection to 2D, scatter-plotted and colored by existence probability.

    Parameters
    ----------
    X : np.ndarray of shape (n, d)
        High-dimensional data.
    scores : np.ndarray of shape (n,)
        Existence probabilities.
    labels : np.ndarray of shape (n,) or None
        Optional cluster labels for marker shape.
    n_components : int
        Number of PCA components (only the first two are plotted).
    ax : Axes or None
        Axes to draw on; created if None.

    Returns
    -------
    ax : Axes
    """
    _use_style()
    pca = PCA(n_components=n_components)
    X_proj = pca.fit_transform(X)

    return plot_dataset_2d(
        X_proj,
        scores,
        labels=labels,
        ax=ax,
        title=f"PCA projection (var explained: {pca.explained_variance_ratio_[:2].sum():.1%})",
    )


def plot_calibration_curve(
    scores: np.ndarray,
    is_real: np.ndarray,
    n_bins: int = 10,
    ax: Axes | None = None,
) -> Axes:
    """Reliability diagram: predicted probability vs. observed fraction of real points.

    Parameters
    ----------
    scores : np.ndarray of shape (n,)
        Predicted existence probabilities for all (real + noise) points.
    is_real : np.ndarray of shape (n,), dtype bool
        True for real points, False for noise.
    n_bins : int
        Number of bins over [0, 1].
    ax : Axes or None
        Axes to draw on; created if None.

    Returns
    -------
    ax : Axes
    """
    _use_style()
    if ax is None:
        _, ax = plt.subplots()

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    observed_fracs = []
    for i in range(n_bins):
        mask = (scores >= bin_edges[i]) & (scores < bin_edges[i + 1])
        if mask.sum() == 0:
            observed_fracs.append(np.nan)
        else:
            observed_fracs.append(is_real[mask].mean())

    observed_fracs_arr = np.array(observed_fracs, dtype=float)
    valid = ~np.isnan(observed_fracs_arr)

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect calibration")
    ax.scatter(
        bin_centers[valid],
        observed_fracs_arr[valid],
        color="steelblue",
        zorder=5,
        s=60,
        label="Observed",
    )
    ax.plot(
        bin_centers[valid],
        observed_fracs_arr[valid],
        color="steelblue",
        linewidth=1.5,
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted probability (bin center)")
    ax.set_ylabel("Fraction of real points")
    ax.set_title("Calibration curve")
    ax.legend(fontsize=8)
    return ax


def plot_weighted_scatter_grid(
    X: np.ndarray,
    scores: np.ndarray,
    gamma_values: Sequence[float],
    ncols: int = 3,
) -> Figure:
    """Grid of scatter plots showing augmented data with alpha ~ p(x)^gamma.

    Parameters
    ----------
    X : np.ndarray of shape (n, 2)
        2D augmented dataset.
    scores : np.ndarray of shape (n,)
        Existence probabilities.
    gamma_values : sequence of float
        Gamma values; one subplot per value.
    ncols : int
        Number of columns in the grid.

    Returns
    -------
    fig : Figure
    """
    _use_style()
    n = len(gamma_values)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows))
    axes_flat = np.array(axes).flat

    for ax_i, gamma in zip(axes_flat, gamma_values):
        weights = np.power(scores, gamma)
        # Normalize weights to [0, 1] for alpha
        w_min, w_max = weights.min(), weights.max()
        if w_max > w_min:
            alpha_vals = (weights - w_min) / (w_max - w_min)
        else:
            alpha_vals = np.ones_like(weights)

        # Plot with individual alpha via RGBA colors
        cmap = cm.get_cmap("viridis")
        rgba = cmap(scores)
        rgba[:, 3] = np.clip(alpha_vals, 0.05, 1.0)

        ax_i.scatter(X[:, 0], X[:, 1], c=rgba, s=10, edgecolors="none")
        ax_i.set_title(f"γ={gamma}")
        ax_i.set_xticks([])
        ax_i.set_yticks([])

    # Hide unused axes
    for ax_i in list(axes_flat)[n:]:
        ax_i.set_visible(False)

    fig.suptitle("Augmented dataset: point alpha ∝ p(x)^γ", fontsize=12)
    fig.tight_layout()
    return fig
