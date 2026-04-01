# uncertainty-clustering

Experiments on **clustering under existential uncertainty**: can probability-weighted
k-means recover ground-truth clusters when calibrated noise is added to a dataset?

Each data point carries an existence probability $p(x) \in [0,1]$.  Weighted k-means
with weights $w(x) = p(x)^\gamma$ is swept over $\gamma$ and evaluated against the
ground truth via centroid distance and pairwise disagreement.

## Structure

```
uncertain_clustering/   # Python library
notebooks/
  experiments.ipynb     # Three experiments + visualizations
requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
pip install -e .        # install the library in editable mode
```

## Running the notebook

```bash
jupyter notebook notebooks/experiments.ipynb
# or
jupyter nbconvert --to notebook --execute notebooks/experiments.ipynb
```

## Experiments

| # | Description                            | Datasets | Dims |
|---|----------------------------------------|----------|------|
| 1 | Single 2D cluster recovery + visuals   | 1        | 2    |
| 2 | Aggregated 2D recovery                 | 30       | 2    |
| 3 | Higher-dimensional recovery + optimal γ| 20 × 3   | 4,8,16 |
