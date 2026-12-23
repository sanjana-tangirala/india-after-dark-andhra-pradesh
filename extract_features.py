"""
extract_features.py
Stage 3 (Represent) for "India After Dark: Andhra Pradesh".

Input : metadata.csv, data/lights_log.npy   (from prepare_dataset.py)
Output: three cached feature sets (norm and stats L2-normalised for cosine similarity)
          embeddings.npy        RAW   : the 120 log-brightness values themselves (not normalised)
                                        -> captures brightness LEVEL and timing; compared by
                                           distance, so look-alikes are about equally bright
          embeddings_norm.npy   NORM  : each square scaled to its own mean and spread
                                        -> captures the SHAPE of growth, ignoring size
          embeddings_stats.npy  STATS : growth, trend, light per person, jump year,
                                        lockdown change, 2016 and 2025 brightness (standardised)
                                        -> interpretable development signals
        data/umap_<name>.npy    2D UMAP positions for each feature set (for grids and maps)
        data/tsne_<name>.npy    2D t-SNE positions for each feature set (compared with UMAP)

Run:
  python extract_features.py            (skips layouts that already exist)
  python extract_features.py --force    (recomputes everything)
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import umap

warnings.filterwarnings("ignore")   # UMAP prints harmless warnings about seeds and threads

META = Path("metadata.csv")
LIGHTS = Path("data/lights_log.npy")
STAT_COLS = ["brightness_2016", "brightness_2025", "growth_log", "trend_slope",
             "jump_year", "light_per_1000_people", "lockdown_change"]


def l2_normalise(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(norms == 0, 1, norms)


def zscore_columns(x):
    sd = x.std(axis=0)
    return (x - x.mean(axis=0)) / np.where(sd == 0, 1, sd)


def main():
    meta = pd.read_csv(META)
    lights = np.load(LIGHTS)
    assert len(meta) == len(lights), "metadata.csv and lights_log.npy do not match - rerun prepare_dataset.py"
    print(f"{len(meta):,} squares, {lights.shape[1]} months each")

    # RAW: the log-brightness values as they are. Compared by (Euclidean) distance, not cosine:
    # cosine on these values mostly measured "brighter than the state average", which matched
    # mid-sized towns with far brighter city centres. Distance keeps actual brightness levels.
    raw = lights.copy()

    # NORM: each square against its own mean and spread (shape of growth only)
    row_sd = lights.std(axis=1, keepdims=True)
    norm = (lights - lights.mean(axis=1, keepdims=True)) / np.where(row_sd == 0, 1, row_sd)

    # STATS: standardised summary columns; skewed brightness columns log-scaled first
    stats_df = meta[STAT_COLS].astype(float).copy()
    for col in ["brightness_2016", "brightness_2025", "light_per_1000_people"]:
        stats_df[col] = np.log1p(stats_df[col].clip(lower=0))
    stats_df["lockdown_change"] = stats_df["lockdown_change"].clip(-1, 1)
    stats = zscore_columns(stats_df.fillna(0).to_numpy())

    feature_sets = {
        "raw": ("embeddings.npy", raw),
        "norm": ("embeddings_norm.npy", norm),
        "stats": ("embeddings_stats.npy", stats),
    }

    force = "--force" in sys.argv
    for name, (path, x) in feature_sets.items():
        x = (x if name == "raw" else l2_normalise(x)).astype(np.float32)
        np.save(path, x)
        print(f"Saved {path:<22} shape {x.shape}")

        umap_path = Path(f"data/umap_{name}.npy")
        if force or not umap_path.exists():
            print(f"  computing UMAP for {name} (a minute or two)...")
            reducer = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=42,
                                metric="euclidean" if name == "raw" else "cosine")
            np.save(umap_path, reducer.fit_transform(x).astype(np.float32))
            print(f"  saved {umap_path}")
        else:
            print(f"  {umap_path} already exists, skipping UMAP")

        tsne_path = Path(f"data/tsne_{name}.npy")
        if force or not tsne_path.exists():
            from sklearn.decomposition import PCA
            from sklearn.manifold import TSNE
            print(f"  computing t-SNE for {name} (a few minutes)...")
            reduced = PCA(n_components=min(50, x.shape[1]), random_state=42).fit_transform(x) \
                if x.shape[1] > 50 else x
            tsne = TSNE(n_components=2, perplexity=30, init="pca", metric="euclidean",
                        random_state=42)
            np.save(tsne_path, tsne.fit_transform(reduced).astype(np.float32))
            print(f"  saved {tsne_path}")
        else:
            print(f"  {tsne_path} already exists, skipping t-SNE")

    print("\nDone. Next: visual_analysis.py (similarity, clusters) and grid_generator.py.")


if __name__ == "__main__":
    main()
