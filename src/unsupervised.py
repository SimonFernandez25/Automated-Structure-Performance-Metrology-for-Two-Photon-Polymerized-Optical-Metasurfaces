"""Unsupervised pipeline: Missing -> Fallen -> sharp contrast -> local outlier factor.

The three intentional arrays are fitted together; each natural array is fitted on its own.
Sites assigned at one stage leave the pipeline. Sites never assigned are Good.

    python src/unsupervised.py
"""

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from evaluate import CLASSES, score
from pixel_features import (
    extract_anisotropy, extract_center_intensity, extract_curvature_irregularity,
    extract_darkness_area, extract_neighbor_deviation, extract_radial_deviation,
    extract_rotation_symmetry, extract_stitching_features,
)
from tiles import DATA, load_tiles

ROOT = Path(__file__).resolve().parents[1]
STAGES = [("missing", "Missing"), ("fallen", "Fallen"), ("contrast", "Irregular"), ("lof", "Irregular")]


def stage_features(tiles, stage):
    if stage == "lof":
        return np.hstack([f(tiles) for f in (extract_rotation_symmetry, extract_neighbor_deviation,
                                             extract_anisotropy, extract_curvature_irregularity,
                                             extract_radial_deviation)])
    return {"missing": extract_center_intensity, "fallen": extract_darkness_area,
            "contrast": extract_stitching_features}[stage](tiles)


def scaled(features):
    return StandardScaler().fit_transform(np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0))


def smallest_of_three_clusters(features):
    normalized = scaled(features)
    space = PCA(n_components=min(5, normalized.shape[1])).fit_transform(normalized)
    labels = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(space)
    counts = Counter(labels)
    return labels == min(counts, key=counts.get)


def natural_missing_rule(features):
    """Natural arrays: a bright, flat center with little contrast against its surroundings."""
    mean, sd, contrast = features[:, 0], features[:, 1], features[:, 5]
    median = np.median(mean)
    limit = median + max(12.0, 3.0 * 1.4826 * np.median(np.abs(mean - median)))
    enabled = np.median(sd) >= 6.0
    return enabled & (sd <= 6.0) & (np.abs(contrast) <= 3.0) & (mean >= limit)


def classify(tiles, intentional):
    predicted = np.array(["Good"] * len(tiles), dtype=object)
    rows = np.arange(len(tiles))
    for stage, label in STAGES:
        features = stage_features([tiles[i] for i in rows], stage)
        if stage == "lof":
            accepted = LocalOutlierFactor(n_neighbors=20, contamination="auto").fit_predict(scaled(features)) == -1
        elif stage == "missing" and not intentional:
            accepted = natural_missing_rule(features)
        else:
            accepted = smallest_of_three_clusters(features)
        predicted[rows[accepted]] = label
        rows = rows[~accepted]
    return predicted


def main():
    sites = pd.read_csv(DATA / "labels.csv")
    sites["predicted"] = ""
    fits = [sites.cohort.eq("intentional")] + [sites.array.eq(a) for a in sites.loc[sites.cohort.eq("natural"), "array"].unique()]
    with threadpool_limits(limits=1):
        for fit in fits:
            group = sites[fit]
            sites.loc[fit, "predicted"] = classify(load_tiles(group), group.cohort.iat[0] == "intentional")
            print("classified", ", ".join(group.array.unique()), flush=True)
    (ROOT / "outputs").mkdir(exist_ok=True)
    sites.to_csv(ROOT / "outputs/unsupervised_predictions.csv", index=False)
    graded = sites[sites.label.isin(CLASSES)]
    for cohort, rows in graded.groupby("cohort"):
        score(rows.label, rows.predicted, f"Unsupervised pipeline, {cohort} arrays")


if __name__ == "__main__":
    main()
