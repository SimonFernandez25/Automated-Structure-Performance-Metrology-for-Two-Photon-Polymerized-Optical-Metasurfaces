import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from pixel_features import (
    extract_anisotropy, extract_center_intensity, extract_curvature_irregularity,
    extract_darkness_area, extract_neighbor_deviation, extract_radial_deviation,
    extract_rotation_symmetry, extract_stitching_features,
)
from segment import segment_arrays

STAGES = ("missing", "fallen", "contrast", "lof")


def stage_features(tiles, stage, rows):
    tiles = [tiles[row] for row in rows]
    if stage == "lof":
        return np.hstack([extract(tiles) for extract in [
            extract_rotation_symmetry, extract_neighbor_deviation, extract_anisotropy,
            extract_curvature_irregularity, extract_radial_deviation,
        ]])
    return {"missing": extract_center_intensity, "fallen": extract_darkness_area,
            "contrast": extract_stitching_features}[stage](tiles)


def scaled(features):
    clean = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    return StandardScaler().fit_transform(clean)


def cluster_space(features):
    normalized = scaled(features)
    return PCA(n_components=min(5, normalized.shape[1])).fit_transform(normalized)


def partition(space, k=3, seed=42):
    return KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(space)


def smallest_cluster(labels):
    counts = Counter(labels)
    return labels == min(counts, key=counts.get)


def classify(sites, get_features):
    result = sites.copy()
    result["predicted"] = "Good"
    result["decision_stage"] = "lof"
    rows = np.arange(len(sites))
    traces = {}

    for stage, defect in zip(STAGES, ["Missing", "Fallen", "Irregular", "Irregular"]):
        features = get_features(stage, rows)
        trace = {"rows": rows, "features": features}
        if stage == "lof":
            model = LocalOutlierFactor(n_neighbors=20, contamination="auto")
            accepted = model.fit_predict(scaled(features)) == -1
            trace["score"] = -model.negative_outlier_factor_
        else:
            space = cluster_space(features)
            labels = partition(space)
            accepted = smallest_cluster(labels)
            trace.update(space=space, clusters=labels)
        result.loc[rows[accepted], ["predicted", "decision_stage"]] = [defect, stage]
        trace["selected"] = accepted
        traces[stage] = trace
        rows = rows[~accepted]

    return result, traces


def main():
    args = argparse.ArgumentParser(description="Classify the three intentional microscopy arrays.")
    args.add_argument("images_dir", type=Path)
    args.add_argument("--output", type=Path, default=Path("outputs/site_predictions.csv"))
    options = args.parse_args()

    tiles = segment_arrays(options.images_dir)
    sites = pd.DataFrame([(t.array, t.row, t.col) for t in tiles], columns=["array", "row", "col"])
    with threadpool_limits(limits=1):
        predictions, _ = classify(sites, lambda stage, rows: stage_features(tiles, stage, rows))

    options.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(options.output, index=False)
    print(f"Wrote {len(predictions)} site predictions to {options.output}")


if __name__ == "__main__":
    main()
