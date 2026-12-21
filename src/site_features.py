"""Site descriptors for the supervised classifier.

Each tile is described by the Missing- and Fallen-stage features of the unsupervised pipeline,
radial intensity statistics, background-subtracted block intensities, and the shape of the
central dark region. Every descriptor is also expressed relative to the array median and to
the median of the eight neighboring sites.
"""

import cv2
import numpy as np

from pixel_features import extract_center_intensity, extract_darkness_area
from tiles import load_tiles


def morphology(tiles):
    """Measure centered structure, local brightness, and shape at multiple scales."""
    images = np.asarray([
        cv2.resize(tile.image, (48, 48), interpolation=cv2.INTER_AREA)
        for tile in tiles
    ], dtype=np.float32)
    axis = np.arange(48) - 23.5
    radius = np.hypot(axis[:, None], axis[None, :])
    border = radius >= 20
    level = np.median(images[:, border], axis=1)
    residual = images - level[:, None, None]
    groups = [radius < 5, (radius >= 5) & (radius < 10),
              (radius >= 10) & (radius < 16), (radius >= 16) & (radius < 22), border]
    moments = [level]
    for region in groups:
        pixels = residual[:, region]
        moments.extend([pixels.mean(axis=1), pixels.std(axis=1),
                        *np.percentile(pixels, [10, 25, 50, 75, 90], axis=1),
                        (pixels < -15).mean(axis=1), (pixels < -35).mean(axis=1)])
    gradients = np.abs(np.diff(images, axis=1)).mean(axis=1)
    differences = np.abs(np.diff(images, axis=2)).mean(axis=2)
    moments.extend([gradients.max(axis=1), differences.max(axis=1)])
    blocks = residual.reshape(-1, 8, 6, 8, 6).mean(axis=(2, 4)).reshape(-1, 64)
    contrast = np.percentile(images, 90, axis=(1, 2)) - np.percentile(images, 10, axis=(1, 2))
    normalized = blocks / np.maximum(contrast, 8)[:, None]
    baseline = np.median(normalized, axis=0)
    deviation = normalized - baseline
    return np.column_stack([*moments, blocks, normalized, deviation,
                            np.abs(deviation).mean(axis=1), contrast])


def connected_shapes(tiles):
    """Describe a central dark body without using a forced cluster partition."""
    shape_features = []
    axis = np.arange(48) - 23.5
    radius = np.hypot(axis[:, None], axis[None, :])
    for tile in tiles:
        image = cv2.resize(tile.image, (48, 48), interpolation=cv2.INTER_AREA)
        image = cv2.GaussianBlur(image, (3, 3), 0).astype(np.float32)
        background = np.median(image[radius >= 20])
        depth = np.maximum(background - image, 0)
        central_depth = np.percentile(depth[radius < 18], 90)
        shape = []
        for threshold in (max(5, 0.35 * central_depth), max(10, 0.65 * central_depth)):
            mask = ((depth >= threshold) & (radius < 21)).astype(np.uint8)
            n, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
            if n == 1:
                shape.extend([0.0] * 9)
                continue
            areas = stats[1:, cv2.CC_STAT_AREA]
            distances = np.linalg.norm(centers[1:] - 23.5, axis=1)
            component = 1 + int(np.argmax(areas / (1 + distances / 8)))
            selected = (labels == component).astype(np.uint8)
            points = np.argwhere(selected)
            contour = max(cv2.findContours(selected, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
            enclosing_area = cv2.contourArea(cv2.convexHull(contour))
            area = cv2.contourArea(contour)
            moments = np.linalg.eigvalsh(np.cov(points, rowvar=False)) if len(points) > 2 else [0, 0]
            shape.extend([len(points), distances[component - 1], areas.sum() - len(points),
                          area, len(points) / max(area, len(points)),
                          area / max(enclosing_area, 1),
                          moments[0], moments[1], moments[0] / max(moments[1], 1)])
        shape_features.append(shape)
    return np.asarray(shape_features)


def contextualize(values, sites):
    median = np.median(values, axis=0)
    robust_scale = 1.4826 * np.median(np.abs(values - median), axis=0)
    relative = (values - median) / np.maximum(robust_scale, 0.5)
    subset = relative[:, :48]
    lookup = {(site.row, site.col): index for index, site in enumerate(sites.itertuples())}
    neighbor_features = np.zeros_like(subset)
    offsets = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]
    for index, site in enumerate(sites.itertuples()):
        keys = [(site.row + dr, site.col + dc) for dr, dc in offsets]
        neighbors = [lookup[key] for key in keys if key in lookup]
        if neighbors:
            neighbor_features[index] = subset[index] - np.median(subset[neighbors], axis=0)
    return np.column_stack([values, relative, neighbor_features]).astype(np.float32)


def site_features(sites):
    """Feature matrix for `sites`, in row order. Context is computed within each array."""
    sites = sites.reset_index(drop=True)
    result = None
    for _, rows in sites.groupby("array", sort=False):
        tiles = load_tiles(rows)
        core = np.column_stack([extract_center_intensity(tiles), extract_darkness_area(tiles)])
        values = np.column_stack([core, morphology(tiles), connected_shapes(tiles)])
        block = contextualize(values, rows)
        if result is None:
            result = np.empty((len(sites), block.shape[1]), dtype=np.float32)
        result[rows.index] = block
    return result
