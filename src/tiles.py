"""Register array micrographs to their lattice and extract one tile per site."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from pixel_features import Tile

DATA = Path(__file__).resolve().parents[1] / "data"
INTENTIONAL_GRID = 21


def grayscale(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image


def intentional_tile(image, row, col):
    """Pre-cropped intentional arrays: 21 equal intervals, 32 pixels each side of the site center."""
    height, width = image.shape
    x = int((col - 0.5) * (width / INTENTIONAL_GRID))
    y = int((row - 0.5) * (height / INTENTIONAL_GRID))
    return image[max(0, y - 32):min(height, y + 32), max(0, x - 32):min(width, x + 32)]


def refine_center(image, x, y, radius):
    """Pull the nominal lattice center toward the darker structure nearby."""
    if radius < 1:
        return x, y
    height, width = image.shape
    x1, x2 = max(0, int(x - radius)), min(width, int(x + radius + 1))
    y1, y2 = max(0, int(y - radius)), min(height, int(y + radius + 1))
    patch = image[y1:y2, x1:x2].astype(float)
    weights = np.maximum(np.percentile(patch, 80) - patch, 0) ** 1.5
    if weights.sum() <= 0:
        return x, y
    yy, xx = np.indices(patch.shape)
    refined_x = x1 + float((weights * xx).sum() / weights.sum())
    refined_y = y1 + float((weights * yy).sum() / weights.sum())
    shift = radius * 0.75
    return (float(np.clip(refined_x, x - shift, x + shift)),
            float(np.clip(refined_y, y - shift, y + shift)))


class CalibratedArray:
    """Natural arrays: evenly spaced lattice between calibrated end points, resampled to 64 x 64."""

    def __init__(self, image, calibration):
        self.calibration = calibration
        height, width = image.shape
        if abs(calibration.rotation_deg) >= 1e-9:
            matrix = cv2.getRotationMatrix2D((width / 2, height / 2), calibration.rotation_deg, 1.0)
            image = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_REFLECT)
        self.image = image
        self.x = np.linspace(calibration.first_center_x, calibration.last_center_x, calibration.visible_cols)
        self.y = np.linspace(calibration.first_center_y, calibration.last_center_y, calibration.visible_rows)
        self.pitch = min(float(np.median(np.diff(self.x))), float(np.median(np.diff(self.y))))
        self.half_crop = 0.5 * calibration.crop_scale * self.pitch

    def tile(self, row, col):
        x = self.x[col - self.calibration.physical_col_start]
        y = self.y[row - self.calibration.physical_row_start]
        x, y = refine_center(self.image, x, y, self.calibration.refine_fraction * self.pitch)
        size = max(4, int(round(2 * self.half_crop)))
        patch = cv2.getRectSubPix(self.image, (size, size), (float(x), float(y)))
        interpolation = cv2.INTER_CUBIC if len(patch) < 64 else cv2.INTER_AREA
        return cv2.resize(patch, (64, 64), interpolation=interpolation)


def load_tiles(sites, data=DATA):
    """Return one Tile per row of `sites`, in the same order."""
    calibration = pd.read_csv(data / "calibration.csv").set_index("array")
    tiles, cache = [], {}
    for site in sites.itertuples(index=False):
        if site.array not in cache:
            if site.cohort == "intentional":
                cache[site.array] = grayscale(data / "images/intentional" / f"{site.array}.bmp")
            else:
                entry = calibration.loc[site.array]
                cache[site.array] = CalibratedArray(grayscale(data / "images/natural" / entry.image_file), entry)
        source = cache[site.array]
        image = intentional_tile(source, site.row, site.col) if site.cohort == "intentional" \
            else source.tile(site.row, site.col)
        tiles.append(Tile(site.array, site.row, site.col, image))
    return tiles
