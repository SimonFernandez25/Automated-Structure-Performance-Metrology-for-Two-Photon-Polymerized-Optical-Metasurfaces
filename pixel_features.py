
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage
from skimage.metrics import structural_similarity as ssim


@dataclass
class Tile:
    array: str
    row: int
    col: int
    image: np.ndarray


def extract_center_intensity(tiles: list[Tile]) -> np.ndarray:
    features = []
    for tile in tiles:
        img = tile.image
        h, w = img.shape
        ch, cw = h // 2, w // 2
        start_h, start_w = h // 4, w // 4
        center = img[start_h:start_h+ch, start_w:start_w+cw]

        mean_c = np.mean(center)
        std_c = np.std(center)
        min_c = np.min(center)
        max_c = np.max(center)

        edge_mask = np.ones_like(img, dtype=bool)
        edge_mask[start_h:start_h+ch, start_w:start_w+cw] = False
        mean_e = np.mean(img[edge_mask])
        contrast = mean_c - mean_e


        features.append([mean_c, std_c, min_c, max_c, mean_e, contrast])

    return np.array(features)


def extract_darkness_area(tiles: list[Tile]) -> np.ndarray:
    features = []
    for tile in tiles:
        img = tile.image
        mean_int = np.mean(img)
        dark_ratio = np.sum(img < 80) / img.size
        very_dark_ratio = np.sum(img < 50) / img.size

        _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        area = cv2.contourArea(max(contours, key=cv2.contourArea)) if contours else 0
        norm_area = area / img.size


        features.append([mean_int, dark_ratio, very_dark_ratio, area, norm_area])

    return np.array(features)


def extract_stitching_features(tiles: list[Tile]) -> np.ndarray:
    features = []
    for tile in tiles:
        img = tile.image.astype(float)
        h, w = img.shape

        row_profile = np.mean(img, axis=1)
        col_profile = np.mean(img, axis=0)
        row_grad = np.abs(np.diff(row_profile))
        col_grad = np.abs(np.diff(col_profile))

        row_jump_idx = np.argmax(row_grad) if len(row_grad) > 0 else 0
        col_jump_idx = np.argmax(col_grad) if len(col_grad) > 0 else 0

        max_row_jump = row_grad[row_jump_idx] if len(row_grad) > 0 else 0
        max_col_jump = col_grad[col_jump_idx] if len(col_grad) > 0 else 0
        max_jump = max(max_row_jump, max_col_jump)

        hits_blob = 0.0
        std_thresh = (np.abs(img.max() - img.min()) * 0.1)

        if max_row_jump > max_col_jump:
            if np.std(img[row_jump_idx, :]) > std_thresh:
                hits_blob = 1.0
        else:
            if bool(np.std(img[:, col_jump_idx])) > std_thresh:
                hits_blob = 1.0

        top_half = np.mean(img[:h//2, :])
        bottom_half = np.mean(img[h//2:, :])
        left_half = np.mean(img[:, :w//2])
        right_half = np.mean(img[:, w//2:])
        vertical_split = np.abs(top_half - bottom_half)
        horizontal_split = np.abs(left_half - right_half)
        max_split = max(vertical_split, horizontal_split)

        border = 5
        strips = [
            np.mean(img[:border, :]),
            np.mean(img[-border:, :]),
            np.mean(img[:, :border]),
            np.mean(img[:, -border:])
        ]
        center_region = np.mean(img[h//4:3*h//4, w//4:3*w//4])
        edge_center_diff = max(np.abs(s - center_region) for s in strips)

        sobel_h = cv2.Sobel(img.astype(np.uint8), cv2.CV_64F, 0, 1, ksize=3)
        sobel_v = cv2.Sobel(img.astype(np.uint8), cv2.CV_64F, 1, 0, ksize=3)
        max_horiz_edge = np.max(np.abs(sobel_h).mean(axis=1))
        max_vert_edge = np.max(np.abs(sobel_v).mean(axis=0))

        stitching_score = (max_jump + max_split + edge_center_diff) * (0.5 + 0.5 * hits_blob)

        features.append([
            max_row_jump, max_col_jump, max_jump,
            vertical_split, horizontal_split, max_split,
            edge_center_diff, max_horiz_edge, max_vert_edge,
            stitching_score, hits_blob
        ])

    return np.array(features)


def extract_rotation_symmetry(tiles: list[Tile]) -> np.ndarray:
    features = []
    for tile in tiles:
        img = tile.image.astype(float)
        h, w = img.shape
        s = min(h, w)
        img_sq = img[:s, :s]

        rotations = [img_sq, np.rot90(img_sq, 1), np.rot90(img_sq, 2), np.rot90(img_sq, 3)]

        l2_diffs = []
        ssim_scores = []
        for i in range(4):
            for j in range(i+1, 4):
                l2_diffs.append(np.sqrt(np.mean((rotations[i] - rotations[j])**2)))
                ssim_scores.append(
                    ssim(rotations[i], rotations[j], data_range=255) if s >= 7 else 1.0
                )

        mean_l2 = np.mean(l2_diffs)

        features.append([mean_l2, np.max(l2_diffs), 1 - np.mean(ssim_scores), 1 - np.min(ssim_scores)])

    return np.array(features)


def extract_neighbor_deviation(tiles: list[Tile]) -> np.ndarray:
    def base_features(img):
        mean_int, std_int = np.mean(img), np.std(img)
        _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cnt = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(cnt)
            perim = cv2.arcLength(cnt, True)
            circ = (4 * np.pi * area) / (perim**2) if perim > 0 else 0
        else:
            area, circ = 0, 0
        return np.array([mean_int, std_int, area / img.size, circ])

    tile_features = {}
    for t in tiles:
        key = (t.array, t.row, t.col)
        tile_features[key] = base_features(t.image)

    features = []
    for t in tiles:
        arr, r, c = t.array, t.row, t.col
        my_feat = tile_features[(arr, r, c)]

        neighbor_feats = []
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr == 0 and dc == 0:
                    continue
                key = (arr, r + dr, c + dc)
                if key in tile_features:
                    neighbor_feats.append(tile_features[key])

        if neighbor_feats:
            deviation = my_feat - np.mean(neighbor_feats, axis=0)
            deviation_norm = np.linalg.norm(deviation)
        else:
            deviation = np.zeros(4)
            deviation_norm = 0

        features.append(np.concatenate([deviation, [deviation_norm]]))

    return np.array(features)


def extract_anisotropy(tiles: list[Tile]) -> np.ndarray:
    features = []
    for tile in tiles:
        img = tile.image.astype(float)
        gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)

        Ixx = ndimage.gaussian_filter(gx * gx, sigma=2)
        Iyy = ndimage.gaussian_filter(gy * gy, sigma=2)
        Ixy = ndimage.gaussian_filter(gx * gy, sigma=2)

        Ixx_sum, Iyy_sum, Ixy_sum = np.sum(Ixx), np.sum(Iyy), np.sum(Ixy)
        trace = Ixx_sum + Iyy_sum
        det = Ixx_sum * Iyy_sum - Ixy_sum**2

        if trace > 0:
            discriminant = max(0, trace**2 - 4*det)
            lambda1 = (trace + np.sqrt(discriminant)) / 2
            lambda2 = (trace - np.sqrt(discriminant)) / 2
            aniso = (lambda1 - lambda2) / (lambda1 + lambda2 + 1e-10)
        else:
            aniso, lambda1, lambda2 = 0, 0, 0

        orientation = 0.5 * np.arctan2(2 * Ixy_sum, Ixx_sum - Iyy_sum)

        features.append([aniso, aniso**2, np.abs(orientation), lambda1/(lambda2+1e-10)])

    return np.array(features)


def extract_curvature_irregularity(tiles: list[Tile]) -> np.ndarray:
    features = []
    for tile in tiles:
        img = tile.image
        _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours and len(max(contours, key=cv2.contourArea)) >= 10:
            cnt = max(contours, key=cv2.contourArea).squeeze()
            if len(cnt.shape) == 1:
                cnt = cnt.reshape(-1, 2)
            n = len(cnt)

            if n >= 10:
                dx = np.gradient(cnt[:, 0].astype(float))
                dy = np.gradient(cnt[:, 1].astype(float))
                ddx, ddy = np.gradient(dx), np.gradient(dy)
                denom = (dx**2 + dy**2)**1.5 + 1e-10
                kappa = (dx * ddy - dy * ddx) / denom

                kappa_abs = np.abs(kappa)
                kurtosis = np.mean(kappa_abs**4) / (np.mean(kappa_abs**2)**2 + 1e-10) - 3
                max_curv = np.max(kappa_abs)
                p95_curv = np.percentile(kappa_abs, 95)
                zero_crossings = np.sum(np.diff(np.sign(kappa)) != 0) / n
                curv_var = np.var(kappa)

                features.append([kurtosis, max_curv, p95_curv, zero_crossings, curv_var])
                continue

        features.append([0, 0, 0, 0, 0])

    return np.array(features)


def extract_radial_deviation(tiles: list[Tile], n_bins: int = 8) -> np.ndarray:
    def radial_profile(img):
        h, w = img.shape
        cy, cx = h // 2, w // 2
        y, x = np.ogrid[:h, :w]
        r = np.sqrt((x - cx)**2 + (y - cy)**2)
        max_r = np.sqrt(cx**2 + cy**2)
        bin_edges = np.linspace(0, max_r, n_bins + 1)
        profile = []
        for i in range(n_bins):
            mask = (r >= bin_edges[i]) & (r < bin_edges[i+1])
            profile.append(np.mean(img[mask]) if np.sum(mask) > 0 else 0)
        return np.array(profile)

    profiles = np.array([radial_profile(t.image.astype(float)) for t in tiles])
    mean_profile = np.mean(profiles, axis=0)

    features = []
    for i, t in enumerate(tiles):
        deviation = profiles[i] - mean_profile
        dev_norm = np.linalg.norm(deviation)
        features.append([dev_norm, np.max(np.abs(deviation)), np.abs(deviation[0]), np.abs(deviation[-1])])

    return np.array(features)
