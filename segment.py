import argparse
from pathlib import Path

import cv2

from pixel_features import Tile

ARRAY_NAMES = ("Array_1Crop", "Array_2Crop", "Array_3Crop")
SITE_NUMBERS = sorted(range(1, 22), key=str)


def grayscale(path):
    source = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if source is None:
        raise FileNotFoundError(path)
    return source


def intentional_crop(image, row, col):
    height, width = image.shape
    x = int((col - 0.5) * (width / 21))
    y = int((row - 0.5) * (height / 21))
    bounds = (max(0, x - 32), max(0, y - 32), min(width, x + 32), min(height, y + 32))
    x1, y1, x2, y2 = bounds
    return image[y1:y2, x1:x2], bounds


def segment_arrays(images_dir):
    tiles = []
    for name in ARRAY_NAMES:
        image = grayscale(images_dir / f"{name}.bmp")
        for row in SITE_NUMBERS:
            for col in SITE_NUMBERS:
                tile, _ = intentional_crop(image, row, col)
                tiles.append(Tile(name, row, col, tile))
    return tiles


def main():
    args = argparse.ArgumentParser(description="Export the registered intentional-array tiles.")
    args.add_argument("images_dir", type=Path)
    args.add_argument("--output", type=Path, default=Path("outputs/tiles"))
    options = args.parse_args()
    tiles = segment_arrays(options.images_dir)
    for tile in tiles:
        dst = options.output / tile.array / f"r{tile.row:02d}_c{tile.col:02d}.png"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(dst), tile.image):
            raise OSError(f"Could not write {dst}")
    print(f"Wrote {len(tiles)} tiles to {options.output}")


if __name__ == "__main__":
    main()
