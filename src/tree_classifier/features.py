"""Shared, versioned SkySat RGB image feature contract."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

SCHEMA_VERSION = 1
MAX_BYTES = 10_000_000
MAX_PIXELS = 4_000_000
PROPERTIES = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation")
DISTANCES = (1, 2)
ANGLES = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
COLOR_SETS = {
    "rgb": np.arange(57),
    "color": np.arange(114),
    "color_glcm": np.arange(154),
    "color_lbp": np.r_[0:114, 154:164],
    "full": np.arange(164),
}
FEATURE_NAMES = [
    f"{channel}_{stat}"
    for channel in ("r", "g", "b", "h", "s", "v")
    for stat in (*(f"bin{i}" for i in range(16)), "mean", "std", "median")
] + [
    f"glcm_{prop}_d{distance}_a{angle}"
    for prop in PROPERTIES for distance in DISTANCES for angle in (0, 45, 90, 135)
] + [f"lbp_bin{i}" for i in range(10)]


def decode(source):
    """Decode a file path or a binary stream, preserving native dimensions."""
    if isinstance(source, (str, Path)):
        length = Path(source).stat().st_size
    else:
        length = source.seek(0, 2)
        source.seek(0)
    if length > MAX_BYTES:
        raise ValueError("Image exceeds the 10 MB limit.")
    with Image.open(source) as image:
        if image.format not in {"JPEG", "PNG"} or getattr(image, "n_frames", 1) != 1:
            raise ValueError("Use a single-frame JPEG or PNG.")
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("Image exceeds the 4 megapixel limit.")
        if image.mode != "RGB" or "transparency" in image.info:
            raise ValueError("Use an RGB crop without transparency.")
        return np.array(ImageOps.exif_transpose(image), dtype=np.uint8)


def _color_features(arr):
    features = []
    for channel in arr.transpose(2, 0, 1):
        histogram = np.histogram(channel, bins=16, range=(0, 1))[0]
        features.extend(histogram / channel.size)
        features.extend((channel.mean(), channel.std(), np.median(channel)))
    return features


def extract(rgb, recipe="full"):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected an RGB uint8 image.")
    if min(rgb.shape[:2]) < 3:
        raise ValueError("The crop must be at least 3 × 3 pixels.")
    color = rgb.astype(np.float64) / 255
    features = _color_features(color)
    if recipe != "rgb":
        features.extend(_color_features(rgb2hsv(color)))
    if recipe in {"full", "color_glcm", "color_lbp"}:
        gray = np.rint(rgb2gray(color) * 255).astype(np.uint8)
        if recipe in {"full", "color_glcm"}:
            matrix = graycomatrix(
                gray // 16, DISTANCES, ANGLES, levels=16, symmetric=True, normed=True
            )
            if np.any(matrix.sum(axis=(0, 1)) == 0):
                raise ValueError("Crop has no valid grayscale pairs for a texture offset.")
            # graycoprops defines correlation as 1 for a zero-variance marginal.
            for prop in PROPERTIES:
                features.extend(graycoprops(matrix, prop).ravel())
        if recipe in {"full", "color_lbp"}:
            codes = local_binary_pattern(gray, 8, 1, method="uniform")[1:-1, 1:-1]
            counts = np.bincount(codes.astype(np.intp).ravel(), minlength=10)
            features.extend(counts / codes.size)
    vector = np.asarray(features, dtype=np.float32)
    if vector.size != len(COLOR_SETS[recipe]) or not np.isfinite(vector).all():
        raise ValueError("Invalid feature vector.")
    return vector
