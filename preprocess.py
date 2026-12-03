"""TumorNetX preprocessing.

This file is an exact copy of Section 11 of the training notebook.
Do not change the order of operations: the checkpoints were trained on
images prepared by this pipeline.

Input : an uploaded image (bytes) or a file path
Output: uint8 RGB image with shape (320, 320, 3), values in [0, 255]

The model then receives float32 values in [0, 1].
"""

from __future__ import annotations

import cv2
import numpy as np

IMAGE_SIZE = 320

USE_BRAIN_CROP = True
USE_FLATFIELD = True
USE_INTENSITY_NORM = True
USE_ENHANCEMENT = True
USE_MULTI_CHANNEL = True
SHARPEN = 0.3


def crop_brain(gray: np.ndarray, margin: float = 0.04, min_area: float = 0.10) -> np.ndarray:
    """Crop the largest bright region (the brain) with a small margin."""
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thr, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(
        (blur > max(8, 0.5 * thr)).astype(np.uint8),
        cv2.MORPH_OPEN,
        np.ones((5, 5), np.uint8),
    )
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return gray
    x, y, bw, bh = cv2.boundingRect(max(cnts, key=cv2.contourArea))
    if bw * bh < min_area * h * w:
        return gray
    mx, my = int(margin * bw), int(margin * bh)
    return gray[max(0, y - my):min(h, y + bh + my), max(0, x - mx):min(w, x + bw + mx)]


def pad_square_resize(g: np.ndarray, size: int) -> np.ndarray:
    """Pad to a square with black pixels, then resize to (size, size)."""
    h, w = g.shape
    s = max(h, w)
    canvas = np.zeros((s, s), g.dtype)
    canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = g
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def norm_intensity(g: np.ndarray, lo: float = 1.0, hi: float = 99.5) -> np.ndarray:
    """Percentile intensity normalisation, ignoring the black background."""
    fg = g[g > 5]
    v = fg if fg.size > 0.05 * g.size else g.ravel()
    a, b = np.percentile(v, [lo, hi])
    return g if b - a < 1 else np.clip((g.astype(np.float32) - a) / (b - a) * 255.0, 0, 255).astype(np.uint8)


def flatfield(g: np.ndarray, sigma: float = 24) -> np.ndarray:
    """Remove smooth illumination changes (bias field)."""
    m = (g > 5).astype(np.float32)
    gf = g.astype(np.float32)
    bg = cv2.GaussianBlur(gf * m, (0, 0), sigma) / (cv2.GaussianBlur(m, (0, 0), sigma) + 1e-3)
    return np.clip(np.where(m > 0, gf / (bg + 1e-3), 0.0) * 128.0, 0, 255).astype(np.uint8)


def enhance_rgb(img_rgb: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    """Create the 3-channel model input: normalised, CLAHE, high-frequency detail."""
    g = img_rgb[..., 0]
    if USE_FLATFIELD:
        g = flatfield(g)
    if USE_INTENSITY_NORM:
        g = norm_intensity(g)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(g)
    if USE_MULTI_CHANNEL:
        detail = cv2.addWeighted(g, 2.0, cv2.GaussianBlur(g, (0, 0), 2.0), -1.0, 0)
        return np.stack([g, clahe, detail], axis=2)
    out = clahe
    if SHARPEN > 0:
        out = cv2.addWeighted(out, 1 + SHARPEN, cv2.GaussianBlur(out, (0, 0), 1.5), -SHARPEN, 0)
    return np.repeat(out[..., None], 3, axis=2)


def read_rgb(path: str) -> np.ndarray:
    """Read an image from disk and apply brain crop + square resize."""
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise ValueError(f"Could not read image: {path}")
    if USE_BRAIN_CROP:
        g = crop_brain(g)
    return np.repeat(pad_square_resize(g, IMAGE_SIZE)[..., None], 3, axis=2)


def load_rgb(path: str) -> np.ndarray:
    """Read an image and apply the full preprocessing pipeline."""
    img = read_rgb(path)
    return enhance_rgb(img) if USE_ENHANCEMENT else img


def load_image_bytes(data: bytes) -> np.ndarray:
    """Decode uploaded image bytes and apply the full preprocessing pipeline."""
    arr = np.frombuffer(data, dtype=np.uint8)
    g = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise ValueError("Could not read this file as an image. Please upload a JPG/PNG/BMP/TIFF file.")
    if USE_BRAIN_CROP:
        g = crop_brain(g)
    img = np.repeat(pad_square_resize(g, IMAGE_SIZE)[..., None], 3, axis=2)
    return enhance_rgb(img) if USE_ENHANCEMENT else img
