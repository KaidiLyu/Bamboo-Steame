"""Spatial cleanup for attribution maps and binary explanation masks."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

_NEIGHBORS = ndimage.generate_binary_structure(2, 2)


def component_areas(mask: np.ndarray) -> np.ndarray:
    """Areas of foreground components, including diagonally adjacent pixels."""
    labels, _ = ndimage.label(mask, structure=_NEIGHBORS)
    return np.bincount(labels.ravel())[1:]


def remove_fragments(masks: np.ndarray, min_size: int) -> np.ndarray:
    """Discard 8-connected components smaller than min_size in each HW mask."""
    if not isinstance(min_size, (int, np.integer)) or min_size < 0:
        raise ValueError("min_size must be a nonnegative integer")
    masks = np.asarray(masks, dtype=bool)
    if masks.ndim != 3:
        raise ValueError("masks must be [N,H,W]")
    if min_size <= 1:
        return masks
    cleaned = np.empty_like(masks)
    for i, mask in enumerate(masks):
        labels, _ = ndimage.label(mask, structure=_NEIGHBORS)
        keep = np.bincount(labels.ravel()) >= min_size
        keep[0] = False
        cleaned[i] = keep[labels]
    return cleaned


def smooth_maps(maps: np.ndarray, sigma: float) -> np.ndarray:
    """Smooth only the spatial dimensions of independent attribution maps."""
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("smooth_sigma must be finite and nonnegative")
    if maps.ndim != 3:
        raise ValueError("maps must be [N,H,W]")
    if sigma == 0:
        return maps
    dtype = np.result_type(maps.dtype, np.float32)
    return ndimage.gaussian_filter(
        maps.astype(dtype, copy=False), sigma=(0, sigma, sigma), mode="reflect"
    )
