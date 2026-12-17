from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

DEFAULT_FRAME_CHANGE_METHOD = "ssim"
DEFAULT_SSIM_THRESHOLD = 90
DEFAULT_TIGHT_BOX_SSIM_THRESHOLD = 80
DEFAULT_BLOCK_SIZE = 8
DEFAULT_MAE_THRESHOLD = 2.5


def _window_starts(length: int, window: int, stride: int) -> NDArray[np.intp]:
    last_start = length - window
    starts = np.arange(0, last_start + 1, min(stride, last_start + 1), dtype=np.intp)
    if starts[-1] != last_start:
        starts = np.append(starts, last_start)
    return starts


def max_block_mae(previous: NDArray[np.uint8], current: NDArray[np.uint8], block_size: int) -> float:
    """Return the largest window MAE between two equally sized 8-bit luma images."""
    height, width = current.shape
    window_height = min(height, block_size)
    window_width = min(width, block_size)
    stride = max(1, block_size // 2)

    difference = np.subtract(current, previous, dtype=np.int16)
    np.abs(difference, out=difference)
    integral = np.zeros((height + 1, width + 1), dtype=np.int64)
    sums = integral[1:, 1:]
    np.cumsum(difference, axis=0, dtype=np.int64, out=sums)
    np.cumsum(sums, axis=1, out=sums)

    top = _window_starts(height, window_height, stride)[:, None]
    left = _window_starts(width, window_width, stride)
    bottom = top + window_height
    right = left + window_width
    window_sums = integral[bottom, right] - integral[top, right]
    window_sums -= integral[bottom, left]
    window_sums += integral[top, left]
    return float(window_sums.max()) / (window_height * window_width)
