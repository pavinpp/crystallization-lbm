import os
import numpy as np
import imageio.v3 as iio
from pathlib import Path
from typing import Union, Tuple, Optional


def load_2d_image(path: Union[str, Path], crop: Tuple[int, int, int, int] = None) -> np.ndarray:
    """
    Loads a 2D image from path, normalizes to [0, 1] float32.
    Handles grayscale conversion if RGB.

    Args:
        path: Path to the image file.
        crop: Optional tuple (x, y, w, h) to crop the image.

    Returns:
        np.ndarray: 2D array of float32 in range [0, 1].
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found at {path}")

    # Load image
    img = iio.imread(path)

    # Handle 3D stacks (take middle slice if accidentally provided)
    if img.ndim == 3:
        # Check if it's RGB (H, W, 3) or a Stack (D, H, W)
        if img.shape[-1] == 3:
            # RGB to Grayscale: simple average or luminance
            img = np.dot(img[..., :3], [0.2989, 0.5870, 0.1140])
        else:
            print(f"Warning: 3D stack detected {img.shape}. Taking middle slice.")
            mid = img.shape[0] // 2
            img = img[mid]

    # Convert to float32 [0, 1]
    if img.dtype == np.uint8:
        img = img.astype(np.float32) / 255.0
    elif img.dtype == np.uint16:
        img = img.astype(np.float32) / 65535.0
    else:
        # Min-max normalize if unknown range
        img = img.astype(np.float32)
        img -= img.min()
        if img.max() > 0:
            img /= img.max()

    # Crop if requested
    if crop:
        x, y, w, h = crop
        img = img[y:y + h, x:x + w]

    return img


def save_mask_preview(path: Union[str, Path], mask: np.ndarray):
    """Saves a binary mask as a PNG for visualization."""
    # Convert 0/1 to 0/255 uint8
    preview = (mask * 255).astype(np.uint8)
    iio.imwrite(path, preview)


def save_mask_data(path: Union[str, Path], mask: np.ndarray):
    """Saves a binary mask as a .npy file for simulation use."""
    np.save(path, mask.astype(np.uint8))


def load_3d_volume(
    path: Union[str, Path],
    crop_xy: Optional[Tuple[int, int, int, int]] = None,
    z_range: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """
    Loads a 3D TIFF stack and normalizes to [0, 1] float32.

    Args:
        path: Path to the TIFF file.
        crop_xy: Optional tuple (x, y, w, h) to crop the X-Y plane of every slice.
        z_range: Optional tuple (z_start, z_end) to crop the Z-depth.

    Returns:
        np.ndarray: 3D array of float32 (Depth, Height, Width).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found at {path}")

    # Load volume
    vol = iio.imread(path)

    # Ensure it is 3D (Z, Y, X)
    if vol.ndim == 2:
        vol = vol[np.newaxis, ...]

    # Normalize to float32 [0, 1]
    if vol.dtype == np.uint8:
        vol = vol.astype(np.float32) / 255.0
    elif vol.dtype == np.uint16:
        vol = vol.astype(np.float32) / 65535.0
    else:
        vol = vol.astype(np.float32)
        vol -= vol.min()
        if vol.max() > 0:
            vol /= vol.max()

    # Apply Z crop (Depth)
    if z_range:
        z_start, z_end = z_range
        z_start = max(0, z_start)
        z_end = min(vol.shape[0], z_end)
        vol = vol[z_start:z_end, :, :]

    # Apply 2D crop (X, Y) to the whole volume
    # Note: imageio loads as (Z, Y, X)
    if crop_xy:
        x, y, w, h = crop_xy
        vol = vol[:, y:y + h, x:x + w]

    return vol


