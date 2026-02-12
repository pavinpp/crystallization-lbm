import numpy as np
from skimage.filters import median, threshold_otsu, threshold_local
from skimage.morphology import disk, remove_small_objects, binary_closing, binary_opening
from scipy import ndimage


def segment_geometry_mask_2d(
    img: np.ndarray,
    method: str = "otsu",
    invert: bool = False,
    median_radius: int = 1,
    min_object_size: int = 200,
    fill_holes: bool = False,
    manual_thresh_val: float = 0.5,
) -> np.ndarray:
    """
    Segments a 2D grayscale image into a binary mask (1=Solid, 0=Pore).

    Args:
        img: Input 2D float32 image [0,1].
        method: "otsu", "adaptive", or "manual".
        invert: If True, treats bright pixels as Pore and dark as Solid.
                (Standard Micro-CT: Bright=Solid/Bead, Dark=Pore/Air).
                If invert=False (default): Bright=Solid (1), Dark=Pore (0).
        median_radius: Radius for median filter denoising.
        min_object_size: Minimum size (in pixels) of solid objects to keep.
        fill_holes: If True, fills holes within solid objects.
        manual_thresh_val: Threshold value if method is "manual".

    Returns:
        mask: uint8 binary array (0 and 1).
    """

    # 1. Denoise
    if median_radius > 0:
        denoised = median(img, disk(median_radius))
    else:
        denoised = img.copy()

    # 2. Thresholding
    if method == "otsu":
        thresh = threshold_otsu(denoised)
        # Standard: Solid is bright (> thresh)
        binary = denoised > thresh
    elif method == "adaptive":
        # block_size must be odd
        block_size = 35
        thresh = threshold_local(denoised, block_size, offset=0.02)
        binary = denoised > thresh
    elif method == "manual":
        binary = denoised > manual_thresh_val
    else:
        raise ValueError(f"Unknown method: {method}")

    # 3. Inversion Logic
    # Default (invert=False): Binary=True (Bright) -> Solid (1)
    # If invert=True: Binary=True (Bright) -> Pore (0) => Binary=False -> Solid (1)
    if invert:
        mask = ~binary
    else:
        mask = binary

    # 4. Morphology Cleanup
    # Remove small speckles (small solids)
    if min_object_size > 0:
        mask = remove_small_objects(mask, min_size=min_object_size)

    # Optional closing (connects nearby solids)
    # mask = binary_closing(mask, disk(1))

    # Fill holes (pores inside solids)
    if fill_holes:
        mask = ndimage.binary_fill_holes(mask)

    return mask.astype(np.uint8)
