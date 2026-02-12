import argparse
import sys
import numpy as np
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.preprocessing.io_utils import load_3d_volume, save_mask_data
from src.preprocessing.segmentation_2d import segment_geometry_mask_2d


def main():
    parser = argparse.ArgumentParser(description="JAX-LaB Phase 1: 3D Volume Processing")
    parser.add_argument("--input", type=str, required=True, help="Path to input 3D TIFF")
    parser.add_argument("--outdir", type=str, default="data/processed", help="Directory for output 3D mask")
    parser.add_argument("--crop", type=str, help="XY Crop: x,y,w,h (e.g. '25,25,350,100')")
    parser.add_argument("--z_range", type=str, help="Z Crop: start,end (e.g. '125,425')")

    # Validated params from your 2D run
    parser.add_argument("--method", type=str, default="otsu")
    parser.add_argument("--median_radius", type=int, default=2)
    parser.add_argument("--fill_holes", action="store_true")

    args = parser.parse_args()

    # 1. Load Volume
    in_path = Path(args.input)
    print(f"Loading 3D volume from {in_path}...")

    crop_val = None
    if args.crop:
        crop_val = tuple(map(int, args.crop.split(",")))
        print(f"Applying XY crop: {crop_val}")

    z_range_val = None
    if args.z_range:
        z_range_val = tuple(map(int, args.z_range.split(",")))
        print(f"Applying Z crop: {z_range_val}")

    vol = load_3d_volume(in_path, crop_xy=crop_val, z_range=z_range_val)
    print(f"Volume Shape: {vol.shape} (Depth, Height, Width)")

    if vol.size == 0:
        print("Error: Volume is empty after cropping. Check your coordinates!")
        return

    # 2. Segment Slice-by-Slice
    print(f"Segmenting {vol.shape[0]} slices using {args.method}...")

    mask_3d = np.zeros(vol.shape, dtype=np.uint8)

    for z in range(vol.shape[0]):
        slice_2d = vol[z, :, :]
        mask_2d = segment_geometry_mask_2d(
            slice_2d,
            method=args.method,
            median_radius=args.median_radius,
            fill_holes=args.fill_holes,
            min_object_size=0,
        )
        mask_3d[z, :, :] = mask_2d

        if z % 10 == 0:
            print(f"Processed slice {z}/{vol.shape[0]}", end="\r")

    print("\nSegmentation complete.")

    # 3. Calculate 3D Porosity
    solid_voxels = np.count_nonzero(mask_3d)
    total_voxels = mask_3d.size
    porosity = 1.0 - (solid_voxels / total_voxels)

    print("--- 3D Results ---")
    print(f"Total Dimensions: {mask_3d.shape}")
    print(f"3D Porosity: {porosity:.2%}")

    # 4. Save
    out_path = Path(args.outdir)
    out_path.mkdir(parents=True, exist_ok=True)
    save_path = out_path / f"{in_path.stem}_3d_mask.npy"

    print(f"Saving 3D geometry to {save_path}...")
    save_mask_data(save_path, mask_3d)
    print("Done.")


if __name__ == "__main__":
    main()
