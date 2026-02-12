import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="JAX-LaB Phase 1: 3D Ortho Viewer (True Scale)")
    parser.add_argument("--input", type=str, required=True, help="Path to .npy 3D mask")
    args = parser.parse_args()

    path = Path(args.input)
    if not path.exists():
        print(f"Error: {path} not found.")
        return

    # 1. Load Data
    print(f"Loading {path.name}...")
    vol = np.load(path)
    print(f"Shape: {vol.shape} (Z-Depth, Y-Height, X-Width)")
    print(f"Porosity: {1.0 - np.count_nonzero(vol) / vol.size:.2%}")

    # 2. Extract Middle Slices
    z_mid = vol.shape[0] // 2
    y_mid = vol.shape[1] // 2
    x_mid = vol.shape[2] // 2

    slice_xy = vol[z_mid, :, :]
    slice_xz = vol[:, y_mid, :]
    slice_yz = vol[:, :, x_mid]

    # 3. Plot with True Aspect Ratio
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))

    axes[0].set_title(f"XY Plane (Z={z_mid})\nTop Down")
    axes[0].imshow(slice_xy, cmap="gray", aspect="equal")
    axes[0].set_xlabel("X (Width)")
    axes[0].set_ylabel("Y (Height)")

    axes[1].set_title(f"XZ Plane (Y={y_mid})\nSide Cut")
    axes[1].imshow(slice_xz, cmap="gray", aspect="equal")
    axes[1].set_xlabel("X (Width)")
    axes[1].set_ylabel("Z (Depth)")

    axes[2].set_title(f"YZ Plane (X={x_mid})\nFront Cut")
    axes[2].imshow(slice_yz, cmap="gray", aspect="equal")
    axes[2].set_xlabel("Y (Height)")
    axes[2].set_ylabel("Z (Depth)")

    plt.tight_layout()

    out_png = path.parent / f"{path.stem}_ortho_true.png"
    plt.savefig(out_png, dpi=150)
    print(f"Saved true-scale plot to: {out_png}")


if __name__ == "__main__":
    main()
