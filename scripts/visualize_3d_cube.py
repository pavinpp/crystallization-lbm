import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="JAX-LaB: True-Scale 3D Viewer")
    parser.add_argument("--input", type=str, required=True, help="Path to .npy 3D mask")
    parser.add_argument("--step", type=int, default=3, help="Downsampling step (try 3 or 4)")
    parser.add_argument("--res", type=float, default=1.0, help="Resolution in microns/pixel (default=1.0)")
    args = parser.parse_args()

    path = Path(args.input)
    if not path.exists():
        print(f"Error: {path} not found.")
        return

    # 1. Load Data
    print(f"Loading {path.name}...")
    vol = np.load(path)

    # 2. Downsample for plotting speed
    step = args.step
    # Matplotlib uses (X, Y, Z) order for aspect, but numpy is (Z, Y, X)
    vol_plot = vol.transpose(2, 1, 0)
    vol_small = vol_plot[::step, ::step, ::step]

    print(f"Original shape (Z,Y,X): {vol.shape}")
    print(f"Plot shape (X,Y,Z): {vol_small.shape}")

    # 3. Plot with True Scale
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(projection="3d")

    ax.voxels(vol_small, edgecolor="k", linewidth=0.1, alpha=0.8)

    dim_x, dim_y, dim_z = vol_small.shape
    ax.set_box_aspect((dim_x, dim_y, dim_z))

    # 4. Set Labels (Pixels or Microns)
    scale_label = "Pixels"
    mult = step
    if args.res != 1.0:
        scale_label = "Microns"
        mult = step * args.res

    ticks_x = np.linspace(0, dim_x, 5)
    ticks_y = np.linspace(0, dim_y, 5)
    ticks_z = np.linspace(0, dim_z, 5)

    ax.set_xticks(ticks_x)
    ax.set_yticks(ticks_y)
    ax.set_zticks(ticks_z)

    ax.set_xticklabels([f"{int(t * mult)}" for t in ticks_x])
    ax.set_yticklabels([f"{int(t * mult)}" for t in ticks_y])
    ax.set_zticklabels([f"{int(t * mult)}" for t in ticks_z])

    ax.set_xlabel(f"Width ({scale_label})")
    ax.set_ylabel(f"Height ({scale_label})")
    ax.set_zlabel(f"Depth ({scale_label})")
    ax.set_title(f"True Scale 3D Rock\n(Porosity: {1.0 - np.count_nonzero(vol) / vol.size:.1%})")

    print("Displaying plot... (Interact to rotate)")
    plt.show()


if __name__ == "__main__":
    main()
