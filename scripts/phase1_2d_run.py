import argparse
import sys
import numpy as np
from pathlib import Path

# Add src to path so we can import modules
sys.path.append(str(Path(__file__).parent.parent))

from src.preprocessing.io_utils import load_2d_image, save_mask_data, save_mask_preview
from src.preprocessing.segmentation_2d import segment_geometry_mask_2d
from src.preprocessing.qc_2d import generate_qc_report


def create_synthetic_demo_image(size=512):
    """Creates a synthetic image resembling packed beads."""
    from skimage.draw import disk
    from scipy.ndimage import gaussian_filter

    img = np.zeros((size, size), dtype=np.float32)

    # Draw random circles (beads)
    np.random.seed(42)
    for _ in range(40):
        r = np.random.randint(30, 80)
        c_r = np.random.randint(0, size)
        c_c = np.random.randint(0, size)
        rr, cc = disk((c_r, c_c), r, shape=img.shape)
        img[rr, cc] = 1.0  # Beads are bright

    # Add noise
    noise = np.random.normal(0, 0.1, img.shape)
    img += noise

    # Smooth slightly to simulate CT blur
    img = gaussian_filter(img, sigma=1)

    # Normalize
    img = (img - img.min()) / (img.max() - img.min())
    return img


def main():
    parser = argparse.ArgumentParser(description="JAX-LaB Phase 1: 2D Segmentation Pipeline")

    parser.add_argument("--input", type=str, help="Path to input 2D image")
    parser.add_argument("--demo", action="store_true", help="Run with synthetic demo data")

    parser.add_argument("--outdir", type=str, default="data/processed", help="Directory for output masks")
    parser.add_argument("--qcdir", type=str, default="data/qc", help="Directory for QC reports")

    # Segmentation params
    parser.add_argument("--method", type=str, choices=["otsu", "adaptive", "manual"], default="otsu")
    parser.add_argument("--manual_thresh", type=float, default=0.5, help="Threshold for manual method")
    parser.add_argument("--invert", action="store_true", help="Invert solid/pore assumption (default: Bright=Solid)")
    parser.add_argument("--median_radius", type=int, default=2, help="Radius for median denoising")
    parser.add_argument("--min_object_size", type=int, default=100, help="Min pixels to keep as solid object")
    parser.add_argument("--fill_holes", action="store_true", help="Fill holes inside solid objects")
    parser.add_argument("--crop", type=str, help="Crop x,y,w,h (e.g., '100,100,300,300')")

    args = parser.parse_args()

    # 1. Setup Input
    if args.demo:
        print("Running in DEMO mode with synthetic data...")
        img = create_synthetic_demo_image()
        stem = "synthetic_beads_demo"
    elif args.input:
        in_path = Path(args.input)
        if not in_path.exists():
            print(f"Error: Input file {args.input} not found.")
            sys.exit(1)

        crop_val = None
        if args.crop:
            crop_val = tuple(map(int, args.crop.split(",")))

        print(f"Loading {in_path}...")
        img = load_2d_image(in_path, crop=crop_val)
        stem = in_path.stem
    else:
        print("Error: Must provide --input PATH or --demo")
        parser.print_help()
        sys.exit(1)

    # 2. Run Segmentation
    print(f"Segmenting using method: {args.method}...")
    mask = segment_geometry_mask_2d(
        img,
        method=args.method,
        invert=args.invert,
        median_radius=args.median_radius,
        min_object_size=args.min_object_size,
        fill_holes=args.fill_holes,
        manual_thresh_val=args.manual_thresh,
    )

    # 3. Save Outputs
    out_path = Path(args.outdir)
    out_path.mkdir(parents=True, exist_ok=True)

    npy_path = out_path / f"{stem}_mask.npy"
    png_path = out_path / f"{stem}_mask.png"

    print(f"Saving geometry mask to {npy_path}...")
    save_mask_data(npy_path, mask)
    save_mask_preview(png_path, mask)

    # 4. Run QC
    print("Generating QC report...")
    metrics = generate_qc_report(
        img,
        mask,
        stem,
        args.qcdir,
        args.method,
    )

    print("\n--- Processing Complete ---")
    print(f"Solid Fraction: {metrics['solid_fraction']:.2%}")
    print(f"Porosity:       {metrics['porosity']:.2%}")
    print(f"QC Report saved to {args.qcdir}")


if __name__ == "__main__":
    main()
