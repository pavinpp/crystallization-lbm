import numpy as np
import matplotlib.pyplot as plt
from skimage.filters import threshold_otsu
from skimage.measure import label
from skimage.segmentation import mark_boundaries
import json
from pathlib import Path


def generate_qc_report(
    original: np.ndarray,
    mask: np.ndarray,
    filename_stem: str,
    out_dir: Path,
    method: str,
) -> dict:
    """
    Generates a visual QC plot with coordinate grids and a JSON metrics report.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Metrics ---
    total_pixels = mask.size
    solid_pixels = np.count_nonzero(mask)
    pore_pixels = total_pixels - solid_pixels

    solid_fraction = solid_pixels / total_pixels
    porosity = pore_pixels / total_pixels

    # Connected components
    solid_labels = label(mask)
    pore_labels = label(1 - mask)
    n_solid_components = solid_labels.max()
    n_pore_components = pore_labels.max()

    metrics = {
        "filename": filename_stem,
        "dimensions": mask.shape,
        "method": method,
        "solid_fraction": round(float(solid_fraction), 4),
        "porosity": round(float(porosity), 4),
        "solid_components_count": int(n_solid_components),
        "pore_components_count": int(n_pore_components),
    }

    # Save JSON
    json_path = out_dir / f"{filename_stem}_report.json"
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=2)

    # --- Visualization ---
    # Use a larger figure size to ensure grids are readable
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # 1. Raw + Histogram
    ax0 = axes[0]
    ax0.set_title("Raw Image Histogram")
    ax0.hist(original.ravel(), bins=64, range=(0, 1), color="gray", alpha=0.7)
    try:
        otsu_val = threshold_otsu(original)
        ax0.axvline(otsu_val, color="r", linestyle="--", label=f"Otsu: {otsu_val:.2f}")
        ax0.legend()
    except Exception:
        pass

    # Helper to add grid to image axes
    def add_grid(ax, title):
        ax.set_title(title)
        ax.axis("on")
        ax.grid(color="white", linestyle="--", linewidth=0.5, alpha=0.5)
        ax.set_xlabel("X (pixels)")
        ax.set_ylabel("Y (pixels)")

    # 2. Mask
    ax1 = axes[1]
    add_grid(ax1, "Segmentation Mask (Solid=1/Yellow)")
    ax1.imshow(mask, cmap="viridis", interpolation="nearest")

    # 3. Overlay
    ax2 = axes[2]
    add_grid(ax2, "Boundary Overlay (Red)")
    # mark_boundaries creates an RGB image with boundaries in red (default)
    overlay = mark_boundaries(original, mask, color=(1, 0, 0), mode="thick")
    ax2.imshow(overlay)

    plt.tight_layout()
    qc_plot_path = out_dir / f"{filename_stem}_qc.png"
    plt.savefig(qc_plot_path, dpi=150)
    plt.close()

    return metrics
