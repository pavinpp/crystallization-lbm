# JAX-LaB Crystallization Project - Phase 1: 2D Preprocessing

This module implements the initial Digital Rock Physics (DRP) workflow: converting raw 2D micro-CT slices into simulation-ready binary masks.

## Setup

1. Create a virtual environment:
   ```bash
   python -m venv venv
   # Windows:
   .\venv\Scripts\activate
   # Mac/Linux:
   source venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Demo Mode

Run with synthetic data to verify the pipeline works:

```bash
python scripts/phase1_2d_run.py --demo
```

Check `data/qc` for the visualization report.

### 2. Real Data Processing

To process a single TIFF or PNG slice:

```bash
python scripts/phase1_2d_run.py --input path/to/slice.tif --method otsu --fill_holes
```

### 3. Key Arguments

- `--method`: `otsu` (default), `adaptive`, or `manual`.
- `--invert`: Use if your image has bright pores and dark solids (unusual for CT).
- `--crop x,y,w,h`: To process only a sub-region.
- `--median_radius`: Controls denoising strength (default 2).

### 4. 3D Volume Processing

Process a full TIFF stack into a 3D mask:

```bash
python scripts/phase1_3d_run.py --input path/to/stack.tif --method otsu --fill_holes --crop 25,25,350,100 --z_range 125,425
```

Key 3D arguments:

- `--crop x,y,w,h`: XY crop applied to every slice.
- `--z_range start,end`: Z crop (depth slice range) to remove empty space above/below the sample.

## Outputs

- **data/processed/**: Contains the `.npy` binary mask (for simulation) and a `.png` preview.
- **data/qc/**: Contains a composite QC image (histogram + overlay) and a JSON report with porosity metrics.

## Interpreting QC

- **Histogram**: Should ideally be bimodal (two peaks). The red line shows the Otsu threshold.
- **Overlay**: Red lines should trace the edges of the beads accurately.
- **Porosity**: Expected range for loose bead packs is ~35-40%. If you see 0% or 100%, check if the image needs inversion or a different threshold method.

### Instructions for Running

To run this in your Windows PowerShell environment:

1.  **Create the environment:**
    ```powershell
    python -m venv venv
    .\venv\Scripts\activate
    pip install -r requirements.txt
    ```

2.  **Test with Demo:**
    ```powershell
    python scripts/phase1_2d_run.py --demo
    ```
    * This will create `data/qc/synthetic_beads_demo_qc.png`. Open this image to verify the code is working.

3.  **Run on a real file (example):**
    ```powershell
    python scripts/phase1_2d_run.py --input "C:\path\to\your\image.tif" --method otsu --fill_holes
    ```

This structure is strictly 2D for now but modular enough to wrap in a loop for 3D stacks later. The `qc_2d.py` generates the side-by-side verification image essential for checking if the segmentation "looks right" before running heavy simulations.
