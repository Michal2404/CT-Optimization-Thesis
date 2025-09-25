# CT Optimization Thesis

This repository contains the experimentation code that accompanies the "Computed Tomography Pose Optimization" bachelor thesis. It bundles the tooling needed to generate pose quality grids, optimize acquisition trajectories, export trajectories to FLUX, and analyse reconstructions for a set of sample phantoms.

## Highlights
- Generate quality grids that score candidate CT poses by transmission metrics (`variation_metrics_mp.py`).
- Build geometrically independent pose sets and refine them with multiple optimisation strategies (`GIP_Generator.py`, `pose_optimization.py`).
- Export optimised trajectories to FLUX-compatible XML and inspect the resulting projections (`write_trajectory.py`, `plotting_helpers.py`).
- Post-process simulated reconstructions to benchmark segmentation and volume recovery quality (`mesh_reko.py`, `utils_mesh_reko.py`).

## Repository Structure
- `Code/` - Python scripts and helpers; see `Code/README` for a terse script-by-script summary.
- `Models/` - Sample STL phantoms that can be used as optimisation inputs.
- `Rekos/` - Reference reconstructions exported from sample experiments.
- `Thesis.pdf` - Bachelor thesis report that documents the methodology behind the code.

## Getting Started
1. **Prerequisites**: Python 3.9+ on Linux/macOS, `pip`, and system packages required by `trimesh` (e.g. `libgl`/`mesa`).
2. **Create a virtual environment**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```
3. **Install Python dependencies** (adjust as needed for your platform):
   ```bash
   pip install numpy scipy matplotlib trimesh tqdm icecream lxml scikit-image
   ```
   The reconstruction tooling (`mesh_reko.py`) additionally relies on `scikit-image` and `matplotlib`. If you encounter import errors (e.g. `meshreco`), make sure the corresponding helper module is on `PYTHONPATH`.
4. **Prepare working directories** inside `Code/` before running scripts (created on demand):
   ```bash
   mkdir -p "Code/histograms" "Code/heat maps" "Code/grids" "Code/plots"
   ```
   The trajectory export writes XML files to `../../FLUX_xml/` relative to `Code/`, so ensure that directory exists as well.

## Configuration
Adjust experiment parameters in `Code/config.py`:
- `MODEL` / `MODEL_ADDRESS` - selects the STL phantom.
- `VERSION` - optimisation flavour: `random`, `classic_opt`, or `normalsOBB_opt`.
- `STEP_SIZE` - angular resolution (degrees) for quality-grid sampling.
- `POSE_COUNT`, `ITERATIONS` - number of poses to optimise and SLSQP re-starts.
- `SOURCE_DISTANCE`, `DETECTOR_DISTANCE`, `DISTANCE_SOURCE_DETECTOR` - hardware geometry for projection sizing and trajectory export.
- `FILE_PATH` - name of the GIP text file consumed by `pose_optimization.py`.

## Typical Workflow
1. **Sample a quality grid**
   ```bash
   cd Code
   python variation_metrics_mp.py
   ```
   Generates normalised metric grids (`Code/grids/*.npy`) and heat maps (`Code/heat maps/*.jpg`). Execution scales with `STEP_SIZE` and uses `NUM_PROCESSES` workers.
2. **Generate initial poses**
   ```bash
   python GIP_Generator.py
   ```
   Stores geometrically independent poses in `Code/GIP_<n>.txt` using the configuration in `config.py`.
3. **Optimise pose set**
   ```bash
   python pose_optimization.py
   ```
   Loads the selected quality grid, rotates candidate poses to high-score regions, produces diagnostic plots, and writes an XML trajectory to `FLUX_xml/<model>_<grid_name>_<N>.xml`.
4. **Inspect projections**
   Review the saved histograms, projections, and mesh snapshots created in `Code/histograms/` and `Code/plots/` to validate the optimisation.
5. **Analyse reconstructions (optional)**
   Configure `mesh_reko.py` with the desired FLUX image folder and run:
   ```bash
   python mesh_reko.py
   ```
   The script reconstructs meshes from FLUX projections, exports STL files, and computes volume/size comparisons recorded in `Rekos/`.

## Additional Utilities
- `rotate_on_grid.py` - evaluates rotations directly on the grid without recomputing it.
- `plotting_helpers.py` - helper routines for 2D/3D visualisations of pose sets and projections.
- `variation_metrics_mp.py` - multiprocessing-enabled grid sampling; adapt for new metrics as needed.

## Further Reading
Consult `Thesis.pdf` for the theoretical background, derivations of the quality metrics, and detailed experiment descriptions that motivated this codebase.
