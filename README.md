# Wall Heating Simulation
*A high-performance Python project for simulating wall-heating temperature distribution using Jacobi iteration, multiprocessing, Numba, CUDA, and CuPy.*

## 📖 Overview
This project explores different approaches for solving a wall-heating simulation problem on building floorplan data. The simulation estimates interior temperature distributions by repeatedly applying the **Jacobi iterative method** over a 2D grid.

The project compares several implementations of the same numerical problem:
- a NumPy CPU baseline
- a Numba JIT-compiled CPU version
- static and dynamic multiprocessing versions
- a custom CUDA kernel using `numba.cuda`
- CuPy-based GPU implementations

The goal is to evaluate how different parallelization and acceleration strategies affect runtime, scalability, and speedup.

---

## 🚀 Features
- Simulates temperature distribution on 2D building grids
- Uses Jacobi iteration with convergence checking
- Supports a simple NumPy baseline implementation
- Includes Numba JIT acceleration for CPU execution
- Supports multiprocessing with both static and dynamic scheduling
- Includes GPU implementations using CUDA and CuPy
- Generates visualizations of input floorplans and simulation results
- Produces timing output for performance comparison
- Includes HPC job scripts for running experiments on a cluster
- Saves final statistics such as mean temperature and temperature spread

---

## 📁 Project Structure

```
Wallheating/
└── wallheating/
    ├── src/
    │   ├── baseline.py                 # NumPy CPU baseline
    │   ├── common.py                   # Shared constants and helper functions
    │   ├── jit_jacobi.py               # Numba JIT CPU implementation
    │   ├── mp_static.py                # Multiprocessing with static scheduling
    │   ├── mp_dynamic.py               # Multiprocessing with dynamic scheduling
    │   ├── mp_dynamic_jit.py           # Dynamic multiprocessing + Numba JIT
    │   ├── cuda_jacobi.py              # Custom CUDA kernel using numba.cuda
    │   ├── cupy_jacobi.py              # CuPy GPU implementation
    │   ├── cupy_jacobi_optimized.py    # Optimized CuPy implementation
    │   ├── full_run_jit_dynamic.py     # Full dataset run with dynamic JIT
    │   ├── profile_jacobi.py           # Profiling script
    │   ├── visualize_input.py          # Input floorplan visualization
    │   ├── visualize_results.py        # Simulation result visualization
    │   ├── Speedup_Graph.py            # Speedup and Amdahl-law plots
    │   ├── Final_results.py            # Final result analysis
    │   └── was/                        # Additional experiment files
    │
    ├── jobs/
    │   ├── run_baseline.sh             # HPC job for baseline run
    │   ├── run_jit_baseline.sh         # HPC job for JIT baseline
    │   ├── run_static.sh               # HPC job for static multiprocessing
    │   ├── run_dynamic.sh              # HPC job for dynamic multiprocessing
    │   ├── run_dynamic_jit.sh          # HPC job for dynamic JIT version
    │   ├── run_cuda.sh                 # HPC job for CUDA version
    │   ├── run_cupy.sh                 # HPC job for CuPy version
    │   ├── run_cupy_opt.sh             # HPC job for optimized CuPy version
    │   ├── run_profile.sh              # HPC profiling job
    │   └── run_full.sh                 # Full experiment run
    │
    └── results/
        ├── input_visualization.png
        ├── simulation_results.png
        ├── Speedup_Graph.png
        ├── Distribution_of_Mean_Temperatures.png
        ├── final_results.csv
        └── *.out                       # Runtime logs from HPC jobs
```

---

## 📌 Key Components

**`baseline.py`**  
Runs the plain NumPy version of the Jacobi solver. This is used as the reference implementation for timing and correctness comparisons.

**`jit_jacobi.py`**  
Uses `numba.njit` to compile the Jacobi loop and speed up CPU execution.

**`mp_static.py`**  
Uses Python multiprocessing with static scheduling, where building simulations are distributed across workers in fixed chunks.

**`mp_dynamic.py`**  
Uses dynamic scheduling with `imap_unordered`, allowing workers to receive new tasks as soon as they finish previous ones.

**`mp_dynamic_jit.py`**  
Combines multiprocessing with the Numba JIT implementation for faster parallel CPU execution.

**`cuda_jacobi.py`**  
Implements Jacobi iteration using a custom CUDA kernel through `numba.cuda`.

**`cupy_jacobi.py`**  
Ports the NumPy Jacobi logic to CuPy so the computation can run on the GPU.

**`cupy_jacobi_optimized.py`**  
Improves the CuPy version by using `cp.where` to update masked grid values more efficiently.

**`full_run_jit_dynamic.py`**  
Runs the optimized dynamic JIT approach on all building IDs and writes final statistics to `results/final_results.csv`.

**`jobs/`**  
Contains shell scripts for submitting experiments to an HPC cluster using BSUB.

**`results/`**  
Stores generated plots, CSV results, and output logs from experiments.

---

## 🛠️ Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Numba
- Numba CUDA
- CuPy
- Python multiprocessing
- BSUB / LSF job scripts for HPC execution

---

## ⚙️ Setup

### 1. Clone the repository

```bash
git clone https://github.com/AsianDr/Wallheating.git
cd Wallheating/wallheating
```

### 2. Create a Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install CPU dependencies

```bash
pip install numpy pandas matplotlib numba
```

### 4. Install GPU dependencies, optional

For CuPy and CUDA-based scripts, install a CuPy version that matches your CUDA version.

Example:

```bash
pip install cupy-cuda12x
```

You also need a CUDA-capable GPU and a working CUDA runtime for the CUDA and CuPy implementations.

---

## 📂 Dataset Requirement

The scripts expect a dataset of building grids and masks. Most scripts currently use this hard-coded dataset path:

```python
/dtu/projects/02613_2025/data/modified_swiss_dwellings/
```

The expected files include:

```text
building_ids.txt
<building_id>_domain.npy
<building_id>_interior.npy
```

Before running locally, update the `LOAD_DIR` variable inside the scripts to point to your own dataset location.

---

## ▶️ How to Run

Go to the source directory:

```bash
cd wallheating/src
```

### Run the NumPy baseline

```bash
python3 baseline.py 20
```

### Run the Numba JIT version

```bash
python3 jit_jacobi.py 20
```

### Run static multiprocessing

```bash
python3 mp_static.py 60 4
```

Where:
- `60` is the number of buildings
- `4` is the number of worker processes

### Run dynamic multiprocessing

```bash
python3 mp_dynamic.py 60 4 1
```

Where:
- `60` is the number of buildings
- `4` is the number of worker processes
- `1` is the chunk size

### Run dynamic multiprocessing with JIT

```bash
python3 mp_dynamic_jit.py 60 4 1
```

### Run the CUDA implementation

```bash
python3 cuda_jacobi.py
```

### Run the CuPy implementation

```bash
python3 cupy_jacobi.py
```

### Run the optimized CuPy implementation

```bash
python3 cupy_jacobi_optimized.py
```

---

## 📊 Visualizations

### Visualize input floorplans

```bash
python3 visualize_input.py
```

This generates:

```text
results/input_visualization.png
```

### Visualize simulation results

```bash
python3 visualize_results.py
```

This generates:

```text
results/simulation_results.png
```

### Plot speedup results

```bash
python3 Speedup_Graph.py
```

This plots measured speedup, Amdahl-law comparison, residuals, and parallel efficiency.

### Analyze final results

```bash
python3 Final_results.py
```

This reads `final_results.csv` and reports aggregate statistics such as average mean temperature and temperature distribution.

---

## 🧪 Running on HPC

The `jobs/` folder contains BSUB scripts for running the experiments on a cluster.

Example:

```bash
cd wallheating/jobs
bsub < run_baseline.sh
bsub < run_dynamic_jit.sh
bsub < run_cuda.sh
```

The job scripts activate a conda environment, run the selected Python script, and save output logs in the `results/` directory.

---

## 📈 Output

The project prints timing information such as:

```text
N=20, total_seconds=..., per_instance=...
STATIC N=60, P=4, total_seconds=..., per_instance=...
DYNAMIC N=60, P=4, chunksize=1, total_seconds=..., per_instance=...
DYN+JIT N=60, P=4, chunksize=1, total_seconds=..., per_instance=...
```

The full run writes a CSV file with the following columns:

```text
building_id
mean_temp
std_temp
pct_above_18
pct_below_15
```

---

## ⚠️ Notes

- The dataset is not included in the repository.
- Several scripts contain a hard-coded DTU dataset path, so `LOAD_DIR` must be updated before running locally.
- GPU scripts require compatible CUDA drivers and GPU hardware.
- HPC job scripts contain absolute paths that may need to be changed for another system.
- Some result files may be generated only after running the corresponding scripts.

---

## 📄 License

No license file is currently included in the repository. Add a license before sharing, publishing, or reusing the project publicly.
