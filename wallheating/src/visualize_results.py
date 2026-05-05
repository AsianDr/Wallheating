"""Task 3: Visualize simulation results — temperature heatmaps + histograms."""
import os
import numpy as np
import matplotlib.pyplot as plt
from os.path import join

LOAD_DIR = "/dtu/projects/02613_2025/data/modified_swiss_dwellings/"
SIZE = 512
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, "..", "results")
MAX_ITER = 20_000
ATOL = 1e-4

def load_data(load_dir, bid):
    u = np.zeros((SIZE + 2, SIZE + 2), dtype=np.float32)
    u[1:-1, 1:-1] = np.load(join(load_dir, f"{bid}_domain.npy")).astype(np.float32)
    interior_mask = np.load(join(load_dir, f"{bid}_interior.npy")).astype(bool)
    return u, interior_mask

def jacobi_numpy(u0, interior_mask, max_iter, atol):
    u = u0.copy()
    for _ in range(max_iter):
        u_new = 0.25 * (u[1:-1, :-2] + u[1:-1, 2:] + u[:-2, 1:-1] + u[2:, 1:-1])
        new_vals = u_new[interior_mask]
        old_vals = u[1:-1, 1:-1][interior_mask]
        delta = np.max(np.abs(old_vals - new_vals))
        u[1:-1, 1:-1][interior_mask] = new_vals
        if delta < atol:
            break
    return u

def main():
    with open(join(LOAD_DIR, "building_ids.txt"), "r") as f:
        bids = f.read().splitlines()

    selected = [bids[0], bids[9], bids[64]]

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    for col, bid in enumerate(selected):
        u0, interior_mask = load_data(LOAD_DIR, bid)
        u = jacobi_numpy(u0, interior_mask, MAX_ITER, ATOL)

        ax = axes[0, col]
        u_vis = u.copy()
        padded_mask = np.zeros_like(u, dtype=bool)
        padded_mask[1:-1, 1:-1] = interior_mask
        u_vis[~padded_mask] = np.nan
        im = ax.imshow(u_vis, cmap="hot", origin="upper")
        ax.set_title(f"Temperature\nBuilding {bid}")
        plt.colorbar(im, ax=ax, fraction=0.046)

        ax = axes[1, col]
        interior_temps = u[1:-1, 1:-1][interior_mask]
        ax.hist(interior_temps, bins=50, color="steelblue", edgecolor="black")
        ax.set_xlabel("Temperature")
        ax.set_ylabel("Count")
        ax.set_title(f"Interior Temp Distribution\nBuilding {bid}")

    plt.tight_layout()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    plt.savefig(os.path.join(RESULTS_DIR, "simulation_results.png"), dpi=150)
    print("Saved results/simulation_results.png")

if __name__ == "__main__":
    main()
