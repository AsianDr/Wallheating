"""Task 1: Visualize 3 floorplan inputs (domain + interior mask)."""
import numpy as np
import matplotlib.pyplot as plt
from os.path import join

LOAD_DIR = "/dtu/projects/02613_2025/data/modified_swiss_dwellings/"
SIZE = 512

def load_data(load_dir, bid):
    u = np.zeros((SIZE + 2, SIZE + 2), dtype=np.float32)
    u[1:-1, 1:-1] = np.load(join(load_dir, f"{bid}_domain.npy")).astype(np.float32)
    interior_mask = np.load(join(load_dir, f"{bid}_interior.npy")).astype(bool)
    return u, interior_mask

def main():
    with open(join(LOAD_DIR, "building_ids.txt"), "r") as f:
        bids = f.read().splitlines()

    # Pick 3 buildings: indices 0, 9, 64
    selected = [bids[0], bids[9], bids[64]]

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    for col, bid in enumerate(selected):
        u0, interior_mask = load_data(LOAD_DIR, bid)

        # Top row: domain (u0)
        ax = axes[0, col]
        im = ax.imshow(u0, cmap="hot", origin="upper")
        ax.set_title(f"Domain (u0)\nBuilding {bid}")
        plt.colorbar(im, ax=ax, fraction=0.046)

        # Bottom row: interior mask
        ax = axes[1, col]
        ax.imshow(interior_mask, cmap="gray", origin="upper")
        ax.set_title(f"Interior Mask\nBuilding {bid}")

    plt.tight_layout()
    plt.savefig("results/input_visualization.png", dpi=150)
    print("Saved results/input_visualization.png")

if __name__ == "__main__":
    main()
