"""Task 4: Line-profile the jacobi solver using kernprof."""
import numpy as np
from os.path import join

LOAD_DIR = "/dtu/projects/02613_2025/data/modified_swiss_dwellings/"
SIZE = 512
MAX_ITER = 20_000
ATOL = 1e-4

def load_data(load_dir, bid):
    u = np.zeros((SIZE + 2, SIZE + 2), dtype=np.float32)
    u[1:-1, 1:-1] = np.load(join(load_dir, f"{bid}_domain.npy")).astype(np.float32)
    interior_mask = np.load(join(load_dir, f"{bid}_interior.npy")).astype(bool)
    return u, interior_mask

@profile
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

    bid = bids[0]
    u0, interior_mask = load_data(LOAD_DIR, bid)
    u = jacobi_numpy(u0, interior_mask, MAX_ITER, ATOL)
    print(f"Done profiling building {bid}")

if __name__ == "__main__":
    main()
