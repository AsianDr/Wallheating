import sys, time
from os.path import join
import numpy as np

LOAD_DIR = "/dtu/projects/02613_2025/data/modified_swiss_dwellings/"
SIZE = 512

def load_data(load_dir, bid):
    u = np.zeros((SIZE + 2, SIZE + 2), dtype=np.float32)
    u[1:-1, 1:-1] = np.load(join(load_dir, f"{bid}_domain.npy")).astype(np.float32)
    interior_mask = np.load(join(load_dir, f"{bid}_interior.npy")).astype(bool)
    return u, interior_mask

def jacobi(u, interior_mask, max_iter=20000, atol=1e-4):
    u = u.copy()
    for _ in range(max_iter):
        u_new = 0.25 * (u[1:-1, :-2] + u[1:-1, 2:] + u[:-2, 1:-1] + u[2:, 1:-1])
        new_vals = u_new[interior_mask]
        old_vals = u[1:-1, 1:-1][interior_mask]
        delta = np.max(np.abs(old_vals - new_vals))
        u[1:-1, 1:-1][interior_mask] = new_vals
        if delta < atol:
            break
    return u

def summary_stats(u, interior_mask):
    ui = u[1:-1, 1:-1][interior_mask]
    return ui.mean()

if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 10

    with open(join(LOAD_DIR, "building_ids.txt"), "r") as f:
        bids = f.read().splitlines()[:N]

    t0 = time.perf_counter()

    for bid in bids:
        u0, mask = load_data(LOAD_DIR, bid)
        u = jacobi(u0, mask)
        _ = summary_stats(u, mask)

    t1 = time.perf_counter()
    elapsed = t1 - t0

    print(f"N={N}, total_seconds={elapsed:.4f}, per_instance={elapsed/N:.4f}")
