import sys, time
from os.path import join
import numpy as np
from numba import njit

LOAD_DIR = "/dtu/projects/02613_2025/data/modified_swiss_dwellings/"
SIZE = 512
MAX_ITER = 20_000
ATOL = 1e-4

def load_data(load_dir, bid):
    u = np.zeros((SIZE + 2, SIZE + 2), dtype=np.float32)
    u[1:-1, 1:-1] = np.load(join(load_dir, f"{bid}_domain.npy")).astype(np.float32)
    interior_mask = np.load(join(load_dir, f"{bid}_interior.npy")).astype(np.bool_)
    return u, interior_mask

@njit(cache=True)
def jacobi_jit(u0, interior_mask, max_iter, atol):
    u = u0.copy()
    u_new = u0.copy()
    rows, cols = np.where(interior_mask)
    for _ in range(max_iter):
        maxdiff = 0.0
        for k in range(rows.size):
            i = rows[k] + 1
            j = cols[k] + 1
            val = 0.25 * (u[i-1, j] + u[i+1, j] + u[i, j-1] + u[i, j+1])
            diff = abs(val - u[i, j])
            if diff > maxdiff:
                maxdiff = diff
            u_new[i, j] = val
        u_new[0, :]  = u[0, :]
        u_new[-1, :] = u[-1, :]
        u_new[:, 0]  = u[:, 0]
        u_new[:, -1] = u[:, -1]
        u, u_new = u_new, u
        if maxdiff < atol:
            break
    return u

def summary_stats(u, interior_mask):
    ui = u[1:-1, 1:-1][interior_mask]
    mean_temp = float(ui.mean())
    std_temp = float(ui.std())
    pct_above_18 = float((ui > 18).mean() * 100.0)
    pct_below_15 = float((ui < 15).mean() * 100.0)
    return mean_temp, std_temp, pct_above_18, pct_below_15

def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    with open(join(LOAD_DIR, "building_ids.txt"), "r") as f:
        bids = f.read().splitlines()[:N]
    u0, mask = load_data(LOAD_DIR, bids[0])
    _ = jacobi_jit(u0, mask, 10, ATOL)
    t0 = time.perf_counter()
    for bid in bids:
        u0, mask = load_data(LOAD_DIR, bid)
        u = jacobi_jit(u0, mask, MAX_ITER, ATOL)
        _ = summary_stats(u, mask)
    t1 = time.perf_counter()
    elapsed = t1 - t0
    print(f"JIT CPU N={N}, total_seconds={elapsed:.4f}, per_instance={elapsed/N:.4f}")

if __name__ == "__main__":
    main()
