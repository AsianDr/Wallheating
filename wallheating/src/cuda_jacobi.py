"""Task 8: Custom CUDA kernel for Jacobi iteration using numba.cuda."""
import sys, time
import numpy as np
from os.path import join
from numba import cuda

LOAD_DIR = "/dtu/projects/02613_2025/data/modified_swiss_dwellings/"
SIZE = 512
MAX_ITER = 20_000

def load_data(load_dir, bid):
    u = np.zeros((SIZE + 2, SIZE + 2), dtype=np.float32)
    u[1:-1, 1:-1] = np.load(join(load_dir, f"{bid}_domain.npy")).astype(np.float32)
    interior_mask = np.load(join(load_dir, f"{bid}_interior.npy")).astype(np.bool_)
    return u, interior_mask

@cuda.jit
def jacobi_kernel(u, u_new, interior_mask):
    i, j = cuda.grid(2)
    if i < interior_mask.shape[0] and j < interior_mask.shape[1]:
        if interior_mask[i, j]:
            gi = i + 1
            gj = j + 1
            u_new[gi, gj] = 0.25 * (u[gi-1, gj] + u[gi+1, gj] + u[gi, gj-1] + u[gi, gj+1])

def jacobi_cuda(u0, interior_mask, max_iter):
    d_u = cuda.to_device(u0)
    d_u_new = cuda.to_device(u0.copy())
    d_mask = cuda.to_device(interior_mask)

    threads_per_block = (16, 16)
    blocks_x = (interior_mask.shape[0] + 15) // 16
    blocks_y = (interior_mask.shape[1] + 15) // 16
    blocks_per_grid = (blocks_x, blocks_y)

    for k in range(max_iter):
        jacobi_kernel[blocks_per_grid, threads_per_block](d_u, d_u_new, d_mask)
        d_u, d_u_new = d_u_new, d_u
        # Sync every 1000 iterations to prevent driver watchdog timeout
        if k % 1000 == 0:
            cuda.synchronize()

    cuda.synchronize()
    return d_u.copy_to_host()

def main():
    with open(join(LOAD_DIR, "building_ids.txt"), "r") as f:
        bids = f.read().splitlines()

    # Warmup: compile kernel
    u0, mask = load_data(LOAD_DIR, bids[0])
    _ = jacobi_cuda(u0, mask, 10)
    cuda.synchronize()

    for N in [10, 20, 30]:
        subset = bids[:N]
        t0 = time.perf_counter()
        for bid in subset:
            u0, mask = load_data(LOAD_DIR, bid)
            u = jacobi_cuda(u0, mask, MAX_ITER)
        cuda.synchronize()
        t1 = time.perf_counter()
        elapsed = t1 - t0
        print(f"CUDA  N={N}, total_seconds={elapsed:.4f}, per_instance={elapsed/N:.4f}")

if __name__ == "__main__":
    main()
