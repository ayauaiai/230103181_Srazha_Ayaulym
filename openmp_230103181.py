
import os

os.environ["NUMBA_THREADING_LAYER"] = "omp"

import time
import hashlib
import json
import numpy as np
import numba as nb

from numba import (
    njit,
    prange,
    set_num_threads,
    get_num_threads,
    get_thread_id
)

STUDENT_NAME = "Srazha Ayaulym"
STUDENT_ID = 230103181

assert isinstance(STUDENT_ID, int) and STUDENT_ID > 0
assert (os.cpu_count() or 1) >= 4

@njit(parallel=True)
def _omp_probe():
    acc = 0
    for i in prange(64):
        acc += get_thread_id() + 1
    return acc

_ = _omp_probe()

assert nb.threading_layer() == "omp"

rng = np.random.default_rng(STUDENT_ID)

N_T1 = 4_000_000 + (STUDENT_ID % 991) * 1024
BINS_T1 = 48 + (STUDENT_ID % 17)
ITERS_T2 = 35_000_000 + (STUDENT_ID % 503) * 10_000
PAD_STRIDE = 8 + (STUDENT_ID % 5) * 8
ROWS_T3 = 12_000 + (STUDENT_ID % 257) * 16
SKEW_MOD = 37 + (STUDENT_ID % 19)
GRID_H = 384 + (STUDENT_ID % 4) * 32
GRID_W = 512 + (STUDENT_ID % 5) * 32
OMEGA_SOR = np.float64(1.72 + (STUDENT_ID % 11) * 0.015)

data_t1 = rng.integers(
    0, BINS_T1, size=N_T1, dtype=np.int32
)

weights_t1 = rng.uniform(
    0.25, 2.50, size=N_T1
).astype(np.float64)

print(f"Backend: {nb.threading_layer()}")
print(f"Logical Cores: {os.cpu_count()}")
print(f"Student: {STUDENT_ID}")
print("Section 0 completed!")



# =========================
# TASK 1: RACE CONDITIONS
# =========================

@njit(parallel=True)
def buggy_hist_omp(indices, weights, num_bins):
    hist = np.zeros(num_bins, dtype=np.int64)
    w_sums = np.zeros(num_bins, dtype=np.float64)

    for i in prange(indices.shape[0]):
        b = indices[i]
        hist[b] += 1
        w_sums[b] += weights[i]

    return hist, w_sums



@njit(parallel=True)
def safe_hist_omp(indices, weights, num_bins):
    max_threads = get_num_threads()
    chunk_size = 16384
    n = indices.shape[0]
    n_chunks = (n + chunk_size - 1) // chunk_size

    private_hist = np.zeros(
        (n_chunks, num_bins), dtype=np.int64
    )
    private_sums = np.zeros(
        (n_chunks, num_bins), dtype=np.float64
    )
    worker_hits = np.zeros(max_threads, dtype=np.int64)

    for chunk in prange(n_chunks):
        tid = get_thread_id()
        start = chunk * chunk_size
        end = min(start + chunk_size, n)

        for i in range(start, end):
            b = indices[i]
            private_hist[chunk, b] += 1
            private_sums[chunk, b] += weights[i]
            worker_hits[tid] += 1

    hist = np.zeros(num_bins, dtype=np.int64)
    w_sums = np.zeros(num_bins, dtype=np.float64)

    for chunk in range(n_chunks):
        for b in range(num_bins):
            hist[b] += private_hist[chunk, b]
            w_sums[b] += private_sums[chunk, b]

    return hist, w_sums, worker_hits



# Single-thread reference
set_num_threads(1)
reference_hist, reference_sums = buggy_hist_omp(
    data_t1, weights_t1, BINS_T1
)

# Race condition demonstration
set_num_threads(8)

lost_counts = []
max_discrepancies = []

for run in range(10):
    hist, sums = buggy_hist_omp(
        data_t1, weights_t1, BINS_T1
    )

    lost = N_T1 - np.sum(hist)
    discrepancy = np.max(np.abs(sums - reference_sums))

    lost_counts.append(int(lost))
    max_discrepancies.append(float(discrepancy))

print("\nTASK 1: BUGGY KERNEL")
print("Lost counts:", lost_counts)
print("Maximum discrepancies:", max_discrepancies)

# Safe kernel verification
safe_results = {}

for threads in [1, 2, 4, 8]:
    set_num_threads(threads)

    hist, sums, worker_hits = safe_hist_omp(
        data_t1, weights_t1, BINS_T1
    )

    assert np.sum(hist) == N_T1

    safe_results[threads] = (hist.copy(), sums.copy())

    print(f"\nThreads: {threads}")
    print("Histogram total:", np.sum(hist))
    print("Active workers:", np.sum(worker_hits > 0))
    print("Worker hits:", worker_hits)

# Compare results across thread counts
for threads in [2, 4, 8]:
    same_hist = np.array_equal(
        safe_results[1][0],
        safe_results[threads][0]
    )

    same_sums = np.array_equal(
        safe_results[1][1],
        safe_results[threads][1]
    )

    print(f"\nComparison 1 vs {threads}:")
    print("Histogram identical:", same_hist)
    print("Weighted sums bit-identical:", same_sums)

DIAGNOSIS_T1 = """
The buggy kernel has a race condition because multiple threads
update the same histogram bins without synchronization.
This can cause lost updates and incorrect results.
The safe kernel uses private buffers for every thread.
After parallel execution, the private buffers are merged.
Floating-point addition is not associative, so changing
the addition order can produce different results.
"""
print("\nTask 1 completed!")




# =========================
# TASK 2: FALSE SHARING
# =========================

@njit(parallel=True)
def unpadded_state_omp(iters, seed_val):
    n_threads = get_num_threads()
    state = np.zeros(n_threads, dtype=np.int64)

    for t in prange(n_threads):
        tid = get_thread_id()
        x = np.int64(seed_val + tid * 1315423911)

        for step in range(iters):
            x = (
                x * np.int64(6364136223846793005)
                + np.int64(1442695040888963407)
            ) & np.int64(0x7FFFFFFFFFFFFFFF)

            state[tid] ^= (x >> 17)

    return state


@njit(parallel=True)
def padded_state_omp(iters, seed_val):
    n_threads = get_num_threads()

    state = np.zeros(
        (n_threads, PAD_STRIDE), dtype=np.int64
    )

    for t in prange(n_threads):
        tid = get_thread_id()
        x = np.int64(seed_val + tid * 1315423911)

        for step in range(iters):
            x = (
                x * np.int64(6364136223846793005)
                + np.int64(1442695040888963407)
            ) & np.int64(0x7FFFFFFFFFFFFFFF)

            state[tid, 0] ^= (x >> 17)

    return state


# Benchmark
times_unpadded = {}
times_padded = {}

for threads in [1, 2, 4, 8]:
    set_num_threads(threads)

    # Warm-up
    unpadded_state_omp(1000, STUDENT_ID)
    padded_state_omp(1000, STUDENT_ID)

    # Unpadded benchmark
    start = time.perf_counter()
    result_unpadded = unpadded_state_omp(
        ITERS_T2, STUDENT_ID
    )
    time_unpadded = time.perf_counter() - start

    # Padded benchmark
    start = time.perf_counter()
    result_padded = padded_state_omp(
        ITERS_T2, STUDENT_ID
    )
    time_padded = time.perf_counter() - start

    # Verification
    assert np.array_equal(
        result_unpadded,
        result_padded[:, 0]
    )

    times_unpadded[threads] = time_unpadded
    times_padded[threads] = time_padded

    print(f"\nThreads: {threads}")
    print(f"Unpadded time: {time_unpadded:.4f} seconds")
    print(f"Padded time: {time_padded:.4f} seconds")
    print("Results identical: True")


speedup_8 = (
    times_unpadded[8] / times_padded[8]
)

print("\nTASK 2 RESULTS")
print("Unpadded timings:", times_unpadded)
print("Padded timings:", times_padded)
print(f"Speedup at 8 threads: {speedup_8:.4f}x")

DIAGNOSIS_T2 = """
False sharing happens when multiple threads update
different variables located on the same cache line.
The processor uses the MESI cache coherence protocol
to maintain consistency between CPU caches.
When one thread writes to a cache line, other copies
may be invalidated. This creates unnecessary cache
traffic and reduces parallel performance.
Padding separates thread data into different cache lines.
This can reduce cache invalidations and improve performance.
"""

print("\nTask 2 completed!")




# =========================
# TASK 3: STATIC SCHEDULING
# =========================

import math

@njit(parallel=True)
def static_skew_omp(rows, student_id, skew_mod):
    n_threads = get_num_threads()

    out = np.zeros(rows, dtype=np.float64)
    ops = np.zeros((n_threads, PAD_STRIDE), dtype=np.int64)

    for r in prange(rows):
        tid = get_thread_id()

        work_units = 40 + (
            (r * 7919 + student_id) % skew_mod
        ) ** 2

        total = 0.0

        for k in range(work_units):
            x = (r + 1) * 0.001 + (k + 1) * 0.0001

            total += (
                math.sin(x) * math.cos(x)
                + math.sqrt(abs(x) + 1.0)
            )

        out[r] = total
        ops[tid, 0] += work_units

    return out, ops


# Run with 8 threads
set_num_threads(8)

start = time.perf_counter()

out_static, ops_static = static_skew_omp(
    ROWS_T3, STUDENT_ID, SKEW_MOD
)

static_time = time.perf_counter() - start

active_ops = ops_static[:, 0]
imbalance_static = (
    np.max(active_ops) / np.min(active_ops)
)

print("\nTASK 3: STATIC SCHEDULING")
print("Runtime:", static_time)
print("Operations per thread:", active_ops)
print("Load imbalance ratio:", imbalance_static)



# =========================
# TASK 3: BALANCED SCHEDULING
# =========================

@njit(parallel=True)
def balanced_skew_omp(rows, student_id, skew_mod):
    n_threads = get_num_threads()

    out = np.zeros(rows, dtype=np.float64)
    ops = np.zeros((n_threads, PAD_STRIDE), dtype=np.int64)

    rows_per_thread = (rows + n_threads - 1) // n_threads

    for i in prange(rows):
        tid = get_thread_id()

        # Deterministic interleaved index permutation
        r = (i % n_threads) * rows_per_thread + (i // n_threads)

        if r < rows:
            work_units = 40 + (
                (r * 7919 + student_id) % skew_mod
            ) ** 2

            total = 0.0

            for k in range(work_units):
                x = (r + 1) * 0.001 + (k + 1) * 0.0001

                total += (
                    math.sin(x) * math.cos(x)
                    + math.sqrt(abs(x) + 1.0)
                )

            out[r] = total
            ops[tid, 0] += work_units

    return out, ops


start = time.perf_counter()

out_balanced, ops_balanced = balanced_skew_omp(
    ROWS_T3, STUDENT_ID, SKEW_MOD
)

balanced_time = time.perf_counter() - start

imbalance_balanced = (
    np.max(ops_balanced[:, 0])
    / np.min(ops_balanced[:, 0])
)

assert np.max(np.abs(out_static - out_balanced)) < 1e-11
assert imbalance_balanced < 1.15

print("\nTASK 3: BALANCED SCHEDULING")
print("Runtime:", balanced_time)
print("Operations per thread:", ops_balanced[:, 0])
print("Load imbalance ratio:", imbalance_balanced)
print("Output validation: PASSED")

DIAGNOSIS_T3 = """
Static scheduling assigns consecutive rows to threads.
Different rows can require different amounts of work.
This can create load imbalance between workers.
The balanced scheduler uses deterministic interleaved
index permutation to distribute rows across workers.
Each worker processes a different part of the workload.
The output is stored using the original row index.
This preserves the numerical result while balancing work.
"""

print("\nTask 3 completed!")



# =========================
# TASK 4: RED-BLACK SOR
# =========================

@njit(parallel=True)
def solve_pde_omp(grid_h, grid_w, omega, iterations):
    U = np.zeros((grid_h, grid_w), dtype=np.float64)

    # Dirichlet boundary conditions
    for c in range(grid_w):
        U[0, c] = 100.0
        U[grid_h - 1, c] = -50.0

    for r in range(grid_h):
        U[r, 0] = 25.0 * np.sin(
            np.pi * r / (grid_h - 1)
        )
        U[r, grid_w - 1] = 75.0 * np.cos(
            (np.pi / 2.0) * r / (grid_h - 1)
        )

    n_threads = get_num_threads()
    thread_max = np.zeros(n_threads, dtype=np.float64)

    for iteration in range(iterations):
        for t in range(n_threads):
            thread_max[t] = 0.0

        # RED SWEEP
        for r in prange(1, grid_h - 1):
            tid = get_thread_id()

            for c in range(1, grid_w - 1):
                if (r + c) % 2 == 0:
                    old = U[r, c]

                    new = (
                        (1.0 - omega) * old
                        + 0.25 * omega * (
                            U[r - 1, c]
                            + U[r + 1, c]
                            + U[r, c - 1]
                            + U[r, c + 1]
                        )
                    )

                    U[r, c] = new
                    delta = abs(new - old)

                    if delta > thread_max[tid]:
                        thread_max[tid] = delta

        # BLACK SWEEP
        for r in prange(1, grid_h - 1):
            tid = get_thread_id()

            for c in range(1, grid_w - 1):
                if (r + c) % 2 == 1:
                    old = U[r, c]

                    new = (
                        (1.0 - omega) * old
                        + 0.25 * omega * (
                            U[r - 1, c]
                            + U[r + 1, c]
                            + U[r, c - 1]
                            + U[r, c + 1]
                        )
                    )

                    U[r, c] = new
                    delta = abs(new - old)

                    if delta > thread_max[tid]:
                        thread_max[tid] = delta

        max_delta = 0.0

        for t in range(n_threads):
            if thread_max[t] > max_delta:
                max_delta = thread_max[t]

    return U, max_delta



# Benchmark 1, 2, 4 and 8 threads
pde_results = {}
pde_times = {}

# Warm-up before measurements
for threads in [1, 2, 4, 8]:
    set_num_threads(threads)
    solve_pde_omp(GRID_H, GRID_W, OMEGA_SOR, 1)

for threads in [1, 2, 4, 8]:
    set_num_threads(threads)

    start = time.perf_counter()

    grid, residual = solve_pde_omp(
        GRID_H, GRID_W, OMEGA_SOR, 600
    )

    elapsed = time.perf_counter() - start

    pde_results[threads] = grid.copy()
    pde_times[threads] = elapsed

    print(f"\nThreads: {threads}")
    print(f"Runtime: {elapsed:.4f} seconds")
    print(f"Maximum residual: {residual:.12f}")

reference_grid = pde_results[1]

for threads in [2, 4, 8]:
    difference = np.max(
        np.abs(reference_grid - pde_results[threads])
    )

    print(f"\nComparison 1 vs {threads}")
    print("Maximum absolute difference:", difference)

    assert difference < 1e-9

print("\nPDE NUMERICAL VALIDATION: PASSED")

print("\nTASK 4 SPEEDUP")

for threads in [1, 2, 4, 8]:
    speedup = pde_times[1] / pde_times[threads]

    print(
        f"{threads} threads: "
        f"{pde_times[threads]:.4f} sec | "
        f"Speedup: {speedup:.4f}x"
    )

print("\nTask 4 completed!")



# =========================
# FINAL VERIFICATION BUNDLE
# =========================

set_num_threads(8)

# Prepare final result variables
hist_t1, wsums_t1, worker_hits_t1 = safe_hist_omp(
    data_t1, weights_t1, BINS_T1
)

state_t2 = unpadded_state_omp(
    ITERS_T2, STUDENT_ID
)

out_t3 = out_balanced.copy()

grid_t4 = pde_results[8].copy()

# Verify diagnostic strings
for idx, diag in enumerate(
    [DIAGNOSIS_T1, DIAGNOSIS_T2, DIAGNOSIS_T3],
    start=1
):
    assert isinstance(diag, str) and len(diag.strip()) >= 80, (
        f"Complete DIAGNOSIS_T{idx}!"
    )

# Generate SHA-256 digest
checksum_blob = (
    f"{STUDENT_ID}|"
    f"{int(np.sum(hist_t1))}|{float(np.sum(wsums_t1)):.4f}|"
    f"{int(np.bitwise_xor.reduce(state_t2))}|"
    f"{float(np.sum(out_t3)):.6f}|"
    f"{float(np.sum(grid_t4)):.6f}"
)

lab_digest = hashlib.sha256(
    checksum_blob.encode()
).hexdigest()[:20].upper()

bundle = {
    "instructor": "Instructor - Sufyan bin Uzayr",
    "student_name": STUDENT_NAME,
    "student_id": STUDENT_ID,
    "omp_layer": nb.threading_layer(),
    "cpu_cores": os.cpu_count(),
    "verification_digest": lab_digest
}

print("\n=== OPENMP PYTHON LAB VERIFICATION BUNDLE ===")
print(json.dumps(bundle, indent=2))
