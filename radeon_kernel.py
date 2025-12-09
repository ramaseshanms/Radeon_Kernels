import pyopencl as cl
import numpy as np
import time

BLOCK = 16  # 16x16 tile, good for small GCN1 CU
WAVEFRONT = 64  # AMD GCN1 wavefront

platforms = cl.get_platforms()
amd_platform = None
for p in platforms:
    if "AMD" in p.vendor or "Advanced Micro" in p.vendor:
        amd_platform = p
        break

if amd_platform is None:
    raise RuntimeError("AMD OpenCL platform not found! Install AMD GPU drivers.")

# Pick first AMD GPU
gpu_devices = [d for d in amd_platform.get_devices() if d.type == cl.device_type.GPU]

if not gpu_devices:
    raise RuntimeError("No AMD GPU device found on AMD platform.")

device = gpu_devices[0]

ctx = cl.Context([device])
queue = cl.CommandQueue(ctx)

# ---------------- Matrix sizes ----------------
N = 2048
A = np.random.rand(N, N).astype(np.float32)
B = np.random.rand(N, N).astype(np.float32)
C = np.zeros((N, N), dtype=np.float32)

mf = cl.mem_flags
A_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=A)
B_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=B)
C_buf = cl.Buffer(ctx, mf.WRITE_ONLY, C.nbytes)

# ---------------- GCN1-optimized tiled kernel ----------------
kernel_code = f"""
#define BLOCK {BLOCK}

__kernel void matmul_gcn1(
    const int N,
    __global float* A,
    __global float* B,
    __global float* C)
{{
    __local float As[BLOCK][BLOCK];
    __local float Bs[BLOCK][BLOCK];

    int row = get_global_id(1);
    int col = get_global_id(0);

    int localRow = get_local_id(1);
    int localCol = get_local_id(0);

    float sum = 0.0f;

    for (int t = 0; t < N / BLOCK; t++) {{
        As[localRow][localCol] = A[row*N + t*BLOCK + localCol];
        Bs[localRow][localCol] = B[(t*BLOCK + localRow)*N + col];

        barrier(CLK_LOCAL_MEM_FENCE);

        for (int k = 0; k < BLOCK; k++)
            sum += As[localRow][k] * Bs[k][localCol];

        barrier(CLK_LOCAL_MEM_FENCE);
    }}

    C[row*N + col] = sum;
}}
"""

program = cl.Program(ctx, kernel_code).build()

global_size = (N, N)
local_size = (BLOCK, BLOCK)

start = time.time()
program.matmul_gcn1(queue, global_size, local_size,
                     np.int32(N), A_buf, B_buf, C_buf)
queue.finish()
end = time.time()

cl.enqueue_copy(queue, C, C_buf)
print(f"GCN1-optimized GPU matmul time: {end-start:.4f} sec")

# Validate
C_ref = A @ B
print("Max error:", np.max(np.abs(C-C_ref)))


import time
import numpy as np

# CPU benchmark
N = 1024
A = np.random.rand(N, N).astype(np.float32)
B = np.random.rand(N, N).astype(np.float32)

start = time.time()
C_cpu = A @ B
end = time.time()
print("CPU matmul time:", end-start, "sec")
