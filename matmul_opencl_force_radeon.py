import pyopencl as cl
import numpy as np
import time

# ----------------------------------------------------
# FORCE SELECT AMD GPU
# ----------------------------------------------------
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

print("\n=== USING AMD GPU ===")
print("Name:", device.name)
print("Vendor:", device.vendor)
print("Global Memory (MB):", device.global_mem_size / (1024**2))
print("Max Compute Units:", device.max_compute_units)
print("Max Work Group Size:", device.max_work_group_size)
print("========================\n")


# --------------------------
# 2. Define matrix dimensions
# --------------------------
N = 2048  # Try 1024 if your GPU has enough memory

A = np.random.randn(N, N).astype(np.float32)
B = np.random.randn(N, N).astype(np.float32)
C = np.empty((N, N), dtype=np.float32)

mf = cl.mem_flags
A_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=A)
B_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=B)
C_buf = cl.Buffer(ctx, mf.WRITE_ONLY, C.nbytes)

# --------------------------
# 3. OpenCL matmul kernel
# --------------------------
kernel_code = """
__kernel void matmul(
    const int N,
    __global float* A,
    __global float* B,
    __global float* C)
{
    int row = get_global_id(0);
    int col = get_global_id(1);

    float sum = 0.0;
    for (int k = 0; k < N; k++) {
        sum += A[row*N + k] * B[k*N + col];
    }
    C[row*N + col] = sum;
}
"""

program = cl.Program(ctx, kernel_code).build()

# --------------------------
# 4. Run GPU matmul
# --------------------------
global_work_size = (N, N)

start = time.time()
program.matmul(queue, global_work_size, None, 
               np.int32(N), A_buf, B_buf, C_buf)
queue.finish()
end = time.time()

# Copy result back
cl.enqueue_copy(queue, C, C_buf)

print(f"Matrix multiplication {N}x{N} completed in {end - start:.4f} sec on GPU.")

# --------------------------
# 5. Validate correctness
# --------------------------
C_ref = A @ B
error = np.max(np.abs(C - C_ref))
print("Max numerical error:", error)
