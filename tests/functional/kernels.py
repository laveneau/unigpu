"""Kernels used by the functional tests (same API as numba-cuda)."""

import math

import numpy as np

import unigpu as gpu

TPB = 16
BLOCK = 64
WARPS_BLOCK = 2 * BLOCK    # numba-cuda: the size of a shared array is a constant, not 2 * BLOCK
NBINS = 8
WEIGHTS = np.array([0.25, 0.5, 0.25], dtype=np.float32)


@gpu.jit
def vadd(a, b, c):
    i = gpu.grid(1)
    if i < c.size:
        c[i] = a[i] + b[i]


@gpu.jit
def saxpy(alpha, x, y):
    for i in range(gpu.grid(1), x.shape[0], gpu.gridsize(1)):
        y[i] = alpha * x[i] + y[i]


@gpu.jit
def geometry(out):
    i = gpu.blockIdx.x * gpu.blockDim.x + gpu.threadIdx.x
    if i < out.shape[0]:
        out[i, 0] = gpu.threadIdx.x
        out[i, 1] = gpu.blockIdx.x
        out[i, 2] = gpu.blockDim.x
        out[i, 3] = gpu.gridDim.x


@gpu.jit
def scale2d(a, b):
    x, y = gpu.grid(2)
    if y < a.shape[0] and x < a.shape[1]:
        b[y, x] = a[y, x] * 2 + y


@gpu.jit
def fill3d(out):
    x, y, z = gpu.grid(3)
    nz, ny, nx = out.shape
    if x < nx and y < ny and z < nz:
        out[z, y, x] = z * 100 + y * 10 + x


@gpu.jit
def block_sum(a, partial):
    cache = gpu.shared.array(BLOCK, gpu.float32)
    tid = gpu.threadIdx.x
    i = gpu.grid(1)
    cache[tid] = a[i] if i < a.size else 0
    gpu.syncthreads()
    s = BLOCK // 2
    while s > 0:
        if tid < s:
            cache[tid] += cache[tid + s]
        gpu.syncthreads()
        s //= 2
    if tid == 0:
        partial[gpu.blockIdx.x] = cache[0]


@gpu.jit
def matmul_tiled(A, B, C):
    sA = gpu.shared.array((TPB, TPB), gpu.float32)
    sB = gpu.shared.array((TPB, TPB), gpu.float32)
    x, y = gpu.grid(2)
    tx = gpu.threadIdx.x
    ty = gpu.threadIdx.y
    acc = 0.0
    for t in range((A.shape[1] + TPB - 1) // TPB):
        if y < A.shape[0] and t * TPB + tx < A.shape[1]:
            sA[ty, tx] = A[y, t * TPB + tx]
        else:
            sA[ty, tx] = 0
        if x < B.shape[1] and t * TPB + ty < B.shape[0]:
            sB[ty, tx] = B[t * TPB + ty, x]
        else:
            sB[ty, tx] = 0
        gpu.syncthreads()
        for k in range(TPB):
            acc += sA[ty, k] * sB[k, tx]
        gpu.syncthreads()
    if y < C.shape[0] and x < C.shape[1]:
        C[y, x] = acc


@gpu.jit
def histogram(data, hist):
    i = gpu.grid(1)
    if i < data.size:
        gpu.atomic.add(hist, data[i], 1)


@gpu.jit
def shared_histogram(data, hist):
    local_hist = gpu.shared.array(NBINS, gpu.int32)
    tid = gpu.threadIdx.x
    if tid < NBINS:
        local_hist[tid] = 0
    gpu.syncthreads()
    i = gpu.grid(1)
    if i < data.size:
        gpu.atomic.add(local_hist, data[i] % NBINS, 1)
    gpu.syncthreads()
    if tid < NBINS:
        gpu.atomic.add(hist, tid, local_hist[tid])


@gpu.jit
def integer_atomics(values, out):
    i = gpu.grid(1)
    if i < values.size:
        v = values[i]
        gpu.atomic.add(out, 0, v)
        gpu.atomic.sub(out, 1, v)
        gpu.atomic.max(out, 2, v)
        gpu.atomic.min(out, 3, v)
        gpu.atomic.and_(out, 4, v)
        gpu.atomic.or_(out, 5, v)
        gpu.atomic.xor(out, 6, v)
        gpu.atomic.add(out, 7, 1)


@gpu.jit
def wrapping_atomics(n, counters):
    i = gpu.grid(1)
    if i < n:
        gpu.atomic.inc(counters, 0, 4)
        gpu.atomic.dec(counters, 1, 4)


@gpu.jit
def float_atomics(values, out):
    i = gpu.grid(1)
    if i < values.size:
        v = values[i]
        gpu.atomic.add(out, 0, v)
        gpu.atomic.sub(out, 1, v)
        gpu.atomic.max(out, 2, v)
        gpu.atomic.min(out, 3, v)
        gpu.atomic.nanmax(out, 4, v)
        gpu.atomic.nanmin(out, 5, v)


@gpu.jit
def compare_and_swap(winner, olds):
    i = gpu.grid(1)
    if i < olds.size:
        olds[i] = gpu.atomic.cas(winner, 0, 0, i + 1)
        gpu.atomic.exch(winner, 1, 7)


@gpu.jit(device=True)
def clamp(x, lo, hi):
    if x < lo:
        return lo
    elif x > hi:
        return hi
    return x


@gpu.jit(device=True)
def squared_norm(v, i):
    s = 0.0
    for k in range(v.shape[1]):
        s += v[i, k] * v[i, k]
    return s


@gpu.jit(device=True)
def norm(v, i):
    return math.sqrt(squared_norm(v, i))


@gpu.jit
def clamped_norms(v, out):
    i = gpu.grid(1)
    if i < out.size:
        out[i] = clamp(norm(v, i), gpu.float32(0.5), gpu.float32(2.0))


@gpu.jit(device=True)
def stage(src, dst, i):
    dst[gpu.threadIdx.x] = src[i]


@gpu.jit
def reverse_blocks(a, out):
    buffer = gpu.shared.array(BLOCK, gpu.float32)
    i = gpu.grid(1)
    stage(a, buffer, i)
    gpu.syncthreads()
    out[i] = buffer[BLOCK - 1 - gpu.threadIdx.x]


@gpu.jit
def local_digits(out):
    i = gpu.grid(1)
    digits = gpu.local.array(4, gpu.int32)
    for k in range(4):
        digits[k] = (i * (k + 1)) % 10
    s = 0
    for k in range(3, -1, -1):
        s = s * 10 + digits[k]
    if i < out.size:
        out[i] = s


@gpu.jit
def dynamic_reverse(a, out):
    buffer = gpu.shared.array(0, gpu.float32)
    tid = gpu.threadIdx.x
    i = gpu.grid(1)
    buffer[tid] = a[i]
    gpu.syncthreads()
    out[i] = buffer[buffer.size - 1 - tid]


@gpu.jit
def smooth(a, out):
    w = gpu.const.array_like(WEIGHTS)
    i = gpu.grid(1)
    if 0 < i < a.size - 1:
        out[i] = w[0] * a[i - 1] + w[1] * a[i] + w[2] * a[i + 1]


@gpu.jit
def vote(values, out):
    tid = gpu.threadIdx.x
    positive = int(values[gpu.grid(1)] > 0)    # numba-cuda: integer predicate
    count = gpu.syncthreads_count(positive)
    every = gpu.syncthreads_and(positive)
    some = gpu.syncthreads_or(positive)
    if tid == 0:
        b = gpu.blockIdx.x
        out[b, 0] = count
        out[b, 1] = every
        out[b, 2] = some


@gpu.jit
def warp_position(out):
    i = gpu.grid(1)
    if i < out.shape[0]:
        out[i, 0] = gpu.laneid
        out[i, 1] = gpu.warpsize


@gpu.jit(device=True)
def opposite_lane():
    return gpu.warpsize - 1 - gpu.laneid


@gpu.jit
def reverse_first_warp(a, out):
    # only the first warp reaches the barrier: syncthreads() would never return
    cache = gpu.shared.array(WARPS_BLOCK, gpu.float32)
    i = gpu.grid(1)
    out[i] = a[i]
    if gpu.threadIdx.x < gpu.warpsize:
        cache[gpu.laneid] = a[i]
        gpu.syncwarp()
        out[i] = cache[opposite_lane()]


@gpu.jit
def math_functions(x, out):
    i = gpu.grid(1)
    if i < x.size:
        v = x[i]
        out[i, 0] = math.sqrt(v)
        out[i, 1] = math.exp(-v) + math.log(v + 1.0)
        out[i, 2] = math.sin(v) * math.cos(v) + math.atan2(v, 2.0)
        out[i, 3] = abs(-v) + min(v, 0.5) + max(v, 0.5, 0.75)
        out[i, 4] = math.floor(v * 3) + np.float32(v) ** 2
        out[i, 5] = math.pow(v, 1.5) + math.tanh(v) + math.fabs(v - 1)
        out[i, 6] = math.hypot(v, 1.0) + math.log1p(v) + math.expm1(v)
        out[i, 7] = 1.0 if math.isfinite(v) and not math.isnan(v) else 0.0


@gpu.jit
def integer_semantics(a, b, out):
    i = gpu.grid(1)
    if i < a.size:
        out[i, 0] = a[i] // b[i]
        out[i, 1] = a[i] % b[i]
        out[i, 2] = a[i] / b[i] > 0
        out[i, 3] = abs(a[i])
        out[i, 4] = (a[i] << 2) | 1
        out[i, 5] = a[i] ** 2 if b[i] > 0 else -(a[i] ** 3)
        out[i, 6] = a[i] // 4 + a[i] % 4
        out[i, 7] = ~a[i] ^ (a[i] >> 1)


@gpu.jit
def control_flow(n, out):
    i = gpu.grid(1)
    if i >= out.size:
        return
    count = 0
    k = 0
    while True:
        k += 1
        if k > n:
            break
        if k % 2 == 0:
            continue
        count += k
    if i == 0:
        out[i] = -1
    elif i < 3:
        out[i] = count
    else:
        out[i] = count + i


@gpu.jit
def typed_scalars(x, scale, flag, out):
    i = gpu.grid(1)
    acc: gpu.float32 = 0
    a, b = 1, 2
    a, b = b, a
    if flag and i < x.size:
        acc = x[i] * scale + a - b
        out[i] = acc
    elif i < x.size:
        out[i] = int(x[i])


@gpu.jit
def invert_mask(mask, out):
    i = gpu.grid(1)
    if i < mask.size:
        out[i] = 1 if mask[i] else 0
        mask[i] = not mask[i]


@gpu.jit("void(float32[:], float32)")
def scale_declared(a, factor):
    i = gpu.grid(1)
    if i < a.size:
        a[i] *= factor


@gpu.jit
def bounded_square(a, n):
    i = gpu.grid(1)
    if i < n:
        a[i] = a[i] * a[i]


@gpu.jit(fastmath=True)
def fast_rsqrt(a, out):
    i = gpu.grid(1)
    if i < a.size:
        out[i] = 1.0 / math.sqrt(a[i])


@gpu.jit
def half_precision(a, out):
    # gpu.float16 becomes cuda.float16, which numba-cuda does not export itself
    cache = gpu.shared.array(BLOCK, gpu.float16)
    tid = gpu.threadIdx.x
    i = gpu.grid(1)
    if i < a.size:
        cache[tid] = a[i]
    gpu.syncthreads()
    if i < a.size:
        out[i] = cache[tid] * gpu.float16(2)


@gpu.jit
def print_values(a):
    i = gpu.grid(1)
    if i < a.size:
        print("thread", i, "value", a[i])


#: Kernels and example arguments, for the translation tests.
f32 = np.zeros(BLOCK, np.float32)
i32 = np.zeros(BLOCK, np.int32)
u32 = np.zeros(4, np.uint32)
m32 = np.zeros((4, 4), np.float32)

TRANSLATION_CASES = {
    "vadd": (vadd, (f32, f32, f32)),
    "saxpy": (saxpy, (np.float32(2), f32, f32)),
    "geometry": (geometry, (np.zeros((8, 4), np.int32),)),
    "scale2d": (scale2d, (m32, m32)),
    "fill3d": (fill3d, (np.zeros((2, 2, 2), np.int64),)),
    "block_sum": (block_sum, (f32, f32)),
    "matmul_tiled": (matmul_tiled, (m32, m32, m32)),
    "histogram": (histogram, (i32, i32)),
    "shared_histogram": (shared_histogram, (i32, i32)),
    "integer_atomics": (integer_atomics, (i32, i32)),
    "wrapping_atomics": (wrapping_atomics, (10, u32)),
    "float_atomics": (float_atomics, (f32, f32)),
    "compare_and_swap": (compare_and_swap, (i32, i32)),
    "clamped_norms": (clamped_norms, (np.zeros((8, 3), np.float32), f32)),
    "reverse_blocks": (reverse_blocks, (f32, f32)),
    "local_digits": (local_digits, (i32,)),
    "dynamic_reverse": (dynamic_reverse, (f32, f32)),
    "smooth": (smooth, (f32, f32)),
    "vote": (vote, (f32, np.zeros((2, 3), np.int32))),
    "warp_position": (warp_position, (np.zeros((8, 2), np.int32),)),
    "reverse_first_warp": (reverse_first_warp, (f32, f32)),
    "math_functions": (math_functions, (f32, np.zeros((8, 8), np.float32))),
    "integer_semantics": (integer_semantics, (i32, i32, np.zeros((8, 8), np.int32))),
    "control_flow": (control_flow, (5, i32)),
    "typed_scalars": (typed_scalars, (f32, np.float32(2), True, f32)),
    "invert_mask": (invert_mask, (np.zeros(8, bool), i32)),
    "scale_declared": (scale_declared, (f32, 2.0)),
    "bounded_square": (bounded_square, (f32, 3)),
    "fast_rsqrt": (fast_rsqrt, (f32, f32)),
    "half_precision": (half_precision, (np.zeros(BLOCK, np.float16), np.zeros(BLOCK, np.float16))),
}
