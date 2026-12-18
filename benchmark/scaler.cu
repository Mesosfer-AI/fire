#include <cuda_fp16.h>
#include <cuda_runtime.h>

struct Grad {
    void *data;
    size_t count;
    int flags;  // bit 0: fp16, bit 1: read_only (deferred unscale)
};

template <typename T, bool ReadOnly>
__global__ void unscale_grad(T *data, size_t n, float inv, int *overflow) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    T value = T(float(data[i]) * inv);
    if (!ReadOnly) data[i] = value;
    if (!isfinite(float(value))) atomicExch(overflow, 1);
}

// Use Fire's default stream. Read a single flag back after all gradients.
extern "C" int unscale(const Grad *grads, int count, float inv, int *overflow) {
    cudaError_t err = cudaMemsetAsync(overflow, 0, sizeof(int));
    if (err != cudaSuccess) return err;
    for (int i = 0; i < count; ++i) {
        Grad g = grads[i];
        unsigned blocks = (g.count + 255) / 256;
        if (g.flags & 1) {
            if (g.flags & 2)
                unscale_grad<__half, true><<<blocks, 256>>>(static_cast<__half *>(g.data), g.count, inv, overflow);
            else
                unscale_grad<__half, false><<<blocks, 256>>>(static_cast<__half *>(g.data), g.count, inv, overflow);
        } else {
            if (g.flags & 2)
                unscale_grad<float, true><<<blocks, 256>>>(static_cast<float *>(g.data), g.count, inv, overflow);
            else
                unscale_grad<float, false><<<blocks, 256>>>(static_cast<float *>(g.data), g.count, inv, overflow);
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }
    int bad;
    err = cudaMemcpy(&bad, overflow, sizeof(int), cudaMemcpyDeviceToHost);
    return err == cudaSuccess ? -bad : int(err);
}

// Pass descriptors in kernel arguments, avoiding a device allocation and upload.
struct Batch {
    Grad grads[128];
    unsigned first[128];
};
static_assert(sizeof(Batch) + 32 <= 4096, "CUDA kernel argument limit");

template <typename T, bool ReadOnly>
__device__ void unscale_tile(Grad g, size_t start, float inv, int *overflow) {
    T *data = static_cast<T *>(g.data);
    bool bad = false;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        size_t i = start + threadIdx.x + j * blockDim.x;
        if (i < g.count) {
            T value = T(float(data[i]) * inv);
            if (!ReadOnly) data[i] = value;
            bad |= !isfinite(float(value));
        }
    }
    if (__any_sync(0xffffffff, bad) && threadIdx.x % 32 == 0)
        atomicExch(overflow, 1);
}

__global__ void unscale_batch(const __grid_constant__ Batch batch, int count,
                              float inv, int *overflow) {
    int lo = 0, hi = count;
    while (lo + 1 < hi) {
        int mid = (lo + hi) / 2;
        if (batch.first[mid] <= blockIdx.x) lo = mid;
        else hi = mid;
    }
    Grad g = batch.grads[lo];
    size_t start = size_t(blockIdx.x - batch.first[lo]) * blockDim.x * 4;
    if (g.flags & 1) {
        if (g.flags & 2) unscale_tile<__half, true>(g, start, inv, overflow);
        else unscale_tile<__half, false>(g, start, inv, overflow);
    } else {
        if (g.flags & 2) unscale_tile<float, true>(g, start, inv, overflow);
        else unscale_tile<float, false>(g, start, inv, overflow);
    }
}

extern "C" int unscale_fused(const Grad *grads, int count, float inv, int *overflow) {
    cudaError_t err = cudaMemsetAsync(overflow, 0, sizeof(int));
    if (err != cudaSuccess) return err;
    while (count > 0) {
        Batch batch{};
        int n = count < 128 ? count : 128;
        unsigned blocks = 0;
        for (int i = 0; i < n; ++i) {
            Grad g = grads[i];
            // Overlapping views must be updated in original stream order when either mutates memory.
            size_t begin = reinterpret_cast<size_t>(g.data);
            size_t end = begin + g.count * ((g.flags & 1) ? 2 : 4);
            for (int j = 0; j < i; ++j) {
                Grad prev = grads[j];
                if ((g.flags & 2) && (prev.flags & 2)) continue;
                size_t p = reinterpret_cast<size_t>(prev.data);
                if (p < end && begin < p + prev.count * ((prev.flags & 1) ? 2 : 4)) {
                    n = i;
                    break;
                }
            }
            if (i == n) break;
            batch.grads[i] = g;
            batch.first[i] = blocks;
            blocks += (g.count + 1023) / 1024;
        }
        unscale_batch<<<blocks, 256>>>(batch, n, inv, overflow);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        grads += n;
        count -= n;
    }
    int bad;
    err = cudaMemcpy(&bad, overflow, sizeof(int), cudaMemcpyDeviceToHost);
    return err == cudaSuccess ? -bad : int(err);
}
