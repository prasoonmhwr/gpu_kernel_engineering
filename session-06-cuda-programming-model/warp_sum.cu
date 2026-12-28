// Session 6: warp_sum.cu -- add up 32 values with register shuffles, no shared memory.
// Build and run:  nvcc -O3 -arch=sm_90 warp_sum.cu -o warp_sum && ./warp_sum
// (change sm_90 for your GPU: sm_80 A100, sm_86 RTX 30, sm_89 L4/RTX 40, sm_75 T4)
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CHECK(call) do { cudaError_t err = (call); if (err != cudaSuccess) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
    exit(1); } } while (0)

__device__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffff, v, offset);
    return v;                       // lane 0 now holds the sum of all 32 lanes
}

__global__ void sum_warps(const float* a, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = (i < n) ? a[i] : 0.f;                 // every lane takes part, even past the end
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0 && i < n) out[i / 32] = v;   // one result per warp that has data
}

int main() {
    const int n = (1 << 20) + 37;                   // deliberately not a multiple of 32
    const int warps = (n + 31) / 32;                // number of results

    float *a, *out;
    CHECK(cudaMallocManaged(&a, n * sizeof(float)));
    CHECK(cudaMallocManaged(&out, warps * sizeof(float)));
    for (int i = 0; i < n; i++) a[i] = (float)(i % 7);     // small whole numbers: float sums are exact
    for (int w = 0; w < warps; w++) out[w] = -1.f;          // sentinel: every slot must be overwritten

    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    sum_warps<<<blocks, threads>>>(a, out, n);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    int bad = 0;
    for (int w = 0; w < warps; w++) {
        double ref = 0;
        for (int i = w * 32; i < (w + 1) * 32 && i < n; i++) ref += a[i];
        if (out[w] != (float)ref) {
            if (bad < 5) printf("warp %d: got %g, expected %g\n", w, out[w], ref);
            bad++;
        }
    }
    printf(bad == 0 ? "ok: %d warp sums match the CPU\n" : "FAILED: %d mismatches\n", bad == 0 ? warps : bad);

    cudaFree(a); cudaFree(out);
    return bad != 0;
}
