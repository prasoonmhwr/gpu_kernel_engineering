// Session 6: divergence.cu -- what a branch costs when it splits a warp.
// Build and run:  nvcc -O3 -arch=sm_90 divergence.cu -o divergence && ./divergence [iters]
// (change sm_90 for your GPU: sm_80 A100, sm_86 RTX 30, sm_89 L4/RTX 40, sm_75 T4)
//
// Three kernels do the same amount of work per thread:
//   same     every thread runs side A
//   by_warp  half the warps run A, half run B (whole warps agree: no divergence)
//   by_lane  even lanes run A, odd lanes run B (every warp splits 16 / 16)
// Expect same ~ by_warp, and by_lane ~ 2x. Check the SASS to make sure the
// compiler kept real branches; if it did not, increase iters.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CHECK(call) do { cudaError_t err = (call); if (err != cudaSuccess) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
    exit(1); } } while (0)

__device__ float side_a(float x, int iters) {
    for (int k = 0; k < iters; k++) x = fmaf(x, 1.0001f, 0.5f);
    return x;
}
__device__ float side_b(float x, int iters) {
    for (int k = 0; k < iters; k++) x = fmaf(x, 0.9999f, 0.25f);
    return x;
}

__global__ void same(float* out, int iters) {          // everyone takes side A
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = side_a((float)i, iters);
}
__global__ void by_warp(float* out, int iters) {       // whole warps take the same side
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float x = (float)i;
    if ((threadIdx.x / 32) % 2 == 0) x = side_a(x, iters);
    else                             x = side_b(x, iters);
    out[i] = x;
}
__global__ void by_lane(float* out, int iters) {       // every warp splits 16 / 16
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float x = (float)i;
    if (threadIdx.x % 2 == 0) x = side_a(x, iters);
    else                      x = side_b(x, iters);
    out[i] = x;
}

typedef void (*kernel_t)(float*, int);

// Average milliseconds per launch, using CUDA events (warm-up first).
float time_kernel(kernel_t k, float* out, int blocks, int threads, int iters, int reps = 5) {
    cudaEvent_t t0, t1;
    CHECK(cudaEventCreate(&t0));
    CHECK(cudaEventCreate(&t1));
    k<<<blocks, threads>>>(out, iters);                 // warm-up, not timed
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(t0));
    for (int r = 0; r < reps; r++) k<<<blocks, threads>>>(out, iters);
    CHECK(cudaEventRecord(t1));
    CHECK(cudaEventSynchronize(t1));
    CHECK(cudaGetLastError());
    float ms;
    CHECK(cudaEventElapsedTime(&ms, t0, t1));
    cudaEventDestroy(t0); cudaEventDestroy(t1);
    return ms / reps;
}

int main(int argc, char** argv) {
    const int iters = (argc > 1) ? atoi(argv[1]) : 1000;   // length of each side's loop
    const int threads = 256;                                // a multiple of 64: both sides appear in by_warp
    const int blocks = 1 << 14;                             // 16,384 blocks, about 4M threads
    const size_t n = (size_t)blocks * threads;

    float* out;
    CHECK(cudaMalloc(&out, n * sizeof(float)));

    float t_same    = time_kernel(same,    out, blocks, threads, iters);
    float t_by_warp = time_kernel(by_warp, out, blocks, threads, iters);
    float t_by_lane = time_kernel(by_lane, out, blocks, threads, iters);

    printf("iters = %d, %d blocks x %d threads\n", iters, blocks, threads);
    printf("same     %8.3f ms   %.2fx\n", t_same,    t_same / t_same);
    printf("by_warp  %8.3f ms   %.2fx\n", t_by_warp, t_by_warp / t_same);
    printf("by_lane  %8.3f ms   %.2fx\n", t_by_lane, t_by_lane / t_same);

    cudaFree(out);
}
