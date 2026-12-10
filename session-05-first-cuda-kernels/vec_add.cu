// Session 5: vec_add.cu -- vector add, timed and placed on the roofline.
// Build and run:  nvcc -O3 -arch=sm_90 vec_add.cu -o vec_add && ./vec_add
// (change sm_90 for your GPU: sm_80 A100, sm_86 RTX 30, sm_89 L4/RTX 40, sm_75 T4)
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <cuda_runtime.h>

#define CHECK(call) do { cudaError_t err = (call); if (err != cudaSuccess) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
    exit(1); } } while (0)

__global__ void vec_add(const float* a, const float* b, float* c, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

// H100 SXM HBM3 spec. Replace with your measured copy bandwidth from Session 4
// (about 0.32 for a Colab T4).
const double SPEC_BW_TBS = 3.35;

float time_vec_add(const float* a, const float* b, float* c, size_t n, int threads, int iters = 20) {
    const int blocks = (int)((n + threads - 1) / threads);
    cudaEvent_t t0, t1;
    CHECK(cudaEventCreate(&t0));
    CHECK(cudaEventCreate(&t1));
    vec_add<<<blocks, threads>>>(a, b, c, n);          // warm-up, not timed
    CHECK(cudaEventRecord(t0));
    for (int k = 0; k < iters; k++) vec_add<<<blocks, threads>>>(a, b, c, n);
    CHECK(cudaEventRecord(t1));
    CHECK(cudaEventSynchronize(t1));                    // wait for the GPU to reach t1
    CHECK(cudaGetLastError());
    float ms;
    CHECK(cudaEventElapsedTime(&ms, t0, t1));
    cudaEventDestroy(t0); cudaEventDestroy(t1);
    return ms / iters;                                  // milliseconds per call
}

int main() {
    const size_t n = 1 << 28;                 // 268 million floats, 1 GiB per array
    const size_t bytes = n * sizeof(float);

    float *h_a = (float*)malloc(bytes), *h_b = (float*)malloc(bytes), *h_c = (float*)malloc(bytes);
    for (size_t i = 0; i < n; i++) { h_a[i] = (float)(i % 1024); h_b[i] = 1.0f; }

    float *d_a, *d_b, *d_c;
    CHECK(cudaMalloc(&d_a, bytes));
    CHECK(cudaMalloc(&d_b, bytes));
    CHECK(cudaMalloc(&d_c, bytes));

    // Time the first host-to-device copy with events.
    cudaEvent_t c0, c1;
    CHECK(cudaEventCreate(&c0));
    CHECK(cudaEventCreate(&c1));
    CHECK(cudaEventRecord(c0));
    CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaEventRecord(c1));
    CHECK(cudaEventSynchronize(c1));
    float copy_ms;
    CHECK(cudaEventElapsedTime(&copy_ms, c0, c1));
    printf("host-to-device copy: %.1f ms  %.1f GB/s\n", copy_ms, bytes / (copy_ms / 1e3) / 1e9);
    cudaEventDestroy(c0); cudaEventDestroy(c1);

    CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    const int threads = 256;
    const int blocks = (int)((n + threads - 1) / threads);   // round up
    vec_add<<<blocks, threads>>>(d_a, d_b, d_c, n);
    CHECK(cudaGetLastError());                                // did the launch work?

    CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost)); // waits for the kernel
    for (size_t i = 0; i < n; i++)
        if (h_c[i] != h_a[i] + h_b[i]) { printf("MISMATCH at %zu\n", i); return 1; }
    printf("ok\n");

    // Time the kernel and compare with the roof.
    float ms = time_vec_add(d_a, d_b, d_c, n, 256);
    double sec = ms / 1e3;
    double tbs = 3.0 * bytes / sec / 1e12;            // read a, read b, write c
    double tflops = (double)n / sec / 1e12;           // one add per element
    double roof = SPEC_BW_TBS / 12.0;                 // TB/s x (1/12 FLOP per byte) = TFLOPS
    printf("%.3f ms  %.2f TB/s  %.3f TFLOPS  roof %.3f  (%.0f%% of the roof)\n",
           ms, tbs, tflops, roof, 100.0 * tflops / roof);

    // Block-size sweep.
    for (int tpb : {32, 64, 128, 256, 512, 1024}) {
        float t = time_vec_add(d_a, d_b, d_c, n, tpb);
        printf("threads/block %4d  %.3f ms  %.2f TB/s\n", tpb, t, 3.0 * bytes / (t / 1e3) / 1e12);
    }

    // Size sweep: small arrays are dominated by launch overhead.
    for (int p = 10; p <= 28; p += 2) {
        size_t m = (size_t)1 << p;
        float t = time_vec_add(d_a, d_b, d_c, m, 256);
        printf("2^%2d elements  %9.1f us  %8.1f GB/s\n", p, t * 1e3, 3.0 * m * 4 / (t / 1e3) / 1e9);
    }

    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    free(h_a); free(h_b); free(h_c);
}
