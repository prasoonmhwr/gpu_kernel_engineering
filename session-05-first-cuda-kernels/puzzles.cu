// Session 5: puzzles.cu -- indexing puzzles, after Sasha Rush's GPU Puzzles
// (Map, Zip, Guards, Map 2D, Broadcast, Blocks, Blocks 2D) plus a grid-stride bonus.
// Build and run:  nvcc -O3 -arch=sm_90 puzzles.cu -o puzzles && ./puzzles
// (change sm_90 for your GPU: sm_80 A100, sm_86 RTX 30, sm_89 L4/RTX 40, sm_75 T4)
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CHECK(call) do { cudaError_t err = (call); if (err != cudaSuccess) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
    exit(1); } } while (0)

float* make(int count) {                       // managed memory, filled with 0, 1, 2, ...
    float* p;
    CHECK(cudaMallocManaged(&p, count * sizeof(float)));
    for (int i = 0; i < count; i++) p[i] = (float)i;
    return p;
}

void show(const char* name, const float* p, int count) {
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());            // the GPU must finish before the CPU reads
    printf("%-12s", name);
    for (int i = 0; i < count; i++) printf(" %g", p[i]);
    printf("\n");
}

// 1. Map: add 10 to every element. One block, one thread per element.
__global__ void map10(const float* a, float* out) {
    int i = threadIdx.x;
    out[i] = a[i] + 10.f;
}

// 2. Zip: add two arrays element by element.
__global__ void zip_add(const float* a, const float* b, float* out) {
    int i = threadIdx.x;
    out[i] = a[i] + b[i];
}

// 3. Guard: more threads than elements.
__global__ void map_guard(const float* a, float* out, int n) {
    int i = threadIdx.x;
    if (i < n) out[i] = a[i] + 10.f;
}

// 4. Map 2D: n x n matrix stored row by row, one block of threads in 2D.
__global__ void map2d(const float* a, float* out, int n) {
    int x = threadIdx.x, y = threadIdx.y;
    if (x < n && y < n) out[y * n + x] = a[y * n + x] + 10.f;
}

// 5. Broadcast: out[y][x] = col[y] + row[x].
__global__ void broadcast(const float* col, const float* row, float* out, int n) {
    int x = threadIdx.x, y = threadIdx.y;
    if (x < n && y < n) out[y * n + x] = col[y] + row[x];
}

// 6. Blocks: several blocks, global index from blockIdx.
__global__ void map_blocks(const float* a, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + 10.f;
}

// 7. Blocks 2D: a grid of 2D blocks covering an n x n matrix.
__global__ void map_blocks2d(const float* a, float* out, int n) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < n && y < n) out[y * n + x] = a[y * n + x] + 10.f;
}

// Bonus: grid-stride loop, fewer threads than elements.
__global__ void map_stride(const float* a, float* out, int n) {
    int stride = gridDim.x * blockDim.x;                    // total threads in the grid
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        out[i] = a[i] + 10.f;
}

int main() {
    float *a = make(1000), *b = make(1000), *out = make(1000), *col = make(3), *row = make(3);

    map10<<<1, 8>>>(a, out);                              show("map10", out, 8);
    zip_add<<<1, 8>>>(a, b, out);                         show("zip", out, 8);
    map_guard<<<1, 8>>>(a, out, 5);                       show("guard", out, 5);
    map2d<<<1, dim3(4, 4)>>>(a, out, 3);                  show("map2d", out, 9);
    broadcast<<<1, dim3(4, 4)>>>(col, row, out, 3);       show("broadcast", out, 9);
    map_blocks<<<3, 4>>>(a, out, 9);                      show("blocks", out, 9);
    map_blocks2d<<<dim3(3, 3), dim3(2, 2)>>>(a, out, 5);  show("blocks2d", out, 25);
    map_stride<<<2, 32>>>(a, out, 1000);                  show("stride", out, 12);

    cudaFree(a); cudaFree(b); cudaFree(out); cudaFree(col); cudaFree(row);
}
