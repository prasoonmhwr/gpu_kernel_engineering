// Build and run:  nvcc -O3 -arch=sm_90 hello.cu -o hello && ./hello
// (change sm_90 for your GPU: sm_80 A100, sm_86 RTX 30, sm_89 L4/RTX 40, sm_75 T4)
#include <cstdio>

__global__ void hello() {
    printf("block %d, thread %d\n", blockIdx.x, threadIdx.x);
}

int main() {
    hello<<<2, 4>>>();       // 2 blocks of 4 threads
    cudaDeviceSynchronize(); // wait for the GPU before the program exits
}
