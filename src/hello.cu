// hello.cu - your first CUDA program
// Build: press Ctrl+Shift+B in VS Code (output goes to build\)
#include <cstdio>
#include "cuda_utils.cuh"  // CHECK

// A "kernel": this function runs on the GPU, once per thread.
__global__ void add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // this thread's index
    if (i < n) c[i] = a[i] + b[i];
}

int main() {
    // 1. Show which GPU we're using
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s, compute capability %d.%d, %d SMs, %.1f GB\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           prop.totalGlobalMem / 1e9);

    // 2. Prepare data on the CPU ("host")
    const int n = 1 << 20;  // about 1 million numbers
    size_t bytes = n * sizeof(float);
    float *a = new float[n], *b = new float[n], *c = new float[n];
    for (int i = 0; i < n; i++) { a[i] = 1.0f; b[i] = 2.0f; }

    // 3. Allocate memory on the GPU ("device") and copy the inputs there
    float *d_a, *d_b, *d_c;
    CHECK(cudaMalloc(&d_a, bytes));
    CHECK(cudaMalloc(&d_b, bytes));
    CHECK(cudaMalloc(&d_c, bytes));
    CHECK(cudaMemcpy(d_a, a, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_b, b, bytes, cudaMemcpyHostToDevice));

    // 4. Launch the kernel: enough blocks of 256 threads to cover n items
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    add<<<blocks, threads>>>(d_a, d_b, d_c, n);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    // 5. Copy the result back and check it
    CHECK(cudaMemcpy(c, d_c, bytes, cudaMemcpyDeviceToHost));
    int errors = 0;
    for (int i = 0; i < n; i++) if (c[i] != 3.0f) errors++;
    printf("Added %d numbers on the GPU: %s\n", n, errors ? "FAILED" : "OK");

    // 6. Free the memory
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    delete[] a; delete[] b; delete[] c;
    return 0;
}
