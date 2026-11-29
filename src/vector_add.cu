// vector_add.cu - the same vector add as vector_add.cpp, plus a CUDA (GPU) version.
// Build: press Ctrl+Shift+B in VS Code (output goes to build\)

// nvcc -O3 -arch=sm_61 -Wno-deprecated-gpu-targets -Xcompiler /openmp -I include src\vector_add.cu -o build\vector_add.exe vector_add.cu
// vector_add.exe
#include <cstdio>
#include <iostream>
#include <algorithm>
#include <vector>
#include "cuda_utils.cuh"  // CHECK, ScopedTimer, ScopedGpuTimer

using namespace std;

// ---------------------------------------------------------------------------
// CPU versions (same as in vector_add.cpp)
// ---------------------------------------------------------------------------
void serial_add_copy(vector<double> a, vector<double> b, vector<double>& c, int size) {
    for (auto i = 0; i < size; i++) {
        c[i] = a[i] + b[i];
    }
}

void serial_add_reference(vector<double>& a, vector<double>& b, vector<double>& c, int size) {
    for (auto i = 0; i < size; i++) {
        c[i] = a[i] + b[i];
    }
}

void parallel_add_reference(vector<double>& a, vector<double>& b, vector<double>& c, int size) {
    #pragma omp parallel for schedule(static) num_threads(4)
    for (auto i = 0; i < size; i++) {
        c[i] = a[i] + b[i];
    }
}

// ---------------------------------------------------------------------------
// GPU version: one GPU thread per element (replaces the for loop)
// ---------------------------------------------------------------------------
__global__ void gpu_add_kernel(const double* a, const double* b, double* c, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        c[i] = a[i] + b[i];
    }
}

int main() {
    std::printf("threads available: %d\n", omp_get_max_threads());

    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s\n", prop.name);

    // The first CUDA call starts up the GPU driver; time it separately so it
    // doesn't get counted inside the first measurement.
    {
        ScopedTimer t{"gpu_init (one-time CUDA startup)"};
        CHECK(cudaFree(0));
    }

    for (int size : {10000, 1000000, 100000000}) {
        cout << "\nvector size: " << size << endl;
        vector<double> a(size, 1.0);
        vector<double> b(size, 2.0);
        vector<double> c(size, 0.0);

        // --- GPU setup: allocate GPU memory once per size (like the vectors above)
        size_t bytes = size_t(size) * sizeof(double);
        size_t free_mem = 0, total_mem = 0;
        CHECK(cudaMemGetInfo(&free_mem, &total_mem));
        bool gpu_fits = 3 * bytes <= free_mem;

        double *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
        if (gpu_fits) {
            ScopedTimer t{"gpu_malloc"};
            CHECK(cudaMalloc(&d_a, bytes));
            CHECK(cudaMalloc(&d_b, bytes));
            CHECK(cudaMalloc(&d_c, bytes));
        } else {
            std::printf("(GPU skipped: needs %zu MB, only %zu MB free on the GPU)\n",
                        (3 * bytes) >> 20, free_mem >> 20);
        }

        int threads = 256;                               // threads per block
        int blocks = (size + threads - 1) / threads;     // enough blocks to cover size

        for (auto i = 0; i < 2; i++) {
            cout << "round: " << i << endl;
            {
                ScopedTimer t{"serial_copy"};
                serial_add_copy(a, b, c, size);
            }

            {
                ScopedTimer t{"serial_reference"};
                serial_add_reference(a, b, c, size);
            }

            {
                ScopedTimer t{"parallel_reference"};
                parallel_add_reference(a, b, c, size);
            }

            if (gpu_fits) {
                std::fill(c.begin(), c.end(), 0.0);  // so we can check the GPU's answer
                {
                    ScopedTimer total{"gpu_total (copy in + kernel + copy out)"};
                    {
                        ScopedGpuTimer t{"  gpu_copy_to_gpu"};
                        CHECK(cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice));
                        CHECK(cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice));
                    }
                    {
                        ScopedGpuTimer t{"  gpu_kernel"};
                        gpu_add_kernel<<<blocks, threads>>>(d_a, d_b, d_c, size);
                        CHECK(cudaGetLastError());
                    }
                    {
                        ScopedGpuTimer t{"  gpu_copy_to_cpu"};
                        CHECK(cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost));
                    }
                }
                bool ok = std::all_of(c.begin(), c.end(), [](double x) { return x == 3.0; });
                cout << "gpu result: " << (ok ? "OK" : "WRONG") << endl;
            }
        }

        if (gpu_fits) {
            CHECK(cudaFree(d_a));
            CHECK(cudaFree(d_b));
            CHECK(cudaFree(d_c));
        }
    }
}
