#include <omp.h>
#include <iostream>
#include <algorithm>
#include <vector>
#include <chrono>
#include <immintrin.h>
#include "cuda_utils.cuh"  // CHECK, ScopedTimer, ScopedGpuTimer
#include <random>   // add at the top of the file

using namespace std;

void histogram_local(vector<int>& data, size_t N, vector<int>& hist, int B) {
    #pragma omp parallel 
    {
        // Each thread has a private histogram (on its own cache)
        // No more cache invalidation issue, since everything is privatized
        vector<int> local(B, 0);

        // Split data across threads, each only writes to own local
        // Nowait useful when later works independent of the current for loop
        #pragma omp for schedule(static) nowait
        for (auto i=0; i<N; i++) {
            local[data[i]] += 1;
        }

        // Merge locals to global by cheap lock
        #pragma omp critical
        for (auto b=0; b<B; b++) {
            hist[b] += local[b];
        }

    }
}

// Version 0: a thread owns 1 element in data
__global__ void histogram_gpu(int* data, int N, int* hist, int B) {
    // mapping (thread, block) position to index in data
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    // skip edge case out-of-bound
    if (id >= N) return;                 
    
    // finding bin value
    int bin = data[id];

    // atomic add to global histogram
    atomicAdd(&hist[bin], 1);            
}

// Version 1: each thread owns 1 element, each block owns a shared local histogram
constexpr int NUM_BINS = 256;
__global__ void histogram_gpu_local(int* data, int N, int* hist, int B) {
    // 1 local histogram per block, shared by all threads
    __shared__ int local_hist[NUM_BINS];

    // zero local histogram co-operatively before reading data array
    // example: 
    // - blockDim.x = 256 -> thread 0 only fill b=0
    // - blockDim.x = 128 -> thread 0 will fill b=0 and b=128
    // - this is needed for accuracy in case blockDim.x not 256
    for (int b = threadIdx.x; b < NUM_BINS; b += blockDim.x)
        local_hist[b] = 0;
    __syncthreads();

    // mapping (thread, block) position to index in data
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    // only execute data elements if in-bound
    if (id < N) {
        // finding bin value
        int bin = data[id];

        // atomic add to local histogram
        atomicAdd(&local_hist[bin], 1);  
    };                 
    
    // need all threads to finish
    __syncthreads();

    // atomic add to global histogram co-operatively
    for (int b = threadIdx.x; b < NUM_BINS; b += blockDim.x)
        atomicAdd(&hist[b], local_hist[b]);
}

// Version 2: each thread owns a few element, each block owns a shared local histogram
__global__ void histogram_gpu_advanced(int* data, int N, int* hist, int B) {
        // 1 local histogram per block, shared by all threads
    __shared__ int local_hist[NUM_BINS];

    // zero local histogram co-operatively before reading data array
    // example: 
    // - blockDim.x = 256 -> thread 0 only fill b=0
    // - blockDim.x = 128 -> thread 0 will fill b=0 and b=128
    // - this is needed for accuracy in case blockDim.x not 256
    for (int b = threadIdx.x; b < NUM_BINS; b += blockDim.x)
        local_hist[b] = 0;
    __syncthreads();

    // mapping (thread, block) position to index in data
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    // each thread owns element: id, id + num_thread, id + 2*num_thread etc
    if (id < N) {
        // assigning total number of threads = blockDim * gridDim
        int nthread = blockDim.x * gridDim.x;

        // looping to find bin value
        for (int i = id; i < N; i += nthread) {
            int bin = data[i];
            // atomic add to local histogram
            atomicAdd(&local_hist[bin], 1);  
        }
    };                 
    
    // need all threads to finish
    __syncthreads();

    // atomic add to global histogram co-operatively
    for (int b = threadIdx.x; b < NUM_BINS; b += blockDim.x)
        atomicAdd(&hist[b], local_hist[b]);
}

int main() {
    const int N = 1e8 + 100;
    const int B = 256;

    // Build data
    vector<int> data(N);
    mt19937 rng(42);
    uniform_int_distribution<int> dist(0, B - 1);
    for (int i = 0; i < N; i++) data[i] = dist(rng);
    vector<int> hist(B, 0);

    // GPU setup: allocate once, copy the input once (it never changes)
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s\n", prop.name);

    int *d_data = nullptr, *d_hist = nullptr;
    CHECK(cudaMalloc(&d_data, size_t(N) * sizeof(int)));   // 400 MB
    CHECK(cudaMalloc(&d_hist, B * sizeof(int)));
    CHECK(cudaMemcpy(d_data, data.data(), size_t(N) * sizeof(int), cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks  = (N + threads - 1) / threads;
    vector<int> hist_gpu(B, 0);

    for (int r = 0; r < 5; r++) {
        cout << "round: " << r << endl;

        // CPU reference
        fill(hist.begin(), hist.end(), 0);
        {
            ScopedTimer t{"histogram_local (CPU)"};
            histogram_local(data, N, hist, B);
        }
        long long total = 0;
        for (int b = 0; b < B; b++) total += hist[b];
        cout << "Sanity check: " << total << endl;

        // GPU version 0
        CHECK(cudaMemset(d_hist, 0, B * sizeof(int)));       // zero the histogram on the GPU
        {
            ScopedGpuTimer t{"histogram_gpu v0 (global atomics)"};
            histogram_gpu<<<blocks, threads>>>(d_data, N, d_hist, B);
            CHECK(cudaGetLastError());
        }
        CHECK(cudaMemcpy(hist_gpu.data(), d_hist, B * sizeof(int), cudaMemcpyDeviceToHost));

        // Exact bin-by-bin check (integer counts)
        bool ok = (hist_gpu == hist);
        cout << "GPU matches CPU: " << (ok ? "yes" : "NO") << endl;

        // GPU version 1
        fill(hist_gpu.begin(), hist_gpu.end(), 0);
        CHECK(cudaMemset(d_hist, 0, B * sizeof(int)));       // zero the histogram on the GPU
        {
            ScopedGpuTimer t{"histogram_gpu v1 (local histogram per block)"};
            histogram_gpu_local<<<blocks, threads>>>(d_data, N, d_hist, B);
            CHECK(cudaGetLastError());
        }
        CHECK(cudaMemcpy(hist_gpu.data(), d_hist, B * sizeof(int), cudaMemcpyDeviceToHost));

        // Exact bin-by-bin check (integer counts)
        ok = (hist_gpu == hist);
        cout << "GPU matches CPU: " << (ok ? "yes" : "NO") << endl;

        // GPU version 2
        fill(hist_gpu.begin(), hist_gpu.end(), 0);
        CHECK(cudaMemset(d_hist, 0, B * sizeof(int)));       // zero the histogram on the GPU
        {
            ScopedGpuTimer t{"histogram_gpu v2 (each thread owns several elements)"};
            histogram_gpu_advanced<<<400, threads>>>(d_data, N, d_hist, B);
            CHECK(cudaGetLastError());
        }
        CHECK(cudaMemcpy(hist_gpu.data(), d_hist, B * sizeof(int), cudaMemcpyDeviceToHost));

        // Exact bin-by-bin check (integer counts)
        ok = (hist_gpu == hist);
        cout << "GPU matches CPU: " << (ok ? "yes" : "NO") << endl;
        
    }

    CHECK(cudaFree(d_data));
    CHECK(cudaFree(d_hist));
    return 0;
}