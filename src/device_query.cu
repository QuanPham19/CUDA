// device_query.cu - print what your GPU has and what its limits are.
// Build: press Ctrl+Shift+B in VS Code (output goes to build\)
#include <cstdio>
#include "cuda_utils.cuh"

// CUDA doesn't report "cores per SM" directly; it depends on the chip generation.
int cores_per_sm(int major, int minor) {
    switch (major * 10 + minor) {
        case 50: case 52: case 53: return 128;  // Maxwell
        case 60: return 64;                     // Pascal (data-centre P100)
        case 61: case 62: return 128;           // Pascal (GeForce, incl. MX350)
        case 70: case 72: case 75: return 64;   // Volta / Turing
        case 80: return 64;                     // Ampere (A100)
        case 86: case 87: case 89: return 128;  // Ampere / Ada (GeForce)
        default: return -1;                     // unknown / newer
    }
}

int main() {
    int count = 0;
    cudaGetDeviceCount(&count);
    printf("CUDA devices found: %d\n", count);

    for (int dev = 0; dev < count; dev++) {
        cudaDeviceProp p;
        cudaGetDeviceProperties(&p, dev);

        int clock_khz = 0, mem_clock_khz = 0;
        cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev);
        cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, dev);

        int cores = cores_per_sm(p.major, p.minor);
        double bandwidth_gbs = 2.0 * mem_clock_khz * 1e3 * (p.memoryBusWidth / 8) / 1e9;

        printf("\n=== Device %d: %s ===\n", dev, p.name);
        printf("Compute capability:            %d.%d  (use -arch=sm_%d%d)\n",
               p.major, p.minor, p.major, p.minor);

        printf("\n--- Hardware ---\n");
        printf("SMs (multiprocessors):         %d\n", p.multiProcessorCount);
        printf("CUDA cores per SM:             %d\n", cores);
        printf("CUDA cores total:              %d\n", cores * p.multiProcessorCount);
        printf("GPU clock:                     %.0f MHz\n", clock_khz / 1e3);
        printf("Global memory (VRAM):          %.0f MB\n", p.totalGlobalMem / 1048576.0);
        printf("Memory bus width:              %d bits\n", p.memoryBusWidth);
        printf("Peak memory bandwidth:         %.1f GB/s\n", bandwidth_gbs);
        printf("L2 cache:                      %d KB\n", p.l2CacheSize / 1024);

        printf("\n--- Threads and blocks (launch limits) ---\n");
        printf("Warp size:                     %d threads\n", p.warpSize);
        printf("Max threads per block:         %d\n", p.maxThreadsPerBlock);
        printf("Max block size (x, y, z):      %d x %d x %d\n",
               p.maxThreadsDim[0], p.maxThreadsDim[1], p.maxThreadsDim[2]);
        printf("Max grid size  (x, y, z):      %d x %d x %d blocks\n",
               p.maxGridSize[0], p.maxGridSize[1], p.maxGridSize[2]);

        printf("\n--- What fits on one SM at the same time ---\n");
        printf("Max resident threads per SM:   %d\n", p.maxThreadsPerMultiProcessor);
        printf("Max resident blocks per SM:    %d\n", p.maxBlocksPerMultiProcessor);
        printf("Max resident threads, whole GPU: %d\n",
               p.maxThreadsPerMultiProcessor * p.multiProcessorCount);
        printf("Registers per SM:              %d\n", p.regsPerMultiprocessor);
        printf("Registers per block (max):     %d\n", p.regsPerBlock);

        printf("\n--- Memory per block ---\n");
        printf("Shared memory per block:       %zu KB\n", p.sharedMemPerBlock / 1024);
        printf("Shared memory per SM:          %zu KB\n", p.sharedMemPerMultiprocessor / 1024);
        printf("Constant memory:               %zu KB\n", p.totalConstMem / 1024);
    }
    return 0;
}
