#include <omp.h>
#include <iostream>
#include <algorithm>
#include <vector>
#include <chrono>
#include <immintrin.h>
#include "cuda_utils.cuh"  // CHECK, ScopedTimer, ScopedGpuTimer
#include <random>   // add at the top of the file

using namespace std;

// A = | 1 2 3 |        B = | row0 |   (each row of B is P numbers)
//     | 4 5 6 |            | row1 |
//                          | row2 |
// C row 0 = A[0, 0] * B[0, :] + A[0, 1] * B[1, :] + A[0, 2] * B[2, :]
// C row 0 = 1 × row0 + 2 × row1 + 3 × row2
void matrix_multiply_advanced(const vector<float>& A, const vector<float>& B,
                         vector<float>& C, int M, int N, int P) {
    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
        float* c = &C[m * P];                      // find row m in C
        for (int p = 0; p < P; ++p) c[p] = 0.0;     // fill all row m of C with 0.0
        for (int n = 0; n < N; ++n) {               // for each row n of B
            const float a = A[m * N + n];          // collect the scale 'a' (same as naive)
            const float* b = &B[n * P];            // find row n in B
            for (int p = 0; p < P; ++p) {
                c[p] += a * b[p];                   // row m in C += a*(row n in B)
            }
        }
    }
}

// GPU version: 1 thread for each row m in C
__global__ void gpu_matrix_multiply(float* A, float* B, float* C, int M, int N, int P) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) {return;}                   // out-of-bound edge case
    float *c = &C[m * P];                  // find row m in C
    for (int p = 0; p < P; ++p) {           // fill all row m of C with 0.0
        c[p] = 0.0;
    }
    for (int n = 0; n < N; ++n) {           // for each row n of B
        const float* b = &B[n * P];        // access B[n, :]
        const float a = A[m * N + n];      // access A[m, n]

        // update C[m, p] += A[m, n] * B[n, p]
        for (int p = 0; p < P; ++p) {
            c[p] += a * b[p];
        }
    }
}

// GPU advanced: parallel over all elements of C (2D, not just each 1D column)
__global__ void gpu_matrix_advanced(float* A, float* B, float* C, int M, int N, int P) {
    // Index for flat output C
    int out_idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Out-of-bound edge case
    if (out_idx >= M * P) {return;}

    // Obtain row and column
    int m = out_idx / P;
    int p = out_idx % P;

    // C[m, p] = sum_over_n (A[m, n] * B[n, p])
    float val = 0.0;
    for (int n=0; n<N; ++n) {
        val += A[m * N + n] * B[n * P + p];
    }
    // Write to a slot in C matrix
    C[out_idx] = val;
}

constexpr int TILE = 16;

__global__ void gpu_matrix_ultimate(float* A, float* B, float* C, int M, int N, int P) {
    // Index in 2D (Grid-view)
    //                  blockIdx.x=0  blockIdx.x=1  blockIdx.x=2
    // cols:             0  1  2  3    4  5  6  7    8  9 10 11
    //                +-------------+-------------+-------------+
    // row 0          |  a  .  .  . |  .  .  .  . |  .  .  .  . |
    // row 1          |  .  .  .  . |  .  .  b  . |  .  .  .  . |  <- blockIdx.y=0
    // row 2          |  .  .  .  . |  .  .  .  . |  .  .  .  . |
    // row 3          |  .  .  .  . |  .  .  .  . |  e  .  .  . |
    //                +-------------+-------------+-------------+
    // row 4          |  .  .  .  . |  .  .  .  . |  .  .  .  . |
    // row 5          |  .  .  .  . |  .  .  .  . |  .  .  .  . |  <- blockIdx.y=1
    // row 6          |  .  d  .  . |  .  .  .  . |  .  .  .  . |
    // row 7          |  .  .  .  . |  .  .  .  . |  .  .  .  c |
    //                +-------------+-------------+-------------+
    // Zoom into 1 block view
    //                      threadIdx.x
    //                  0   1   2   3
    //               +---------------+
    // threadIdx.y 0 | .   .   .   . |
    //             1 | .   .   .   . |
    //             2 | .   .   .   . |
    //             3 | .   .   .   . |
    //               +---------------+

    // Two tiles in shared memory: one copy per block, seen by all 256 threads of that block
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    // This thread mapping to (row, column) in C
    int row = blockIdx.y * blockDim.y + threadIdx.y; 
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Define number of steps
    float val = 0.0f;
    int num_steps = (N + TILE - 1) / TILE;             // ceil(N / TILE) = 188 for N = 3000

    // Loop over number of steps
    // Each step: val is updated partially, but 16x fewer global memory fetch
    // The idea is the same in OpenMP: instead of updating 1 completely, we update many partially
    for (int t=0; t < num_steps; ++t) {
        int a_col = t * TILE + threadIdx.x;
        int b_row = t * TILE + threadIdx.y;

        // Element of A = A[row][a_col] and check validity else fill 0
        if (row < M && a_col < N) {
            As[threadIdx.y][threadIdx.x] = A[row * N + a_col];  // Valid = copy
        }
        else {
            As[threadIdx.y][threadIdx.x] = 0.0f;                // Invalid = fill 0
        }

        // Element of B = B[b_row][col]
        if (b_row < N && col < P) {
            Bs[threadIdx.y][threadIdx.x] = B[b_row * P + col];  // Valid = copy
        }
        else {
            Bs[threadIdx.y][threadIdx.x] = 0.0f;
        }

         __syncthreads();   // wait: nobody reads the tiles until everyone has loaded

         // Each thread updates its value partially 
        for (int k=0; k < TILE; ++k) {
            val += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }

          __syncthreads();   // wait: nobody reads the tiles until everyone has loaded
    }
    if (row < M && col < P) {
        C[row * P + col] = val; 
    }
}

// Register-tiled SGEMM: block computes a 64x64 tile of C, each of 256 threads a 4x4 patch
constexpr int BM = 64, BN = 64, BK = 8;   // block tile: 64 rows x 64 cols of C, step 8 along N
constexpr int TM = 4,  TN = 4;            // per-thread tile: 4x4 outputs in registers

__global__ void gpu_matrix_regtile(const float* A, const float* B, float* C,
                                   int M, int N, int P) {
    __shared__ float As[BK][BM];          // A tile stored transposed: As[k][m]
    __shared__ float Bs[BK][BN];          // B tile: Bs[k][n]

    const int tid  = threadIdx.x;         // 0..255 (1D block)
    const int tRow = tid / (BN / TN);     // 0..15: which 4-row group of the block tile
    const int tCol = tid % (BN / TN);     // 0..15: which 4-col group
    const int rowBase = blockIdx.y * BM;
    const int colBase = blockIdx.x * BN;

    float acc[TM][TN] = {0.0f};           // 16 partial sums, in registers
    float aReg[TM], bReg[TN];

    for (int k0 = 0; k0 < N; k0 += BK) {
        // Cooperative load: 64x8 of A and 8x64 of B = 512 values each, 2 per thread
        for (int i = tid; i < BM * BK; i += blockDim.x) {
            int r = i / BK, c = i % BK;
            int gr = rowBase + r, gc = k0 + c;
            As[c][r] = (gr < M && gc < N) ? A[gr * N + gc] : 0.0f;
        }
        for (int i = tid; i < BK * BN; i += blockDim.x) {
            int r = i / BN, c = i % BN;
            int gr = k0 + r, gc = colBase + c;
            Bs[r][c] = (gr < N && gc < P) ? B[gr * P + gc] : 0.0f;
        }
        __syncthreads();

        for (int k = 0; k < BK; ++k) {
            // 4 values of A and 4 of B from shared memory → 16 multiply-adds
            for (int i = 0; i < TM; ++i) aReg[i] = As[k][tRow * TM + i];
            for (int j = 0; j < TN; ++j) bReg[j] = Bs[k][tCol * TN + j];
            for (int i = 0; i < TM; ++i)
                for (int j = 0; j < TN; ++j)
                    acc[i][j] += aReg[i] * bReg[j];
        }
        __syncthreads();
    }

    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j) {
            int r = rowBase + tRow * TM + i, c = colBase + tCol * TN + j;
            if (r < M && c < P) C[r * P + c] = acc[i][j];
        }
}

int main() {
    int M = 2000;
    int N = 3000; 
    int P = 1000; 

    // A = [[1, 1, 1], [1, 1, 1]]
    // B = [2, 2, 2]
    // vector<float> A(M*N, 1.0);
    // vector<float> B(N*P, 2.0);
    // vector<float> C(M*P, 0.0);
    vector<float> A(M*N);
    vector<float> B(N*P);
    vector<float> C(M*P, 0.0f);

    std::mt19937 rng(42);                              // random generator with a fixed seed (42):
    std::uniform_int_distribution<int> dist(-3, 3);    // whole numbers from -3 to 3
    for (auto& x : A) x = float(dist(rng));
    for (auto& x : B) x = float(dist(rng));

    // CUDA setup
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s\n", prop.name);
    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    CHECK(cudaMalloc(&d_A, M * N * sizeof(float)));
    CHECK(cudaMalloc(&d_B, N * P * sizeof(float)));
    CHECK(cudaMalloc(&d_C, M * P * sizeof(float)));

    for (auto i=0; i<2; i++) {
        cout << "round: " << i << endl;

        {
            ScopedTimer t{"parallel_matrix_multiply_advanced"};
            matrix_multiply_advanced(A, B, C, M, N, P);
        }

        vector<float> C_cpu = C;

        // Copy data from cpu to gpu
        std::fill(C.begin(), C.end(), 0.0f);
        int threads = 256;                               // threads per block
        int blocks = (M * P + threads - 1) / threads;     // enough blocks to cover size
        CHECK(cudaMemcpy(d_A, A.data(), M * N * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_B, B.data(), N * P * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_C, C.data(), M * P * sizeof(float), cudaMemcpyHostToDevice));
        {
            ScopedGpuTimer t{"gpu_matrix_multiply"};

            // Apply kernel
            gpu_matrix_advanced<<<blocks, threads>>>(d_A, d_B, d_C, M, N, P);
            CHECK(cudaGetLastError());
        }
        CHECK(cudaMemcpy(C.data(), d_C, M * P * sizeof(float), cudaMemcpyDeviceToHost));
        
        // check if number matching cpu version
        bool check = true;
        for (int i=0; i<M*P; i++) {
            if (C_cpu[i] != C[i]) {
                check = false;
                break;
            } 
        }
        cout << check << endl;

        // Copy data from cpu to gpu
        std::fill(C.begin(), C.end(), 0.0f);
        dim3 threads2d(TILE, TILE);                // threads per block

        // row = y-axis, column = x-axis
        dim3 blocks2d((P + TILE - 1) / TILE, (M + TILE - 1) / TILE); // blocks per grid   
        CHECK(cudaMemcpy(d_A, A.data(), M * N * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_B, B.data(), N * P * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_C, C.data(), M * P * sizeof(float), cudaMemcpyHostToDevice));

        {
            ScopedGpuTimer t{"gpu_matrix_ultimate"};

            // Apply kernel
            gpu_matrix_ultimate<<<blocks2d, threads2d>>>(d_A, d_B, d_C, M, N, P);
            CHECK(cudaGetLastError());
        }
        CHECK(cudaMemcpy(C.data(), d_C, M * P * sizeof(float), cudaMemcpyDeviceToHost));
        
        // check if number matching cpu version
        check = true;
        for (int i=0; i<M*P; i++) {
            if (C_cpu[i] != C[i]) {
                check = false;
                break;
            } 
        }
        cout << check << endl;

        // Copy data from cpu to gpu
        std::fill(C.begin(), C.end(), 0.0f);
        // Launch
        dim3 threadsR(256);
        dim3 blocksR((P + BN - 1) / BN, (M + BM - 1) / BM);
        {
            ScopedGpuTimer t{"gpu_matrix_ultimate"};
            gpu_matrix_regtile<<<blocksR, threadsR>>>(d_A, d_B, d_C, M, N, P);
            CHECK(cudaGetLastError());
        }
        CHECK(cudaMemcpy(C.data(), d_C, M * P * sizeof(float), cudaMemcpyDeviceToHost));

        // check if number matching cpu version
        check = true;
        for (int i=0; i<M*P; i++) {
            if (C_cpu[i] != C[i]) {
                check = false;
                break;
            } 
        }
        cout << check << endl;

    }
    return 0;
}