# 07 Dec 2026 (CUDA: Regtile Kernel Deep Dive)

**Overview: what is it doing?**
- **Input**
    - `A`, `B`, `C`, `M = 2000`, `N = 3000`, `P = 1000`
    - Block of threads (1D): 256
    - Grid of blocks (2D): `(ceil(1000 / 64), ceil(2000 / 64)) = (16, 32)`
- **Built-in**
    - `threadIdx.x` → which thread in the block (0-255)    
    - `blockIdx.x`, `blockIdx.y` → which block in the grid (0–15, 0–31)
    - `blockDim.x` → size of a block `(256)`
    - `gridDim` → size of the grid `(16, 32)`
- **Output**
    - Results written to `C` in global memory (the kernel returns nothing), 16 values per thread coordinate

**What does each thread own?**
- A 4 × 4 region of `C` (16 outputs), written once at the end
- Its share of the cooperative load: 2 slots of `As` and 2 slots of `Bs` per step
- Private registers:
    - `acc[4][4]` → 16 running sums, one per output
    - `aReg[4]` → 4 values of A (its 4 rows, current k)
    - `bReg[4]` → 4 values of B (its 4 columns, current k)

**What does each block own?**
- A 64 × 64 region of `C` (4,096 outputs = 256 threads × 16)
- Its own shared tiles `As` and `Bs` (2 × 64 × 8 floats = 4 KB)

**What is the difference compared to ultimate version?**
- Similar: a block will copy from A, B to As, Bs
    - ultimate: copy 16x16 region
    - regtile: copy 64x8 region
- Difference:
    - Each thread works out which 4x4 it owns in 64x64
        - tRow = `threadIdx.x / 16` -> owning rows: (tRow * 4) to (tRow * 4 + 3)
        - tCol = `threadIdx.x % 16` -> owning cols: (tCol * 4) to (tCol * 4 + 3)
        - tRow, tCol takes value from 0-15
    - Copy 4 values from `As` to `aReg` (column vector) and `Bs` to `bReg` (row vector)
    - Accumulate to `acc[4][4]` partially
 ```
 # Regtile version (8 fetches for 16 ops)
  col of A (right)  row of B (down)        perform 16 products
   aReg[0]                         a0·b0  a0·b1  a0·b2  a0·b3
   aReg[1]   ×  [b0 b1 b2 b3]  =   a1·b0  a1·b1  a1·b2  a1·b3
   aReg[2]                         a2·b0  a2·b1  a2·b2  a2·b3
   aReg[3]                         a3·b0  a3·b1  a3·b2  a3·b3

 # Ultimate version (8 fetches for 4 ops)
  row of A                                      col of B      only obtain 4 products
                                                Bs[0, 0]
 As[0, 0] As[0, 1] As[0, 2] As[0, 3]     ×      Bs[1, 0]   =    C[0, 0]
                                                Bs[2, 0]
                                                Bs[3, 0]    
```
**Why it is faster than ultimate version?**
- Uses the (column of A) × (row of B) view: each k is an outer product, so each value loaded into registers is reused 4 times
    - ultimate: 32 shared reads for 16 multiply-adds (2 per multiply-add, each value used once)
    - regtile: 8 shared reads for 16 multiply-adds (0.5 per multiply-add)
- Bigger block tile (64 × 64 vs 16 × 16): each value fetched from global memory is reused by 64 outputs instead of 16

# 06 Dec 2026 (CUDA: Ultimate Kernel Deep Dive)

**Overview: what is it doing?**
- **Input**
    - `A`, `B`, `C`, `M = 2000`, `N = 3000`, `P = 1000`
    - Block of threads (2D): `(16, 16)`
    - Grid of blocks: `(ceil(1000 / 16), ceil(2000 / 16)) = (63, 125)`
- **Built-in**
    - `threadIdx.x`, `threadIdx.y` → which thread in the block (0–15)
    - `blockIdx.x`, `blockIdx.y` → which block in the grid (0–62, 0–124)
    - `blockDim.x`, `blockDim.y` → size of a block `(16, 16)`
    - `gridDim` → size of the grid `(63, 125)`
    - `__shared__` → fast memory shared by the 256 threads of a block
    - `__syncthreads()` → barrier synchronizing the threads of a block
- **Output**
    - Results written to `C` in global memory (the kernel returns nothing), one value per thread coordinate

**What does each thread own?**
- One output value `C[row][col]`, written once at the end
- One slot in each shared tile `As`, `Bs` (no overlap between threads of a block)

**What does each block own?**
- A 16 × 16 region of `C` (256 outputs)
- Its own shared memory tiles `As`, `Bs` (every block has its own copy)

**How many are launched?**
- Blocks: 63 × 125 = 7,875
- Threads: 7,875 × 256 = 2,016,000
- `C` has 2,000,000 values, so 16,000 threads have no output

**How many run concurrently?**
- Resident (interleaved): ~10,000 threads
- Executing at any instant: ~640 threads

**Why is writing to shared memory `As`, `Bs` safe?**
- Each block owns a 16 × 16 region of `C`, and also its own `As`, `Bs`
- Inside a block, each thread has a unique slot to write
- `__syncthreads()` prevents reading before `As`, `Bs` are complete
- Step `t` inside a block:
    - A tile = `A[the block's 16 rows][columns 16t … 16t+15]` ← slides RIGHT along A
    - B tile = `B[rows 16t … 16t+15][the block's 16 columns]` ← slides DOWN along B

**Why is it faster than the advanced version?**
- Threads mostly read from shared memory (fast) instead of global memory (slow)
- **Advanced:** 256 cooks, each running to the fridge for every single ingredient they need, often something their neighbour just fetched
- **Ultimate:** 256 cooks share one table (shared memory). For each step:
    1. Clear the table
    2. Each cook brings one item from the fridge (no overlap)
    3. Wait until the table is fully stocked
    4. Every cook works from the same table

# 29 Nov 2026 (CUDA: Matrix Multiplication)

**Problem statement**
- C (M × P) = A (M × N) × B (N × P), float, flat row-major arrays
- Settings: M = 2000, N = 3000, P = 1000 → 2·M·N·P = 12 GFLOP (same as the 04 Oct OpenMP session)
- Inputs: random whole numbers in [−3, 3] (seed 42)
    - Every product and partial sum is an exact integer in float (|sum| ≤ 9 × 3000 = 27,000 < 2²⁴) → `C_cpu[i] == C_gpu[i]` exact comparison is valid despite different summation order
- Reference: OpenMP `matrix_multiply_advanced` (row of C += a × row of B)

**CUDA basics used**
- `__global__` kernel, launched with `<<<blocks, threads>>>`
- Thread index: `blockIdx.x * blockDim.x + threadIdx.x`; bounds check (`if (idx >= size) return;`) because the grid rounds up
- `cudaMalloc` / `cudaMemcpy` (host ↔ device), `CHECK(...)` around every API call, `cudaGetLastError()` after launch
- `ScopedGpuTimer` (in `cuda_utils.cuh`) times the kernel only: copies to/from the GPU are NOT included

**Version 0: gpu_matrix_multiply (1 thread per row of C)**
- Direct port of the CPU kernel: thread m computes the whole row m of C
- Only M = 2000 threads: far too few for a GPU (needs tens of thousands in flight to hide memory latency)
- Speed 8-10x slower than CPU version
- Reason: single thread in GPU is much weaker than CPU, while the main advantage is massive parallelism

**Version 1: gpu_matrix_advanced (1 thread per element of C, 1D blocks)**
```cpp
int out_idx = blockIdx.x * blockDim.x + threadIdx.x;   // flat index into C
if (out_idx >= M * P) return;
int m = out_idx / P, p = out_idx % P;
float val = 0.0f;
for (int n = 0; n < N; ++n) val += A[m * N + n] * B[n * P + p];
C[out_idx] = val;
```
- Launch: 256 threads per block, `(M*P + 255) / 256` blocks → 2M threads
- Each thread reads its whole row of A and column of B from global memory
- Coalescing is fine: neighbouring threads read neighbouring `B[n*P + p]`, and the same `A[m*N + n]` (broadcast)
- Speed: ~577ms (timer label in code says `gpu_matrix_multiply`, kernel launched is `gpu_matrix_advanced`)
![alt text](image/image_0.png)

**Version 2: gpu_matrix_ultimate (2D blocks + shared-memory tiling)**
```cpp
constexpr int TILE = 16;
__shared__ float As[TILE][TILE], Bs[TILE][TILE];     // one copy per block, on-chip
int row = blockIdx.y * blockDim.y + threadIdx.y;
int col = blockIdx.x * blockDim.x + threadIdx.x;
float val = 0.0f;
for (int t = 0; t < (N + TILE - 1) / TILE; ++t) {    // 188 steps for N = 3000
    // each thread loads ONE value of A and ONE of B (0 if out of range)
    As[ty][tx] = (row < M && t*TILE + tx < N) ? A[row*N + t*TILE + tx] : 0.0f;
    Bs[ty][tx] = (t*TILE + ty < N && col < P) ? B[(t*TILE + ty)*P + col] : 0.0f;
    __syncthreads();                                 // tiles complete before anyone reads
    for (int k = 0; k < TILE; ++k) val += As[ty][k] * Bs[k][tx];
    __syncthreads();                                 // everyone done before tiles are overwritten
}
if (row < M && col < P) C[row*P + col] = val;
```
- Launch: `dim3 threads(16, 16)`, `dim3 blocks((P+15)/16, (M+15)/16)`: x = columns, y = rows
- Pattern: load tile → sync → compute from shared → sync
- Speed: ~68ms

![alt text](image/image_1.png)

**Results (best of 2, kernel time only)**

| Version | Time | GFLOP/s | vs CPU |
|---|---|---|---|
| CPU OpenMP `matrix_multiply_advanced` (laptop) | ~773ms | ~16 | 1.0x |
| GPU 1D, 1 thread per element | ~577ms | ~21 | ~1.3x |
| GPU 2D, shared-memory tiles | ~68ms | ~176 | ~11x |
| GPU 2D, register tiles | ~23ms | ~510 | ~33x | 

*Laptop: NVIDIA GeForce MX350. GPU times exclude host ↔ device copies.*

**Why tiling is faster: global fetches per block**

| | advanced (1D) | ultimate (2D tiled) |
|---|---|---|
| Who fetches from global memory | each of 256 threads fetches its full row of A and column of B: 256 × 2 × 3000 | the block fetches each pair of tiles once per step: 188 × (256 + 256) |
| Values fetched | 1,536,000 | 96,256 |

- Same multiply-adds; global traffic drops by TILE (16x)
- In the tiled version each value fetched once is reused by 16 threads from shared memory
- Global memory ~ DRAM (hundreds of cycles); shared memory ~ programmer-managed L1 (on-chip, tens of cycles)
- Caveat: this counts requests. L1/L2 caches catch some repeats in the 1D version, so real DRAM traffic drops less than 16x. Shared memory makes reuse guaranteed instead of hoping the cache keeps it

**Why the 2D square shape matters**
- Output C[m][p] needs row m of A and column p of B
- Block computing an h × w patch of C needs (h + w) × N input values for h × w outputs
- For a fixed number of outputs, h + w is smallest when the patch is square (perimeter vs area)
    - 1 × 256 strip: (1 + 256) × 3000 ≈ 771,000 values (A row shared, but every output needs its own B column)
    - 16 × 16 square: (16 + 16) × 3000 = 96,000 values (each row of A and column of B shared by 16 outputs)
- Method: start from the C region a block owns, count inputs needed, pick the shape with the fewest per output (maximize arithmetic intensity = work per byte)

**Two separate decisions**
1. Shape of the C region → creates the reuse
2. Splitting N into steps of TILE → makes the reused data fit in shared memory (16 rows × 3000 floats would be ~384 KB; one pair of tiles is 2 KB). Partial sums accumulate in `val` across steps
- Same two decisions as the CPU "ultimate" matmul (4 rows of C at once, working set in L1)

**CPU ideas → GPU**

| CPU (OpenMP sessions) | GPU (CUDA) |
|---|---|
| DRAM | global memory |
| L1/L2 cache (automatic) | shared memory (explicit, per block) + L1/L2 |
| Cache lines, sequential access | coalescing: a warp's 32 threads should read neighbouring addresses |
| Out-of-order execution, hyperthreads hide latency | thousands of warps in flight; GPU switches warps while one waits |
| OpenMP barrier | `__syncthreads()`, scope = one block |
| Tiling / blocking (matmul, feat_block) | shared-memory tiles |

- CUDA code looks scarier mainly because cache management is written out by hand; the recurring patterns are index mapping, bounds checks, and load → sync → compute → sync
- The four questions still apply: who works on what, who writes where, where the data comes from, what limits the core
