// cuda_utils.cuh - shared helpers for all programs in the src folder
//   CHECK(call)        stop with a readable message if a CUDA call fails
//   ScopedTimer        CPU wall-clock timer (prints when it goes out of scope)
//   ScopedGpuTimer     GPU timer using CUDA events (prints when it goes out of scope)
//
// Usage:  #include "cuda_utils.cuh"   (the build adds -I include)
#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <cuda_runtime.h>

// ---------------------------------------------------------------------------
// Error checking
// ---------------------------------------------------------------------------
#define CHECK(call)                                                          \
    do {                                                                     \
        cudaError_t err_ = (call);                                           \
        if (err_ != cudaSuccess) {                                           \
            std::printf("CUDA error: %s (%s:%d)\n", cudaGetErrorString(err_),\
                        __FILE__, __LINE__);                                 \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

// ---------------------------------------------------------------------------
// CPU timer
// ---------------------------------------------------------------------------
class ScopedTimer {
public:
    using ClockType = std::chrono::steady_clock;

    explicit ScopedTimer(const char* label)
        : label_{label}, start_{ClockType::now()} {}

    ScopedTimer(const ScopedTimer&) = delete;
    ScopedTimer(ScopedTimer&&) = delete;
    auto operator=(const ScopedTimer&) -> ScopedTimer& = delete;
    auto operator=(ScopedTimer&&) -> ScopedTimer& = delete;

    ~ScopedTimer() {
        using namespace std::chrono;
        auto elapsed = ClockType::now() - start_;
        double ms = duration<double, std::milli>(elapsed).count();
        std::cout << ms << " ms  " << label_ << '\n';
    }

private:
    const char* label_{};
    const ClockType::time_point start_{};
};

// ---------------------------------------------------------------------------
// GPU timer: uses CUDA events, which the GPU timestamps itself.
// Needed because a kernel launch returns to the CPU immediately, before the
// GPU has finished; a CPU clock alone would measure almost nothing.
// ---------------------------------------------------------------------------
class ScopedGpuTimer {
public:
    explicit ScopedGpuTimer(const char* label) : label_{label} {
        cudaEventCreate(&start_);
        cudaEventCreate(&stop_);
        cudaEventRecord(start_);
    }

    ScopedGpuTimer(const ScopedGpuTimer&) = delete;
    ScopedGpuTimer(ScopedGpuTimer&&) = delete;
    auto operator=(const ScopedGpuTimer&) -> ScopedGpuTimer& = delete;
    auto operator=(ScopedGpuTimer&&) -> ScopedGpuTimer& = delete;

    ~ScopedGpuTimer() {
        cudaEventRecord(stop_);
        cudaEventSynchronize(stop_);  // wait for the GPU to reach the stop mark
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start_, stop_);
        std::cout << ms << " ms  " << label_ << '\n';
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }

private:
    const char* label_{};
    cudaEvent_t start_{}, stop_{};
};
