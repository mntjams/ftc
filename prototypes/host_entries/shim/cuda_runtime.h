// PROTOTYPE of #567: enough of CUDA for g++ to run the kernels of generated Entries.
// Generated kernels use no barrier, shared memory or atomic, so the threads of a launch can run one after another.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)

struct dim3 { unsigned x, y, z; dim3(unsigned x = 1, unsigned y = 1, unsigned z = 1) : x(x), y(y), z(z) {} };
using cudaStream_t = void *;
enum cudaError_t { cudaSuccess };
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline const char *cudaGetErrorString(cudaError_t) { return "none"; }

inline thread_local dim3 gridDim, blockDim, blockIdx, threadIdx;

namespace host_cuda {
// The order in which the threads of a launch run: forward, reverse, shuffle or, on several threads, parallel.
inline const std::string &order() {
    static const std::string value = std::getenv("HOST_ORDER") ? std::getenv("HOST_ORDER") : "forward";
    return value;
}
template<class Kernel> struct Launch {
    Kernel kernel;
    dim3 grid, block;
    template<class... A> void operator()(A... arguments) const {
        const std::size_t threads = std::size_t(block.x) * block.y * block.z;
        const std::size_t total = std::size_t(grid.x) * grid.y * grid.z * threads;
        const auto run = [&](std::size_t point) {
            const std::size_t in_block = point % threads, in_grid = point / threads;
            gridDim = grid; blockDim = block;
            threadIdx = dim3(in_block % block.x, in_block / block.x % block.y, in_block / block.x / block.y);
            blockIdx = dim3(in_grid % grid.x, in_grid / grid.x % grid.y, in_grid / grid.x / grid.y);
            kernel(arguments...);
        };
        if (order() == "forward") for (std::size_t i = 0; i < total; ++i) run(i);
        else if (order() == "reverse") for (std::size_t i = total; i-- > 0;) run(i);
        else if (order() == "shuffle") {
            std::vector<std::size_t> points(total);
            std::iota(points.begin(), points.end(), 0);
            std::shuffle(points.begin(), points.end(), std::mt19937(567));
            for (const auto i : points) run(i);
        } else {
            // Neighbouring points run on different threads, so that ThreadSanitizer sees every conflict.
            constexpr std::size_t team = 4;
            std::vector<std::thread> workers;
            for (std::size_t t = 0; t < team; ++t)
                workers.emplace_back([&, t] { for (std::size_t i = t; i < total; i += team) run(i); });
            for (auto &worker : workers) worker.join();
        }
    }
};
template<class Kernel>
Launch<Kernel> launch(Kernel kernel, dim3 grid, dim3 block, std::size_t = 0, cudaStream_t = nullptr) { return {kernel, grid, block}; }

// What a queued launch calls: a kernel with its arguments behind pointers.
template<auto Kernel> struct Packed;
template<class... A, void (*Kernel)(A...)> struct Packed<Kernel> {
    static void run(void *const *arguments, const unsigned *grid, const unsigned *block) {
        call(arguments, grid, block, std::index_sequence_for<A...>());
    }
    template<std::size_t... I>
    static void call(void *const *arguments, const unsigned *grid, const unsigned *block, std::index_sequence<I...>) {
        launch(Kernel, dim3(grid[0], grid[1], grid[2]), dim3(block[0], block[1], block[2]))(
            *static_cast<std::decay_t<A> *>(arguments[I])...);
    }
};
}
