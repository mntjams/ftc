// Stands in for CUDA where g++ compiles the generated Entries, for the host backend of the tests.
// A launch calls its kernel once for each of its threads, one after another.
#pragma once
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x = 1, unsigned y = 1, unsigned z = 1) : x(x), y(y), z(z) {}
};
inline thread_local dim3 gridDim, blockDim, blockIdx, threadIdx;

// The work of a launch is done when it returns, so there is never an error to report.
using cudaStream_t = void *;
enum cudaError_t { cudaSuccess };
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline const char *cudaGetErrorString(cudaError_t) { return "none"; }

namespace host_backend {
// Call `run(data)` for each thread of a launch, with the four variables above set for it.
void run_threads(dim3 grid, dim3 block, void (*run)(void *), void *data);

template<class... P>
void launch_kernel(void (*kernel)(P...), dim3 grid, dim3 block, std::decay_t<P>... arguments) {
    auto run = [&] { kernel(arguments...); };
    run_threads(grid, block, [](void *data) { (*static_cast<decltype(run) *>(data))(); }, &run);
}

// Takes the place of `kernel<<<grid, block, 0, stream>>>`.
template<class... P>
auto configure(void (*kernel)(P...), dim3 grid, dim3 block, std::size_t, cudaStream_t) {
    return [=](std::decay_t<P>... arguments) { launch_kernel(kernel, grid, block, arguments...); };
}

// `&Queued<&kernel>::run` takes the place of the address of a kernel that the runtime launches from its queue.
template<auto Kernel> struct Queued;
template<class... P, void (*Kernel)(P...)> struct Queued<Kernel> {
    static void run(void *const *arguments, const std::uint32_t *grid, const std::uint32_t *block) {
        unpack(arguments, {grid[0], grid[1], grid[2]}, {block[0], block[1], block[2]},
               std::index_sequence_for<P...>());
    }
    template<std::size_t... I>
    static void unpack(void *const *arguments, dim3 grid, dim3 block, std::index_sequence<I...>) {
        launch_kernel(Kernel, grid, block, *static_cast<std::decay_t<P> *>(arguments[I])...);
    }
};
} // namespace host_backend
