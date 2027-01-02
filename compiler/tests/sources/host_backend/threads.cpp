// How the host backend of the tests runs the threads of a launch: one after another, in the order that
// FORT_TEST_THREAD_ORDER gives. Forward order would hide a dependence that the compiler missed.
// With ThreadSanitizer, four host threads share them, so that it sees which ones depend on each other.
#include "cuda_runtime.h"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace host_backend {
namespace {
// The numbers of the threads in the order in which they run: "forward", "reverse" or, for a seed, "shuffle:567".
std::vector<std::size_t> list_threads(std::size_t count) {
    const char *variable = std::getenv("FORT_TEST_THREAD_ORDER");
    const std::string order = variable ? variable : "reverse", shuffle = "shuffle:";
    std::vector<std::size_t> threads(count);
    std::iota(threads.begin(), threads.end(), 0);
    if (order == "reverse") std::reverse(threads.begin(), threads.end());
    else if (order.rfind(shuffle, 0) == 0)
        std::shuffle(threads.begin(), threads.end(), std::mt19937(std::stoul(order.substr(shuffle.size()))));
    else if (order != "forward") {
        std::cerr << "FORT_TEST_THREAD_ORDER must be forward, reverse or shuffle:SEED, not " << order << '\n';
        std::abort();
    }
    return threads;
}
} // namespace

void run_threads(dim3 grid, dim3 block, void (*run)(void *), void *data) {
    const std::size_t block_threads = std::size_t{block.x} * block.y * block.z;
    const auto threads = list_threads(std::size_t{grid.x} * grid.y * grid.z * block_threads);
    const auto run_share = [&](std::size_t first, std::size_t step) {
        gridDim = grid;
        blockDim = block;
        for (std::size_t i = first; i < threads.size(); i += step) {
            const std::size_t in_block = threads[i] % block_threads, in_grid = threads[i] / block_threads;
            threadIdx = dim3(in_block % block.x, in_block / block.x % block.y, in_block / block.x / block.y);
            blockIdx = dim3(in_grid % grid.x, in_grid / grid.x % grid.y, in_grid / grid.x / grid.y);
            run(data);
        }
    };
#ifdef __SANITIZE_THREAD__
    constexpr std::size_t team = 4;
    std::vector<std::thread> workers;
    for (std::size_t first = 0; first < team; ++first) workers.emplace_back(run_share, first, team);
    for (auto &worker : workers) worker.join();
#else
    run_share(0, 1);
#endif
}
} // namespace host_backend

// The sanitizers read their settings from these functions. They would report the order in which GNU Fortran's library
// takes its locks, and the arrays that a main program does not free.
extern "C" const char *__tsan_default_options() { return "detect_deadlocks=0"; }
extern "C" const char *__asan_default_options() { return "detect_leaks=0"; }
