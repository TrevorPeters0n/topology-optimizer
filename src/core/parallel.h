// Minimal data-parallel loop for the CPU-side per-variable loops (MMA).
// fn(begin, end, threadIndex) is called once per thread on a contiguous chunk;
// reductions are done by giving each thread its own accumulator and merging
// afterwards (chunks are contiguous and merged in order, so results do not
// depend on thread scheduling, only on the thread count).
#pragma once
#include <algorithm>
#include <thread>
#include <vector>

namespace topopt {

inline int parallelThreads(size_t n) {
    if (n < 50000) return 1; // not worth starting threads
    const unsigned hw = std::thread::hardware_concurrency();
    return int(std::clamp<unsigned>(hw, 1u, 16u));
}

template <class Fn>
void parallelFor(size_t n, int threads, Fn&& fn) {
    if (threads <= 1 || n == 0) { fn(size_t(0), n, 0); return; }
    std::vector<std::thread> pool;
    pool.reserve(threads - 1);
    const size_t chunk = (n + threads - 1) / threads;
    for (int t = 1; t < threads; ++t) {
        const size_t b = std::min(n, size_t(t) * chunk), e = std::min(n, b + chunk);
        pool.emplace_back([&fn, b, e, t] { fn(b, e, t); });
    }
    fn(size_t(0), std::min(n, chunk), 0);
    for (auto& th : pool) th.join();
}

} // namespace topopt
