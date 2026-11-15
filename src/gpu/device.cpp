#include "device.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <string>

namespace topopt::gpu {

namespace {
std::atomic<size_t> gBytes{0}, gPeak{0};
void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(e));
}
} // namespace

size_t deviceBytesAllocated() { return gBytes; }
size_t deviceBytesPeak() { return gPeak; }
void deviceMemInfo(size_t& freeBytes, size_t& totalBytes) { check(cudaMemGetInfo(&freeBytes, &totalBytes), "cudaMemGetInfo"); }
const char* deviceName() {
    static cudaDeviceProp prop;
    static bool init = false;
    if (!init) { int dev = 0; check(cudaGetDevice(&dev), "cudaGetDevice"); check(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties"); init = true; }
    return prop.name;
}

void* deviceAlloc(size_t bytes) {
    void* p = nullptr;
    check(cudaMalloc(&p, bytes), "cudaMalloc");
    const size_t now = (gBytes += bytes);
    size_t peak = gPeak.load();
    while (now > peak && !gPeak.compare_exchange_weak(peak, now)) {}
    return p;
}
void deviceFree(void* p, size_t bytes) { cudaFree(p); gBytes -= bytes; }
void deviceUpload(void* dst, const void* src, size_t bytes) { check(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), "upload"); }
void deviceDownload(void* dst, const void* src, size_t bytes) { check(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost), "download"); }
void deviceCopy(void* dst, const void* src, size_t bytes) { check(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice), "copy"); }

} // namespace topopt::gpu
