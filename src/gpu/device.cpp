#include "device.h"
#include "kernels.h"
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

std::string builtArchitectures() {
#ifdef TOPOPT_CUDA_ARCH_LIST
    const std::string list = TOPOPT_CUDA_ARCH_LIST; // e.g. "75-real,86-real,120"
#else
    const std::string list;
#endif
    std::string out, num;
    auto flush = [&] {
        if (num.size() >= 2) out += (out.empty() ? "" : ", ") + num.substr(0, num.size() - 1) + "." + num.back();
        num.clear();
    };
    bool skip = false; // skip the "-real" / "-virtual" suffix
    for (char c : list) {
        if (c == ';' || c == ',') { flush(); skip = false; }
        else if (c == '-') skip = true;
        else if (!skip && c >= '0' && c <= '9') num += c;
    }
    flush();
    return out;
}

std::string gpuProblemWith(int (*probeLaunch)()) {
    auto ver = [](int v) { return std::to_string(v / 1000) + "." + std::to_string(v % 1000 / 10); };
    int runtimeVer = 0, driverVer = 0, count = 0;
    cudaRuntimeGetVersion(&runtimeVer);
    cudaDriverGetVersion(&driverVer); // 0 when no NVIDIA driver is installed
    const cudaError_t e = cudaGetDeviceCount(&count);
    const std::string need = "Topology Optimizer needs an NVIDIA graphics card (GeForce RTX 20 series or newer) with a current driver.";
    if (driverVer == 0) return "No NVIDIA graphics driver found. " + need;
    // Minor-version compatibility: any driver of the same CUDA major version runs this runtime.
    if (e == cudaErrorInsufficientDriver || driverVer / 1000 < runtimeVer / 1000)
        return "The NVIDIA driver is too old: it supports CUDA " + ver(driverVer) + ", this program needs CUDA " +
               std::to_string(runtimeVer / 1000) + ".0 or newer. Update the driver (NVIDIA app, or nvidia.com/drivers) and start the program again.";
    if (e == cudaErrorNoDevice || (e == cudaSuccess && count == 0))
        return "No NVIDIA graphics card found (driver for CUDA " + ver(driverVer) + " is installed; is CUDA_VISIBLE_DEVICES set?). " + need;
    if (e != cudaSuccess) return std::string("The NVIDIA graphics card could not be used: ") + cudaGetErrorString(e);
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess)
        return "The NVIDIA graphics card could not be queried.";
    const cudaError_t k = static_cast<cudaError_t>(probeLaunch());
    const std::string card = std::string(prop.name) + " (compute capability " + std::to_string(prop.major) + "." + std::to_string(prop.minor) + ")";
    if (k == cudaErrorNoKernelImageForDevice || k == cudaErrorInvalidDeviceFunction || k == cudaErrorUnsupportedPtxVersion)
        return "This build of Topology Optimizer has no GPU code for the " + card + ". It was built for compute capability " +
               builtArchitectures() + ". Build it from source for this card (docs/BUILDING.md, TOPOPT_CUDA_ARCH).";
    if (k != cudaSuccess) return "A test calculation on the " + card + " failed: " + cudaGetErrorString(k);
    return {};
}

std::string gpuProblem() {
    static const std::string problem = gpuProblemWith(probeKernelLaunch);
    return problem;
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
