// RAII device buffers with a global byte counter (for the per-run VRAM report).
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace topopt::gpu {

size_t deviceBytesAllocated();   // bytes currently held by DeviceBuffers
size_t deviceBytesPeak();
void deviceMemInfo(size_t& freeBytes, size_t& totalBytes); // cudaMemGetInfo
const char* deviceName();

// Empty when an NVIDIA GPU is present and can run this build's kernels. Otherwise a message for
// the user: what is wrong (no NVIDIA driver or GPU, driver too old, GPU generation this build has
// no kernels for) and what to do. Checked once, then cached; call it before any other GPU use.
std::string gpuProblem();
// The same check with a given test-kernel launch (returns a cudaError_t); tests pass a kernel
// built for another architecture.
std::string gpuProblemWith(int (*probeLaunch)());
// Compute capabilities this build has kernels for, e.g. "7.5, 8.6, 12.0".
std::string builtArchitectures();

void* deviceAlloc(size_t bytes);
void deviceFree(void* p, size_t bytes);
void deviceUpload(void* dst, const void* src, size_t bytes);
void deviceDownload(void* dst, const void* src, size_t bytes);
void deviceCopy(void* dst, const void* src, size_t bytes);

template <class T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t n) { resize(n); }
    ~DeviceBuffer() { release(); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& o) noexcept : p_(o.p_), n_(o.n_) { o.p_ = nullptr; o.n_ = 0; }
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
        if (this != &o) { release(); p_ = o.p_; n_ = o.n_; o.p_ = nullptr; o.n_ = 0; }
        return *this;
    }
    void resize(size_t n) {
        if (n == n_) return;
        release();
        if (n) p_ = static_cast<T*>(deviceAlloc(n * sizeof(T)));
        n_ = n;
    }
    void release() { if (p_) deviceFree(p_, n_ * sizeof(T)); p_ = nullptr; n_ = 0; }
    T* data() { return p_; }
    const T* data() const { return p_; }
    size_t size() const { return n_; }
    void upload(const T* host) { deviceUpload(p_, host, n_ * sizeof(T)); }
    void upload(const std::vector<T>& host) { deviceUpload(p_, host.data(), n_ * sizeof(T)); }
    void download(T* host) const { deviceDownload(host, p_, n_ * sizeof(T)); }
    std::vector<T> download() const { std::vector<T> v(n_); download(v.data()); return v; }
private:
    T* p_ = nullptr;
    size_t n_ = 0;
};

} // namespace topopt::gpu
