// Test kernel for test_gpu_check, compiled only for compute capability 7.5 (see CMakeLists.txt).
#include <cuda_runtime.h>

namespace {
__global__ void kProbe75(int* out) { if (out) *out = 1; }
} // namespace

int probeLaunch75() {
    kProbe75<<<1, 1>>>(nullptr);
    cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    return static_cast<int>(e);
}
