// Start-up GPU check (gpu::gpuProblem, device.h): the message a user sees when the program
// cannot use the graphics card. Criteria fixed before the first run:
//  1. On a supported GPU the check passes (empty message) and the build lists the compute
//     capabilities it has kernels for, including this GPU's major version.
//  2. With a test kernel built only for compute capability 7.5, a GPU of another major version
//     cannot run it: the check reports "no GPU code", names the card and the built list.
//     Skipped on a 7.x GPU (it can run the kernel).
// The no-GPU case (CUDA_VISIBLE_DEVICES=-1) is checked through the CLI, since CUDA reads the
// variable once per process; see docs/BUILDING.md.
#include "check.h"
#include "gpu/device.h"
#include "gpu/kernels.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <string>

int probeLaunch75();

int main() {
    using namespace topopt;
    const std::string ok = gpu::gpuProblem();
    std::printf("gpuProblem(): '%s'\nbuilt for: %s\n", ok.c_str(), gpu::builtArchitectures().c_str());
    tt::checkTrue(ok.empty(), "1. this GPU passes the check");
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    const std::string major = std::to_string(prop.major) + ".";
    const std::string built = gpu::builtArchitectures();
    tt::checkTrue(!built.empty() && (built.find(major) != std::string::npos), "1. built list contains this GPU's major version");

    if (prop.major == 7) {
        std::printf("2. skipped: compute capability 7.x can run the 7.5 kernel\n");
    } else {
        const std::string msg = gpu::gpuProblemWith(probeLaunch75);
        std::printf("2. message: %s\n", msg.c_str());
        tt::checkTrue(msg.find("no GPU code") != std::string::npos, "2. reports missing GPU code");
        tt::checkTrue(msg.find(prop.name) != std::string::npos, "2. names the card");
        tt::checkTrue(msg.find(built) != std::string::npos, "2. lists the built capabilities");
        // The failed launch must not break later GPU work.
        tt::checkTrue(gpu::gpuProblemWith(gpu::probeKernelLaunch).empty(), "2. the real kernel still runs afterwards");
    }
    return tt::finish("test_gpu_check");
}
