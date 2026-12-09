#pragma once

// The runtime compiler of generated kernels, one for each GPU runtime of `gpu.h`: NVRTC
// (`nvrtc.cpp`) for CUDA and hipRTC (`hiprtc.cpp`) for ROCm; CMake builds the one of the bridge's
// runtime. Either compiles with no contraction of a product and a sum into a fused operation, with
// subnormals kept and with correctly rounded division, and gives the kernel the bundled header
// `torchlean_binary.cuh` (`binary.h`).
#include <string>

namespace torchlean __attribute__((visibility("hidden"))) {
namespace compiler {

// The machine code of the kernel `source`, a translation unit defining `torchlean_kernel`, for the
// device architecture `architecture` (`gpu::architecture`). A failed compilation throws, with the
// compiler's log.
std::string compile(const std::string& source, const std::string& architecture);

}  // namespace compiler
}  // namespace torchlean
