// hipRTC, the runtime compiler of generated kernels for ROCm (`compiler.h`). It compiles for the
// device's full target name (`gfx950:sramecc+:xnack-`), so the code object loads on that device
// without a fallback. NVRTC's `--fmad=false` is clang's `-ffp-contract=off` here: HIP's
// `__fadd_rn` and `__fmul_rn` are plain operators, and without the option a product feeding a sum
// becomes one `v_fma_f32`. Subnormals and correctly rounded division and `sqrtf` are HIP's
// defaults, and the options state them anyway. HIP's `__fsqrt_rn` is the bare `v_sqrt_f32` (1 ulp)
// even so: a kernel that takes a float32 square root uses `sqrtf`, which NVRTC's `--prec-sqrt=true`
// rounds correctly too. The generated kernels take none.
#include "compiler.h"
#include "binary.h"
#include "torchlean_libtorch.h"

#include <hip/hiprtc.h>

#include <string>

namespace torchlean::compiler {
namespace {

void check_hiprtc(hiprtcResult result) {
  TORCHLEAN_CHECK(result == HIPRTC_SUCCESS, "kernel hipRTC: ", hiprtcGetErrorString(result));
}

}  // namespace

std::string compile(const std::string& source, const std::string& architecture) {
  hiprtcProgram program = nullptr;
  const char* headers[] = {torchlean::binary_cuda};
  const char* header_names[] = {"torchlean_binary.cuh"};
  check_hiprtc(hiprtcCreateProgram(&program, source.c_str(), "torchlean_kernel.hip", 1, headers,
                                   header_names));
  struct ProgramGuard {
    hiprtcProgram* program;
    ~ProgramGuard() { hiprtcDestroyProgram(program); }
  } program_guard{&program};
  const std::string target = "--offload-arch=" + architecture;
  const char* options[] = {target.c_str(), "-std=c++17", "-ffp-contract=off",
                          "-fno-gpu-flush-denormals-to-zero",
                          "-fhip-fp32-correctly-rounded-divide-sqrt"};
  const auto status = hiprtcCompileProgram(program, 5, options);
  size_t log_size = 0;
  check_hiprtc(hiprtcGetProgramLogSize(program, &log_size));
  std::string log(log_size, '\0');
  if (log_size) check_hiprtc(hiprtcGetProgramLog(program, log.data()));
  TORCHLEAN_CHECK(status == HIPRTC_SUCCESS, "kernel hipRTC compilation failed: ",
                  hiprtcGetErrorString(status), "\n", log);
  size_t code_size = 0;
  check_hiprtc(hiprtcGetCodeSize(program, &code_size));
  std::string code(code_size, '\0');
  check_hiprtc(hiprtcGetCode(program, code.data()));
  return code;
}

}  // namespace torchlean::compiler
