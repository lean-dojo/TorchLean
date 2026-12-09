// NVRTC, the runtime compiler of generated kernels for CUDA (`compiler.h`). It compiles for the
// device's own architecture, so the driver loads machine code and never translates PTX, which a
// driver older than the NVRTC of the torch runtime cannot read.
#include "compiler.h"
#include "binary.h"
#include "torchlean_libtorch.h"

#include <dlfcn.h>
#include <nvrtc.h>

#include <mutex>
#include <string>

namespace torchlean::compiler {
namespace {

void check_nvrtc(nvrtcResult result) {
  TORCHLEAN_CHECK(result == NVRTC_SUCCESS, "kernel NVRTC: ", nvrtcGetErrorString(result));
}

// NVRTC opens its builtins library by name when it first compiles. The CUDA wheels keep that
// library beside libnvrtc, which has no runpath of its own, so in a process whose loader path does
// not name that directory the compile fails with NVRTC_ERROR_BUILTIN_OPERATION_FAILURE. Loading the
// builtins of the same version from the directory of the libnvrtc this library is linked against
// makes the name resolve to the loaded copy. If that fails, NVRTC's own search runs and reports it.
void load_nvrtc_builtins() {
  static std::once_flag once;
  std::call_once(once, [] {
    int major = 0;
    int minor = 0;
    if (nvrtcVersion(&major, &minor) != NVRTC_SUCCESS) return;
    Dl_info info{};
    if (dladdr(reinterpret_cast<void*>(&nvrtcVersion), &info) == 0 || !info.dli_fname) return;
    std::string path = info.dli_fname;
    const auto slash = path.rfind('/');
    if (slash == std::string::npos) return;
    path.resize(slash + 1);
    path += "libnvrtc-builtins.so." + std::to_string(major) + "." + std::to_string(minor);
    dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
  });
}

}  // namespace

std::string compile(const std::string& source, const std::string& architecture) {
  load_nvrtc_builtins();
  nvrtcProgram program = nullptr;
  const char* headers[] = {torchlean::binary_cuda};
  const char* header_names[] = {"torchlean_binary.cuh"};
  check_nvrtc(nvrtcCreateProgram(&program, source.c_str(), "torchlean_kernel.cu", 1, headers,
                                 header_names));
  struct ProgramGuard {
    nvrtcProgram* program;
    ~ProgramGuard() { nvrtcDestroyProgram(program); }
  } program_guard{&program};
  const std::string target = "--gpu-architecture=" + architecture;
  const char* options[] = {target.c_str(), "--std=c++17", "--fmad=false",
                          "--ftz=false", "--prec-div=true", "--prec-sqrt=true"};
  const auto status = nvrtcCompileProgram(program, 6, options);
  size_t log_size = 0;
  check_nvrtc(nvrtcGetProgramLogSize(program, &log_size));
  std::string log(log_size, '\0');
  if (log_size) check_nvrtc(nvrtcGetProgramLog(program, log.data()));
  TORCHLEAN_CHECK(status == NVRTC_SUCCESS, "kernel NVRTC compilation failed: ",
                  nvrtcGetErrorString(status), "\n", log);
  size_t cubin_size = 0;
  check_nvrtc(nvrtcGetCUBINSize(program, &cubin_size));
  std::string cubin(cubin_size, '\0');
  check_nvrtc(nvrtcGetCUBIN(program, cubin.data()));
  return cubin;
}

}  // namespace torchlean::compiler
