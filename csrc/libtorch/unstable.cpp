// The unstable boundary of the LibTorch bridge (see unstable.h). Each `at::Context` function used
// here is defined out of line in libtorch_cpu, so it binds by symbol name, and torch 2.13, 2.14 and
// 2.15 export each with the same signature. The caching allocator is reached through inline
// functions that call virtual functions of the exported
// `c10::cuda::CUDACachingAllocator::allocator`, which depends on the layout of its classes, so
// those calls run only on the releases checked, as do the calls of the pinned host allocator's
// virtual functions; the allocator's snapshot, which comes back in the headers' layout, runs only
// on the release of the headers. The replay functions at the end read `at::Tensor` and its storage
// through their inline accessors, which depend on the layout of `TensorImpl` and `StorageImpl`.
// Exceptions propagate unchanged, and the bridge's `io` reports them as Lean errors.
#include "unstable.h"

#include <ATen/Context.h>
#include <ATen/core/CachingHostAllocator.h>
#include <ATen/core/Tensor.h>
// A ROCm torch keeps the CUDA names, `c10::cuda` and `at::cuda`, in headers made from the CUDA
// ones, with HIP's types.
#if defined(TORCHLEAN_ROCM)
#include <ATen/hip/HIPContextLight.h>
#include <ATen/hip/MemPool.h>
#include <ATen/hip/PeerToPeerAccess.h>
#include <c10/hip/HIPAllocatorConfig.h>
#include <c10/hip/HIPCachingAllocator.h>
#include <c10/hip/HIPStream.h>
#else
#include <ATen/cuda/CUDAContextLight.h>
#include <ATen/cuda/MemPool.h>
#include <ATen/cuda/PeerToPeerAccess.h>
#include <c10/cuda/CUDAAllocatorConfig.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAStream.h>
#endif
#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <torch/headeronly/version.h>

#include <algorithm>
#include <cstddef>
#include <optional>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace torchlean __attribute__((visibility("hidden"))) {
namespace unstable {
namespace {

namespace allocator = c10::cuda::CUDACachingAllocator;

#if defined(TORCHLEAN_ROCM)
using device_stream = hipStream_t;
#else
using device_stream = cudaStream_t;
#endif

// The torch releases in which the four allocator functions called below have the vtable slots,
// and the `DeviceStats` fields read below the offsets, that the bridge is checked against. A
// runtime of another release fails the call.
void check_allocator_abi() {
  const std::uint64_t version = aoti_torch_abi_version();
  const std::uint64_t major = version >> 56, minor = (version >> 48) & 0xff;
  if (major != 2 || minor < 13 || minor > 15) {
    throw std::runtime_error(
        "LibTorch: the CUDA caching allocator interface is checked for torch 2.13 to 2.15, not " +
        std::to_string(major) + "." + std::to_string(minor));
  }
}

}  // namespace

void initialize(bool deterministic) {
  auto& context = at::globalContext();
  // Keep float32 input precision unless an application explicitly chooses TF32.
  context.setFloat32MatmulPrecision("highest");
  context.setAllowTF32CuBLAS(false);
  context.setAllowTF32CuDNN(false);
  context.setAllowFP16ReductionCuBLAS(false);
  context.setAllowBF16ReductionCuBLAS(false);
  context.setAllowFP16BF16ReductionMathSDP(false);
  context.setBenchmarkCuDNN(false);
  context.setDeterministicAlgorithms(deterministic, false);
  context.setDeterministicCuDNN(deterministic);
  // Deterministic mode would also fill every fresh allocation with NaN, one launch each. A fill
  // shows only in values read from storage never written, and the runtime writes what it reads:
  // ATen operations write the outputs they allocate; the one unwritten tensor given to ATen,
  // average-pool backward's input, is read only for its shape; and a generated kernel stores
  // every scalar of its output: one thread per scalar, or for a product the certificate its
  // source carries (`TorchLean.Kernel.Thread.Program.Owns`, `TorchLean.Kernel.Block.Program.Owns`),
  // under a launch whose extents `rgemm` checks (`run_kernel`).
  context.setDeterministicFillUninitializedMemory(false);
}

bool setting(std::uint32_t id) {
  auto& context = at::globalContext();
  switch (id) {
    case 0: return context.allowTF32CuBLAS();
    case 1: return context.allowTF32CuDNN();
    case 2: return context.deterministicAlgorithms() && !context.deterministicAlgorithmsWarnOnly();
    case 3: return context.benchmarkCuDNN();
    case 4: return context.userEnabledFlashSDP();
    case 5: return context.userEnabledMemEfficientSDP();
    case 6: return context.userEnabledMathSDP();
    case 7: return context.userEnabledCuDNNSDP();
    case 8: return context.userEnabledCuDNN();
    default: throw std::runtime_error("LibTorch: unknown runtime setting");
  }
}

void set_setting(std::uint32_t id, bool value) {
  auto& context = at::globalContext();
  switch (id) {
    case 0: context.setAllowTF32CuBLAS(value); break;
    case 1: context.setAllowTF32CuDNN(value); break;
    case 2:
      context.setDeterministicAlgorithms(value, false);
      context.setDeterministicCuDNN(value);
      if (value) context.setBenchmarkCuDNN(false);
      break;
    case 3:
      if (value && context.deterministicAlgorithms()) {
        throw std::runtime_error(
            "LibTorch: disable deterministic mode before enabling cuDNN benchmarking");
      }
      context.setBenchmarkCuDNN(value);
      break;
    case 4: context.setSDPUseFlash(value); break;
    case 5: context.setSDPUseMemEfficient(value); break;
    case 6: context.setSDPUseMath(value); break;
    case 7: context.setSDPUseCuDNN(value); break;
    case 8: context.setUserEnabledCuDNN(value); break;
    default: throw std::runtime_error("LibTorch: unknown runtime setting");
  }
}

bool deterministic() { return at::globalContext().deterministicAlgorithms(); }

device_stats allocator_stats(std::int32_t device) {
  check_allocator_abi();
  const auto stats = allocator::getDeviceStats(static_cast<c10::DeviceIndex>(device));
  constexpr auto all = static_cast<std::size_t>(c10::CachingAllocator::StatType::AGGREGATE);
  return {static_cast<std::uint64_t>(stats.allocated_bytes[all].current),
          static_cast<std::uint64_t>(stats.reserved_bytes[all].current),
          static_cast<std::uint64_t>(stats.allocated_bytes[all].peak),
          static_cast<std::uint64_t>(stats.reserved_bytes[all].peak)};
}

void empty_cache() {
  check_allocator_abi();
  allocator::emptyCache();
}

double memory_fraction(std::int32_t device) {
  check_allocator_abi();
  return allocator::getMemoryFraction(static_cast<c10::DeviceIndex>(device));
}

void set_memory_fraction(double fraction, std::int32_t device) {
  check_allocator_abi();
  allocator::setMemoryFraction(fraction, static_cast<c10::DeviceIndex>(device));
}

void reset_peak_stats(std::int32_t device) {
  check_allocator_abi();
  allocator::resetPeakStats(static_cast<c10::DeviceIndex>(device));
}

void record_stream(void* tensor, void* stream, std::int32_t device) {
  // A handle of the Stable ABI points at an `at::Tensor`
  // (torch's `tensor_handle_to_tensor_pointer`).
  const auto& value = *static_cast<const at::Tensor*>(tensor);
  value.record_stream(c10::cuda::getStreamFromExternal(static_cast<device_stream>(stream),
                                                       static_cast<c10::DeviceIndex>(device)));
}

void enable_peer_access(std::int32_t device, std::int32_t peer) {
  (void)at::cuda::get_p2p_access(static_cast<c10::DeviceIndex>(device),
                                 static_cast<c10::DeviceIndex>(peer));
}

tensor_identity identity(void* tensor) {
  const auto& value = *static_cast<const at::Tensor*>(tensor);
  const auto& storage = value.storage();
  return {value.unsafeGetTensorImpl(), storage.unsafeGetStorageImpl(), value.use_count(),
          storage.use_count(), value.is_neg() || value.is_conj()};
}

const char* graphs_unsupported() {
  check_allocator_abi();
  if (allocator::name() != "native") return "an allocator backend other than the native one";
  if (allocator::CUDAAllocatorConfig::graph_capture_record_stream_reuse())
    return "the allocator's graph_capture_record_stream_reuse option";
  return nullptr;
}

namespace {

c10::MempoolId_t pool_of(pool_id pool) { return {pool.first, pool.second}; }

}  // namespace

pool_id new_graph_pool() {
  const auto pool = at::cuda::MemPool::graph_pool_handle();
  return {pool.first, pool.second};
}

void begin_device_pool(std::int32_t device, pool_id pool, stream_filter filter) {
  check_allocator_abi();
  allocator::beginAllocateToPool(
      static_cast<c10::DeviceIndex>(device), pool_of(pool),
      [filter = std::move(filter)](device_stream stream) { return filter(stream); });
}

void end_device_pool(std::int32_t device, pool_id pool) {
  check_allocator_abi();
  allocator::endAllocateToPool(static_cast<c10::DeviceIndex>(device), pool_of(pool));
}

void release_device_pool(std::int32_t device, pool_id pool) {
  check_allocator_abi();
  allocator::releasePool(static_cast<c10::DeviceIndex>(device), pool_of(pool));
}

int device_pool_uses(std::int32_t device, pool_id pool) {
  check_allocator_abi();
  return allocator::getPoolUseCount(static_cast<c10::DeviceIndex>(device), pool_of(pool));
}

std::optional<std::size_t> held_bytes(std::int32_t device, pool_id pool, void* stream,
                                      const std::vector<const void*>& blocks) {
  const std::uint64_t version = aoti_torch_abi_version();
  if (version >> 56 != TORCH_VERSION_MAJOR || ((version >> 48) & 0xff) != TORCH_VERSION_MINOR)
    return std::nullopt;
  // The addresses held outside the pool: `blocks` and the workspaces of `stream`.
  std::vector<std::uintptr_t> held;
  for (const void* block : blocks) held.push_back(reinterpret_cast<std::uintptr_t>(block));
  for (auto* workspaces : {&at::cuda::cublas_handle_stream_to_workspace(),
                           &at::cuda::cublaslt_handle_stream_to_workspace()}) {
    std::shared_lock lock(workspaces->mutex);
    for (const auto& [key, workspace] : workspaces->map)
      if (std::get<1>(key) == stream && workspace.first.get())
        held.push_back(reinterpret_cast<std::uintptr_t>(workspace.first.get()));
  }
  std::sort(held.begin(), held.end());
  const auto id = pool_of(pool);
  std::size_t bytes = 0;
  for (const auto& segment : allocator::snapshot({0, 0}, false).segments) {
    if (segment.device != device) continue;
    const std::uintptr_t start = segment.address;
    const auto first = std::lower_bound(held.begin(), held.end(), start);
    if (segment.owner_private_pool_id == id ||
        (segment.stream == stream && first != held.end() && *first - start < segment.total_size))
      bytes += segment.total_size;
  }
  return bytes;
}

void mark_capture(std::int32_t device, bool capturing) {
  check_allocator_abi();
  if (capturing) allocator::markCaptureBegin(static_cast<c10::DeviceIndex>(device));
  else allocator::markCaptureEnd(static_cast<c10::DeviceIndex>(device));
}

void begin_host_pool(pool_id pool, stream_filter filter) {
  check_allocator_abi();
  at::getHostAllocator(at::kCUDA)->begin_allocate_to_pool(
      pool_of(pool), [filter = std::move(filter)](c10::Stream stream) {
        return filter(c10::cuda::CUDAStream(c10::cuda::CUDAStream::UNCHECKED, stream).stream());
      });
}

void end_host_pool(pool_id pool) {
  check_allocator_abi();
  at::getHostAllocator(at::kCUDA)->end_allocate_to_pool(pool_of(pool));
}

void release_host_pool(pool_id pool) {
  check_allocator_abi();
  at::getHostAllocator(at::kCUDA)->release_pool(pool_of(pool));
}

void prepare_blas_lt() {
  (void)at::cuda::getCurrentCUDABlasLtHandle();
  (void)at::cuda::getCUDABlasLtWorkspace();
}

void clear_blas_workspaces(void* stream) {
  at::cuda::clearCublasWorkspacesForStream(static_cast<device_stream>(stream));
}

}  // namespace unstable
}  // namespace torchlean
