// The unstable boundary of the LibTorch bridge: the only source compiled against torch's C++ API
// instead of the LibTorch Stable ABI. It holds what the Stable ABI cannot express, the process-wide
// backend settings of `at::globalContext()`, the statistics and controls of the CUDA caching
// allocator, and what CUDA-graph replays need of tensors' identities, the allocators' pools and
// cuBLAS's workspaces. No torch type crosses this interface. "Unstable Remainder" in
// docs/TRUST_BOUNDARIES.md lists each torch symbol it uses, with the reason.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace torchlean __attribute__((visibility("hidden"))) {
namespace unstable {

/// The bridge's initial backend policy: float32 matmuls and cuDNN convolutions at full precision
/// (no TF32), no reduced-precision reductions, no cuDNN benchmarking, and deterministic algorithms
/// and cuDNN exactly when `deterministic`, without the fill of fresh allocations that
/// deterministic mode otherwise adds.
void initialize(bool deterministic);

/// Runtime setting `id` of `TorchLean.LibTorch`'s controls (0 to 8) and its update. An unknown
/// `id` throws.
bool setting(std::uint32_t id);
void set_setting(std::uint32_t id, bool value);

/// Whether torch requires deterministic algorithms, as
/// `at::globalContext().deterministicAlgorithms()`.
bool deterministic();

/// The caching allocator's aggregate byte counts on CUDA device `device`.
struct device_stats {
  std::uint64_t allocated, reserved, peak_allocated, peak_reserved;
};

// The allocator calls below throw on a torch runtime other than 2.13, 2.14 and 2.15, the releases
// whose allocator interface the bridge is checked against.
device_stats allocator_stats(std::int32_t device);
void empty_cache();
double memory_fraction(std::int32_t device);
void set_memory_fraction(double fraction, std::int32_t device);
// Restarts the peak byte counts of CUDA device `device` from its current ones.
void reset_peak_stats(std::int32_t device);

/// `tensor.record_stream(stream)`: the allocator keeps the memory of `tensor`, a handle of the
/// Stable ABI on a CUDA tensor, until the work queued so far on `stream`, a `cudaStream_t` of CUDA
/// device `device`, the tensor's or another, is done, whichever stream the tensor was allocated on.
void record_stream(void* tensor, void* stream, std::int32_t device);

/// `at::cuda::get_p2p_access(device, peer)`, as ATen's copies between devices call it: where the
/// two CUDA devices allow it, `device` reaches the memory of `peer` directly from then on, and the
/// caching allocator maps the memory it gives `peer` for `device` too.
void enable_peer_access(std::int32_t device, std::int32_t peer);

// What CUDA-graph replays (`replay.h`) need beyond the Stable ABI: the identity of the tensor
// and storage behind a handle, the allocators' memory pools that a stream capture allocates from,
// and cuBLAS's per-stream workspaces. A tensor crosses as its handle of the Stable ABI, a stream as
// its `cudaStream_t`. The pool calls go through the allocators' virtual functions and throw on a
// torch runtime other than 2.13, 2.14 and 2.15, as the allocator calls above do.

/// The `TensorImpl` and `StorageImpl` behind a tensor handle, how many references each has
/// (`use_count`), and whether the tensor is a lazy negation or conjugation (`is_neg`, `is_conj`).
struct tensor_identity {
  const void* tensor;
  const void* storage;
  std::size_t tensor_uses, storage_uses;
  bool lazy;
};
tensor_identity identity(void* tensor);

/// Why CUDA graphs cannot be captured with this allocator (a backend other than the native one,
/// or its `graph_capture_record_stream_reuse` option), or null if they can.
const char* graphs_unsupported();

/// A `c10::MempoolId_t`.
struct pool_id {
  std::uint64_t first, second;
};
/// A new private pool for a graph's memory, as `at::cuda::MemPool::graph_pool_handle()`.
pool_id new_graph_pool();

/// Whether an allocation made while `stream` is current goes to the pool.
using stream_filter = std::function<bool(void* stream)>;

// The CUDA caching allocator of `device`: route the allocations `filter` accepts to `pool`, which
// takes a reference to the pool even when it then throws (`device_pool_uses` counts them), stop
// routing, give one reference back, and mark the device as capturing or not.
void begin_device_pool(std::int32_t device, pool_id pool, stream_filter filter);
void end_device_pool(std::int32_t device, pool_id pool);
void release_device_pool(std::int32_t device, pool_id pool);
int device_pool_uses(std::int32_t device, pool_id pool);
void mark_capture(std::int32_t device, bool capturing);
/// The bytes of the segments the CUDA caching allocator of `device` keeps for `pool`, and of those
/// outside it of `stream` that hold one of `blocks` or a workspace torch keeps for `stream`
/// (`at::cuda::cublas_handle_stream_to_workspace`, `cublaslt_handle_stream_to_workspace`), from
/// its snapshot; a segment of `stream` that holds neither, such as one of an earlier pool whose
/// values are still held, is not counted. The snapshot and the workspaces come back in the layout
/// of the release of torch the bridge is built against, so on a runtime of another release there
/// is none.
std::optional<std::size_t> held_bytes(std::int32_t device, pool_id pool, void* stream,
                                      const std::vector<const void*>& blocks);

// The same for the pinned host allocator of CUDA (`at::getHostAllocator(at::kCUDA)`).
void begin_host_pool(pool_id pool, stream_filter filter);
void end_host_pool(pool_id pool);
void release_host_pool(pool_id pool);

/// Makes cuBLASLt's handle and workspace for the current stream of the current device
/// (`at::cuda::getCurrentCUDABlasLtHandle`, `getCUDABlasLtWorkspace`), so that a capture on that
/// stream finds them made.
void prepare_blas_lt();
/// Frees the cuBLAS workspaces torch keeps for `stream` on the current device
/// (`at::cuda::clearCublasWorkspacesForStream`), before the stream is destroyed.
void clear_blas_workspaces(void* stream);

}  // namespace unstable
}  // namespace torchlean
