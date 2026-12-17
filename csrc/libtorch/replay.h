#pragma once

#include "torchlean_libtorch.h"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

// CUDA graph replay of regions of native calls.
//
// A region is the sequence of native calls that Lean code makes between `Replay.begin` and
// `Replay.finish` (`TorchLean.CUDA.LibTorch.Replay`). When the same code runs a region again and
// again, the replay records the calls once, captures them as CUDA graphs, and in later runs
// launches the graphs instead of issuing the calls one by one. The mechanism has six parts.
//
// Recording. The first time a region runs, every replayable export executes as usual and the
// replay appends an entry to its log: the export, its scalar arguments bit for bit, its other
// object arguments, for each buffer argument whether it is an earlier call's result or an outside
// buffer (one the region did not create), and the structure of its result.
//
// Capture. At the end of that run the replay executes the log once more under CUDA stream capture.
// Under capture, kernels are recorded into a graph instead of executed, so this run computes
// nothing. The log is split into segments, each captured as a graph of its own. A segment ends
// after max(64, ceil(calls / 16)) calls, where the device the calls run on changes, and at each
// island (below). Each device's segments are captured on a stream that the replay owns for that
// device (`Lane`), and the graphs read every outside buffer through a copy that the replay owns.
//
// Replay segments. Later runs of the region execute the same Lean code. Each replayable export
// compares its call with the next entry of the log and, when they agree, launches nothing and
// returns handles on the replay's tensors. Once all the calls of a segment have been matched, the
// outside buffers supplied so far are copied into the replay's copies and the segment's graph is
// launched, so the device executes one segment while the host matches the calls of the next.
// `Replay.finish` launches the last segment.
//
// Synchronization. Each graph launch, and each copy into the replay's tensors, is enqueued on
// torch's current stream of its device, so stream order places it after the work already queued
// there. A copy between devices (`copy_between_devices`) is ordered after the work queued on its
// source's device and before the later work of both devices. After the last
// launch the replay records an event on each device it uses, which marks the end of the region.
//
// Host-side operations. An island is a call that reads device data on the host or copies a buffer
// between devices. It cannot be part of a graph, so it ends a segment. A later run launches the
// segment before the island, runs the island as usual, copies its result buffers into the
// replay's tensors for them, and continues with the next segment. A guard is different: it is a
// host value that an export computes from device data, such as whether a product lost range. The
// replay returns the logged value and the graph checks on the device that the flag still has it;
// the end of the region reads these checks once, and on a miss the caller runs the region again
// eagerly (`replay::guard` in torchlean_libtorch.h).
//
// Divergence. When a call disagrees with the log (the device selected when it is made included),
// or anything else reaches the region (an export that is not replayable, a host read, a change of
// setting), the replay stops replaying. It computes the calls of the current segment so far
// eagerly from the log, with this run's inputs and the earlier segments' results, gives those
// values to the handles it has returned, and the region continues eagerly. Lean never reads a
// value the graphs have not computed.
//
// Buffer ownership. The replay owns the tensors the graphs write and the copies of the outside
// buffers they read, and the handles it returns are references to these tensors. Outside buffers
// must be plain: one contiguous run at the start of a storage of exactly its size, with no lazy
// negation or conjugation, and no two outside buffers of a region may share a storage. The
// graph's inputs then have the same properties as the eager calls' inputs, so the graph launches
// the same kernels with the same arguments. How a value's memory is reused inside the graphs, and
// when a handle that is still alive forces eager execution, is described in `replay_log.h`
// (`Value`, `Recording::baseline`).
//
// The conditions an export must meet to be marked replayable, the macros that mark it and the
// functions they call are in torchlean_libtorch.h, which the library exports, so that another
// library's native exports can be marked the same way as the bridge's own.
namespace torchlean __attribute__((visibility("hidden"))) {

// The runtime settings a region's kernels depend on, by their ids
// (`torchlean_libtorch_get_setting`).
using Settings = std::array<uint32_t, 12>;
Settings settings();
// The number of changes to the settings so far.
uint64_t settings_generation();
// Whether `object` is a buffer handle.
bool is_buffer(b_lean_obj_arg object);
// Release a handle's reference to its storage, as a release does, without notifying its region.
void drop(torchlean_cuda_buffer* buffer);
// Drop a handle's storage but keep its size, so that reading it fails as reading a released
// buffer does, rather than showing an empty one.
void poison(torchlean_cuda_buffer* buffer);
// A new handle on `value`, encoded with `format` and `width` when `format` is set.
lean_obj_res box_as(Tensor value, lean_object* format, size_t width);
// The host arrays an upload reads: a `FloatArray`, a Lean `Array` of naturals below 2^63 or
// Booleans (boxed scalars), or a Lean `Array` of boxed binary32 values.
enum class HostKind : uint8_t { floats, naturals, binary32 };
// The values of the host array `object` of `kind` in `dtype`, written into the pinned host tensor
// `into` that an upload copies to the device.
void stage(b_lean_obj_arg object, ScalarType dtype, Tensor& into, HostKind kind);
// The entries of a Lean `Array` of naturals below 2^63 or Booleans (boxed scalars).
std::vector<int64_t> naturals(b_lean_obj_arg object);
// A new device vector of `dtype` on the operation's device with the entries of the Lean `Array`
// `object` of naturals or Booleans. It is a host upload a replay stages as it stages an upload of a
// `FloatArray` (`replay::staging`; again only for another array, `exact_staging`), so a call that
// uploads index vectors this way reads no index on the host and can be replayable.
Tensor upload_naturals(b_lean_obj_arg object, ScalarType dtype);
// `upload_naturals` through the device cache of constants (`Buffer.ofConstantIO`): for an index
// vector that depends on shapes alone, such as the offsets of a gather's other axes, which the same
// or an equal array asks for at every call. Inside a replay region it is `upload_naturals`.
Tensor cached_naturals(b_lean_obj_arg object, ScalarType dtype);

// Scoped device selection: selects CUDA device `index` for the calling thread, as
// `LibTorch.withDevice` does, and restores the previous selection on destruction (`controls.cpp`).
// A replay uses it to rerun a logged call with the device that was selected when it was recorded.
class WithDevice {
 public:
  explicit WithDevice(std::int32_t index);
  ~WithDevice();
  WithDevice(const WithDevice&) = delete;
  WithDevice& operator=(const WithDevice&) = delete;

 private:
  int previous_;
};

}  // namespace torchlean

namespace torchlean __attribute__((visibility("hidden"))) {
namespace replay {

// While the region is capturing, the pinned host tensor from which the upload of `count` values of
// `dtype` from `object` copies; each replay fills it. While the region is recording, the upload is
// noted on the current call and null is returned, as it is outside a region.
Tensor* staging(b_lean_obj_arg object, ScalarType dtype, size_t count, HostKind kind);

// While the region is capturing, the recording's pinned host tensor of `count` values of `dtype`
// that a call stages itself and copies to the device, such as an index vector computed from its
// arguments' shapes; it is kept with the graphs. While the region is recording, the vector is noted
// on the current call. In every case but capture, null is returned and the call allocates its own.
Tensor* pinned(ScalarType dtype, size_t count);

// `buffer` is being released or finalized while it belongs to a region: the region stops tracking
// it.
void forget(torchlean_cuda_buffer* buffer);

// During a capture, keep `resource`, such as the module of a launched kernel, alive as long as the
// graphs being captured on this thread; outside a capture, do nothing.
void retain(std::shared_ptr<void> resource);

}  // namespace replay
}  // namespace torchlean
