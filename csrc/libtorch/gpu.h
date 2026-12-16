#pragma once

// The GPU runtime under the bridge's own device calls: the CUDA driver API, or the HIP runtime when
// the bridge is built for ROCm (`TORCHLEAN_ROCM`, set by `-Krocm=true`). The callers are the
// launcher of generated kernels and the copies between devices (`kernels.cpp`), the replay's
// streams, graphs and events (`replay_log.h`) and the profiler's timed events (`controls.cpp`);
// torch's own work goes through torch. Each name is one call of each runtime with the same
// arguments and meaning, and the comments say where the two differ. Runtime compilation is
// `compiler.h`.
#if defined(TORCHLEAN_ROCM)
#include <hip/hip_runtime_api.h>
#include <hip/hip_version.h>
#else
#include <cuda.h>
#include <dlfcn.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

namespace torchlean __attribute__((visibility("hidden"))) {
namespace gpu {

// The identity of a device as its runtime reports it (`identify`): its name, its architecture
// (`architecture`), its compute capability `10 * major + minor`, its multiprocessor count, its
// core and memory clocks in kHz, its memory bus width in bits, its total memory in bytes, and the
// release `1000 * major + 10 * minor` of the CUDA driver or of the HIP runtime (`13000` for 13.0).
struct identity {
  std::string name;
  std::string architecture;
  std::uint64_t capability = 0;
  std::uint64_t multiprocessors = 0;
  std::uint64_t clock_khz = 0;
  std::uint64_t memory_clock_khz = 0;
  std::uint64_t memory_bus_bits = 0;
  std::uint64_t total_bytes = 0;
  std::uint64_t release = 0;
};

#if defined(TORCHLEAN_ROCM)

using status = hipError_t;
inline constexpr status ok = hipSuccess;
// HIP has no context to retain: a thread's calls, torch's among them, go to its current device, so
// a device's index stands for its context.
using context = int;
using module = hipModule_t;
using function = hipFunction_t;
using stream = hipStream_t;
using event = hipEvent_t;
using graph = hipGraph_t;
using graph_exec = hipGraphExec_t;
using address = hipDeviceptr_t;
using capture_status = hipStreamCaptureStatus;
inline constexpr capture_status not_capturing = hipStreamCaptureStatusNone;
inline constexpr capture_status capturing = hipStreamCaptureStatusActive;
// The runtime's name in messages, and its device API's.
inline constexpr char platform[] = "HIP";
inline constexpr char driver[] = "HIP runtime";
// The resolution of an event timer's elapsed time, in nanoseconds: HIP documents about one
// microsecond for `hipEventElapsedTime`.
inline constexpr std::uint64_t timer_resolution_ns = 1000;
// The release of the runtime's headers the bridge is built with.
inline constexpr int release_major = HIP_VERSION_MAJOR;
inline constexpr int release_minor = HIP_VERSION_MINOR;

inline const char* message(status error) { return hipGetErrorString(error); }
inline status count(int* devices) {
  const auto result = hipInit(0);
  return result != hipSuccess ? result : hipGetDeviceCount(devices);
}
inline status retain(context* result, std::int32_t index) {
  if (const auto initialized = hipInit(0); initialized != hipSuccess) return initialized;
  *result = index;
  return hipSuccess;
}
inline status set_current(context device) { return hipSetDevice(device); }
inline status capability(int* major, int* minor, std::int32_t index) {
  if (const auto result = hipDeviceGetAttribute(major, hipDeviceAttributeComputeCapabilityMajor,
                                                index);
      result != hipSuccess)
    return result;
  return hipDeviceGetAttribute(minor, hipDeviceAttributeComputeCapabilityMinor, index);
}
// The architecture hipRTC compiles for: the device's full target name, with its features, such as
// `gfx950:sramecc+:xnack-`.
inline status architecture(std::string* result, std::int32_t index) {
  hipDeviceProp_t properties{};
  if (const auto read = hipGetDeviceProperties(&properties, index); read != hipSuccess) return read;
  *result = properties.gcnArchName;
  return hipSuccess;
}
// The identity of device `index`, every field from one read of the device's properties, so a
// record never combines two devices. The read takes the device by index and selects none. The
// release is the HIP runtime's, which HIP encodes as `10000000 * major + 100000 * minor + patch`.
inline status identify(identity* result, std::int32_t index) {
  if (const auto initialized = hipInit(0); initialized != hipSuccess) return initialized;
  hipDeviceProp_t properties{};
  if (const auto read = hipGetDeviceProperties(&properties, index); read != hipSuccess) return read;
  int release = 0;
  if (const auto read = hipRuntimeGetVersion(&release); read != hipSuccess) return read;
  result->name = properties.name;
  result->architecture = properties.gcnArchName;
  result->capability = static_cast<std::uint64_t>(10 * properties.major + properties.minor);
  result->multiprocessors = static_cast<std::uint64_t>(properties.multiProcessorCount);
  result->clock_khz = static_cast<std::uint64_t>(properties.clockRate);
  result->memory_clock_khz = static_cast<std::uint64_t>(properties.memoryClockRate);
  result->memory_bus_bits = static_cast<std::uint64_t>(properties.memoryBusWidth);
  result->total_bytes = properties.totalGlobalMem;
  result->release =
      static_cast<std::uint64_t>(1000 * (release / 10000000) + 10 * (release / 100000 % 100));
  return hipSuccess;
}
// The largest grid extent of device `index` along x, in blocks.
inline status grid_dimension(std::uint64_t* blocks, std::int32_t index) {
  int extent = 0;
  const auto result = hipDeviceGetAttribute(&extent, hipDeviceAttributeMaxGridDimX, index);
  *blocks = static_cast<std::uint64_t>(extent);
  return result;
}
// The most blocks of `threads` threads a launch may have on a device whose grid dimension is
// `dimension`: HIP counts a launch's threads in 32 bits.
inline std::uint64_t grid_extent(std::uint64_t dimension, std::uint64_t threads) {
  return std::min<std::uint64_t>(dimension, UINT32_MAX / threads);
}
inline status synchronize() { return hipDeviceSynchronize(); }
inline status memory(std::size_t* free, std::size_t* total) { return hipMemGetInfo(free, total); }
// Unloads `loaded` once the work of device `device` is done; the calling thread's device stays.
// Not during a stream capture on the calling thread or on `device`, as CUDA's `unload` below.
inline void unload(context device, module loaded) {
  int previous = 0;
  if (hipGetDevice(&previous) != hipSuccess || hipSetDevice(device) != hipSuccess) return;
  (void)hipDeviceSynchronize();
  (void)hipModuleUnload(loaded);
  (void)hipSetDevice(previous);
}
inline status load(module* result, const void* image) { return hipModuleLoadData(result, image); }
inline status find(function* result, module loaded, const char* name) {
  return hipModuleGetFunction(result, loaded, name);
}
inline status block_limit(int* threads, function kernel) {
  return hipFuncGetAttribute(threads, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, kernel);
}
inline status launch(function kernel, unsigned blocks, unsigned threads, stream queue,
                     void** arguments) {
  return hipModuleLaunchKernel(kernel, blocks, 1, 1, threads, 1, 1, 0, queue, arguments, nullptr);
}
inline status copy_from_host(address target, const void* source, std::size_t bytes, stream queue) {
  return hipMemcpyHtoDAsync(target, source, bytes, queue);
}
inline status copy(address target, address source, std::size_t bytes, stream queue) {
  return hipMemcpyDtoDAsync(target, source, bytes, queue);
}
// A copy on `queue`, a stream of the device of `target_device`, from memory of the device of
// `source_device` to memory of the device of `target_device`, without staging through the host
// where the target has direct access to the source's memory.
inline status copy_peer(address target, context target_device, address source,
                        context source_device, std::size_t bytes, stream queue) {
  return hipMemcpyPeerAsync(target, target_device, source, source_device, bytes, queue);
}
inline status fill(address target, unsigned char value, std::size_t bytes, stream queue) {
  return hipMemsetD8Async(target, value, bytes, queue);
}
inline status stream_synchronize(stream queue) { return hipStreamSynchronize(queue); }
inline status create(stream* result) {
  return hipStreamCreateWithFlags(result, hipStreamNonBlocking);
}
inline status destroy(stream queue) { return hipStreamDestroy(queue); }
inline status begin_capture(stream queue) {
  return hipStreamBeginCapture(queue, hipStreamCaptureModeThreadLocal);
}
inline status end_capture(stream queue, graph* result) {
  return hipStreamEndCapture(queue, result);
}
inline status capture_info(stream queue, capture_status* state, std::uint64_t* id) {
  unsigned long long value = 0;
  const auto result = hipStreamGetCaptureInfo(queue, state, &value);
  *id = value;
  return result;
}
inline status is_capturing(stream queue, capture_status* state) {
  return hipStreamIsCapturing(queue, state);
}
inline status nodes(graph captured, std::size_t* count) {
  return hipGraphGetNodes(captured, nullptr, count);
}
inline status instantiate(graph_exec* result, graph captured) {
  return hipGraphInstantiateWithFlags(
      result, captured,
      // HIP 7.2 accepts each of these flags alone but rejects the pair with hipErrorInvalidValue
      // (checked on an MI355X); node priority is only a scheduling hint, so keep the auto-free.
      hipGraphInstantiateFlagAutoFreeOnLaunch);
}
inline status destroy(graph captured) { return hipGraphDestroy(captured); }
inline status destroy(graph_exec exec) { return hipGraphExecDestroy(exec); }
inline status launch(graph_exec exec, stream queue) { return hipGraphLaunch(exec, queue); }
inline status create(event* result) {
  return hipEventCreateWithFlags(result, hipEventDisableTiming);
}
// A timed event, which the profiler's marks record (`controls.cpp`); `create` makes the untimed
// events of the replays, which cost less to record.
inline status create_timed(event* result) {
  return hipEventCreateWithFlags(result, hipEventDefault);
}
// The milliseconds from `from` to `to`, two complete timed events of one device.
inline status elapsed(float* ms, event from, event to) { return hipEventElapsedTime(ms, from, to); }
inline status destroy(event done) { return hipEventDestroy(done); }
inline status record(event done, stream queue) { return hipEventRecord(done, queue); }
// The work queued on `queue` after this call waits for the work `done` was last recorded after,
// on any device.
inline status wait(stream queue, event done) { return hipStreamWaitEvent(queue, done, 0); }
inline status event_synchronize(event done) { return hipEventSynchronize(done); }

// Errors of an operation that a stream capture does not allow, or of memory for the graph.
inline bool capture_error(status error) {
  switch (error) {
    case hipErrorStreamCaptureUnsupported:
    case hipErrorStreamCaptureInvalidated:
    case hipErrorStreamCaptureMerge:
    case hipErrorStreamCaptureUnmatched:
    case hipErrorStreamCaptureUnjoined:
    case hipErrorStreamCaptureIsolation:
    case hipErrorStreamCaptureImplicit:
    case hipErrorStreamCaptureWrongThread:
    case hipErrorCapturedEvent:
    case hipErrorOutOfMemory:
      return true;
    default:
      return false;
  }
}

// The last error of the runtime on this thread, which reading clears. The bridge calls the HIP
// runtime that torch runs on, so the error torch's calls left is this one.
inline status take_runtime_error() { return hipGetLastError(); }

#else

using status = CUresult;
inline constexpr status ok = CUDA_SUCCESS;
using context = CUcontext;
using module = CUmodule;
using function = CUfunction;
using stream = CUstream;
using event = CUevent;
using graph = CUgraph;
using graph_exec = CUgraphExec;
using address = CUdeviceptr;
using capture_status = CUstreamCaptureStatus;
inline constexpr capture_status not_capturing = CU_STREAM_CAPTURE_STATUS_NONE;
inline constexpr capture_status capturing = CU_STREAM_CAPTURE_STATUS_ACTIVE;
inline constexpr char platform[] = "CUDA";
inline constexpr char driver[] = "CUDA driver";
// The resolution of an event timer's elapsed time, in nanoseconds: CUDA documents about 0.5
// microseconds for `cuEventElapsedTime`.
inline constexpr std::uint64_t timer_resolution_ns = 500;
inline constexpr int release_major = CUDA_VERSION / 1000;
inline constexpr int release_minor = CUDA_VERSION % 1000 / 10;

inline const char* message(status error) {
  const char* text = nullptr;
  cuGetErrorString(error, &text);
  return text;
}
// `cuInit`, until a call succeeds. The driver then stays initialized for the life of the process,
// and each later `cuInit` would only take the driver's lock again: `count` and `device` run for
// every device selection (`device_count`) and the first launch of a generated kernel on each
// device (`grid_dimension`).
inline status initialize() {
  static std::atomic<bool> initialized{false};
  if (initialized.load(std::memory_order_acquire)) return CUDA_SUCCESS;
  const auto result = cuInit(0);
  if (result == CUDA_SUCCESS) initialized.store(true, std::memory_order_release);
  return result;
}
inline status count(int* devices) {
  const auto result = initialize();
  return result != CUDA_SUCCESS ? result : cuDeviceGetCount(devices);
}
// The driver handle of CUDA device `index`, with the driver initialized.
inline status device(CUdevice* result, std::int32_t index) {
  const auto initialized = initialize();
  return initialized != CUDA_SUCCESS ? initialized : cuDeviceGet(result, index);
}
// Retains the primary context of device `index`, the context of torch's CUDA work on it.
inline status retain(context* result, std::int32_t index) {
  CUdevice handle = 0;
  const auto found = device(&handle, index);
  return found != CUDA_SUCCESS ? found : cuDevicePrimaryCtxRetain(result, handle);
}
inline status set_current(context current) { return cuCtxSetCurrent(current); }
inline status attribute(int* value, CUdevice_attribute which, std::int32_t index) {
  CUdevice handle = 0;
  const auto found = device(&handle, index);
  return found != CUDA_SUCCESS ? found : cuDeviceGetAttribute(value, which, handle);
}
inline status capability(int* major, int* minor, std::int32_t index) {
  if (const auto result = attribute(major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, index);
      result != CUDA_SUCCESS)
    return result;
  return attribute(minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, index);
}
// The architecture NVRTC compiles for: `sm_` and the compute capability, such as `sm_80`.
inline status architecture(std::string* result, std::int32_t index) {
  int major = 0, minor = 0;
  const auto read = capability(&major, &minor, index);
  if (read == CUDA_SUCCESS) *result = "sm_" + std::to_string(major) + std::to_string(minor);
  return read;
}
// The identity of device `index`, every field read from the driver by that index, so a record
// never combines two devices. The read creates no context and does not depend on the current one.
// The release is the driver's, which CUDA encodes as `1000 * major + 10 * minor`.
inline status identify(identity* result, std::int32_t index) {
  CUdevice handle = 0;
  if (const auto found = device(&handle, index); found != CUDA_SUCCESS) return found;
  char name[256] = {};
  if (const auto read = cuDeviceGetName(name, sizeof name - 1, handle); read != CUDA_SUCCESS)
    return read;
  if (const auto read = architecture(&result->architecture, index); read != CUDA_SUCCESS)
    return read;
  int major = 0, minor = 0, multiprocessors = 0, clock = 0, memory_clock = 0, memory_bus = 0;
  for (const auto& [value, which] :
       {std::pair{&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR},
        std::pair{&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR},
        std::pair{&multiprocessors, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT},
        std::pair{&clock, CU_DEVICE_ATTRIBUTE_CLOCK_RATE},
        std::pair{&memory_clock, CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE},
        std::pair{&memory_bus, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH}}) {
    if (const auto read = cuDeviceGetAttribute(value, which, handle); read != CUDA_SUCCESS)
      return read;
  }
  std::size_t total_bytes = 0;
  if (const auto read = cuDeviceTotalMem(&total_bytes, handle); read != CUDA_SUCCESS) return read;
  int release = 0;
  if (const auto read = cuDriverGetVersion(&release); read != CUDA_SUCCESS) return read;
  result->name = name;
  result->capability = static_cast<std::uint64_t>(10 * major + minor);
  result->multiprocessors = static_cast<std::uint64_t>(multiprocessors);
  result->clock_khz = static_cast<std::uint64_t>(clock);
  result->memory_clock_khz = static_cast<std::uint64_t>(memory_clock);
  result->memory_bus_bits = static_cast<std::uint64_t>(memory_bus);
  result->total_bytes = total_bytes;
  result->release = static_cast<std::uint64_t>(release);
  return CUDA_SUCCESS;
}
// The largest grid extent of device `index` along x, in blocks.
inline status grid_dimension(std::uint64_t* blocks, std::int32_t index) {
  int extent = 0;
  const auto result = attribute(&extent, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, index);
  *blocks = static_cast<std::uint64_t>(extent);
  return result;
}
// The most blocks of `threads` threads a launch may have on a device whose grid dimension is
// `dimension`: the dimension itself.
inline std::uint64_t grid_extent(std::uint64_t dimension, std::uint64_t) { return dimension; }
inline status synchronize() { return cuCtxSynchronize(); }
inline status memory(std::size_t* free, std::size_t* total) { return cuMemGetInfo(free, total); }
// Unloads `loaded` once the work of `owner` is done, from any thread, though not during a stream
// capture on the calling thread, which the unload fails whatever `owner` is, or in `owner`, which
// the wait fails from whatever thread. If CUDA has already torn down the context, it has also
// reclaimed the module.
inline void unload(context owner, module loaded) {
  if (cuCtxPushCurrent(owner) != CUDA_SUCCESS) return;
  cuCtxSynchronize();
  cuModuleUnload(loaded);
  CUcontext previous = nullptr;
  cuCtxPopCurrent(&previous);
}
inline status load(module* result, const void* image) { return cuModuleLoadData(result, image); }
inline status find(function* result, module loaded, const char* name) {
  return cuModuleGetFunction(result, loaded, name);
}
inline status block_limit(int* threads, function kernel) {
  return cuFuncGetAttribute(threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, kernel);
}
inline status launch(function kernel, unsigned blocks, unsigned threads, stream queue,
                     void** arguments) {
  return cuLaunchKernel(kernel, blocks, 1, 1, threads, 1, 1, 0, queue, arguments, nullptr);
}
inline status copy_from_host(address target, const void* source, std::size_t bytes, stream queue) {
  return cuMemcpyHtoDAsync(target, source, bytes, queue);
}
inline status copy(address target, address source, std::size_t bytes, stream queue) {
  return cuMemcpyDtoDAsync(target, source, bytes, queue);
}
inline status copy_peer(address target, context target_context, address source,
                        context source_context, std::size_t bytes, stream queue) {
  return cuMemcpyPeerAsync(target, target_context, source, source_context, bytes, queue);
}
inline status fill(address target, unsigned char value, std::size_t bytes, stream queue) {
  return cuMemsetD8Async(target, value, bytes, queue);
}
inline status stream_synchronize(stream queue) { return cuStreamSynchronize(queue); }
inline status create(stream* result) { return cuStreamCreate(result, CU_STREAM_NON_BLOCKING); }
inline status destroy(stream queue) { return cuStreamDestroy(queue); }
inline status begin_capture(stream queue) {
  return cuStreamBeginCapture(queue, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
}
inline status end_capture(stream queue, graph* result) { return cuStreamEndCapture(queue, result); }
// CUDA 13's headers give `cuStreamGetCaptureInfo` the seven parameters of `_v3`; CUDA 12's give it
// the six of `_v2` and declare `_v3`, the same driver call, by name from 12.3 on.
inline status capture_info(stream queue, capture_status* state, std::uint64_t* id) {
  cuuint64_t value = 0;
#if CUDA_VERSION >= 13000
  const auto result =
      cuStreamGetCaptureInfo(queue, state, &value, nullptr, nullptr, nullptr, nullptr);
#else
  const auto result =
      cuStreamGetCaptureInfo_v3(queue, state, &value, nullptr, nullptr, nullptr, nullptr);
#endif
  *id = value;
  return result;
}
inline status is_capturing(stream queue, capture_status* state) {
  return cuStreamIsCapturing(queue, state);
}
inline status nodes(graph captured, std::size_t* count) {
  return cuGraphGetNodes(captured, nullptr, count);
}
inline status instantiate(graph_exec* result, graph captured) {
  return cuGraphInstantiateWithFlags(
      result, captured,
      CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH |
          CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY);
}
inline status destroy(graph captured) { return cuGraphDestroy(captured); }
inline status destroy(graph_exec exec) { return cuGraphExecDestroy(exec); }
inline status launch(graph_exec exec, stream queue) { return cuGraphLaunch(exec, queue); }
inline status create(event* result) { return cuEventCreate(result, CU_EVENT_DISABLE_TIMING); }
inline status create_timed(event* result) { return cuEventCreate(result, CU_EVENT_DEFAULT); }
// CUDA 13's headers map `cuEventElapsedTime` to `_v2`, the same driver call under a new name.
inline status elapsed(float* ms, event from, event to) { return cuEventElapsedTime(ms, from, to); }
inline status destroy(event done) { return cuEventDestroy(done); }
inline status record(event done, stream queue) { return cuEventRecord(done, queue); }
inline status wait(stream queue, event done) { return cuStreamWaitEvent(queue, done, 0); }
inline status event_synchronize(event done) { return cuEventSynchronize(done); }

// Errors of an operation that a stream capture does not allow, or of memory for the graph. The
// CUDA runtime's error codes are the driver's.
inline bool capture_error(status error) {
  switch (error) {
    case CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED:
    case CUDA_ERROR_STREAM_CAPTURE_INVALIDATED:
    case CUDA_ERROR_STREAM_CAPTURE_MERGE:
    case CUDA_ERROR_STREAM_CAPTURE_UNMATCHED:
    case CUDA_ERROR_STREAM_CAPTURE_UNJOINED:
    case CUDA_ERROR_STREAM_CAPTURE_ISOLATION:
    case CUDA_ERROR_STREAM_CAPTURE_IMPLICIT:
    case CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD:
    case CUDA_ERROR_CAPTURED_EVENT:
    case CUDA_ERROR_OUT_OF_MEMORY:
      return true;
    default:
      return false;
  }
}

// The last error of the CUDA runtime on this thread, which reading clears. Torch's own calls of
// the runtime leave their errors there, and torch's check after its next kernel launch would
// report one left behind. The bridge does not link the runtime, so this finds `cudaGetLastError`
// in the runtime that torch's CUDA library is linked with: the lookup goes through the
// dependencies of `libc10_cuda.so`, which is loaded, since the bridge imports from it. Without it
// there is no such error.
inline status take_runtime_error() {
  using Reader = int (*)();
  static const auto reader = [] {
    void* torch_cuda = dlopen("libc10_cuda.so", RTLD_NOLOAD | RTLD_LAZY);
    return reinterpret_cast<Reader>(torch_cuda ? dlsym(torch_cuda, "cudaGetLastError") : nullptr);
  }();
  return reader ? static_cast<CUresult>(reader()) : CUDA_SUCCESS;
}

#endif

}  // namespace gpu
}  // namespace torchlean
