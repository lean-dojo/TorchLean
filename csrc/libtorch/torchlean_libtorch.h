#pragma once

#ifndef TORCHLEAN_LIBTORCH
#error "Compile the LibTorch backend with TORCHLEAN_LIBTORCH defined."
#endif

#include <lean/lean.h>

#include "stable.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cfenv>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>
#if defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
#endif

// Native side of `TorchLean.CUDA.LibTorch.Buffer`. Lean owns an external object that points
// at a `torchlean_cuda_buffer`; `size` counts elements, not bytes. Callers validate shape
// metadata before touching storage. This is a trusted boundary: Lean proves shape contracts around
// these calls but cannot see tensor lifetimes or CUDA behavior.
struct __attribute__((visibility("hidden"))) torchlean_cuda_buffer {
  // The scalar count, at most `UINT32_MAX` (`tape_count` in `buffer.cpp`).
  size_t size;
  // Empty once the buffer has been released.
  std::optional<torchlean::Tensor> tensor;
  // Encoded arithmetic stores complete scalar words in a byte tensor.
  lean_object* format = nullptr;
  size_t width = 1;
  // While a replay region holds the handle (`replay.h`): the region's epoch, and which of its
  // values the handle is on, an outside buffer's copy when the top bit is set.
  std::atomic<uint64_t> replay_epoch{0};
  uint32_t replay_value = 0;
};

extern "C" {
torchlean_cuda_buffer* torchlean_cuda_buffer_unbox(b_lean_obj_arg obj);
lean_obj_res torchlean_cuda_buffer_box(torchlean_cuda_buffer* b);
void torchlean_cuda_buffer_drop_unboxed(torchlean_cuda_buffer* b);
LEAN_EXPORT uint32_t torchlean_cuda_buffer_release(b_lean_obj_arg object);

// The functions Lean calls (`abi.h`), declared so that every definition of this backend is
// compiled against the one list of signatures that `unavailable.c` is generated from.
#define TORCHLEAN_ABI_IO(NAME, ...) LEAN_EXPORT lean_obj_res NAME(__VA_ARGS__);
#define TORCHLEAN_ABI_ZERO(BOX, NAME, ...) LEAN_EXPORT lean_obj_res NAME(__VA_ARGS__);
#define TORCHLEAN_ABI_PURE(TYPE, NAME, ...) LEAN_EXPORT TYPE NAME(__VA_ARGS__);
#define TORCHLEAN_ABI_OWN(TYPE, NAME, ...) LEAN_EXPORT TYPE NAME(__VA_ARGS__);
#include "abi.h"
#undef TORCHLEAN_ABI_OWN
#undef TORCHLEAN_ABI_PURE
#undef TORCHLEAN_ABI_ZERO
#undef TORCHLEAN_ABI_IO

// For native tests built against ATen. `of_handle` boxes a tensor as a buffer, taking ownership
// of the handle, with the checks of results; the caller checks that the tensor does not require
// gradients, which the Stable ABI cannot read. `handle` borrows the tensor of a live buffer.
LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_of_handle(AtenTensorHandle tensor);
LEAN_EXPORT AtenTensorHandle torchlean_cuda_buffer_handle(b_lean_obj_arg object);
}

// Lean `Nat` to `uint32_t`. Values in range are tagged scalars; boxed naturals fail.
inline bool nat_to_u32_checked(b_lean_obj_arg o, uint32_t* out) {
  if (!lean_is_scalar(o)) return false;
  const size_t v = lean_unbox(o);
  if (v > UINT32_MAX) return false;
  *out = static_cast<uint32_t>(v);
  return true;
}

inline uint32_t nat_to_u32_or_panic(b_lean_obj_arg o, const char* msg) {
  uint32_t v = 0;
  if (!nat_to_u32_checked(o, &v)) lean_internal_panic(msg);
  return v;
}

inline size_t checked_mul_size(size_t a, size_t b, const char* msg) {
  if (a != 0 && b > SIZE_MAX / a) lean_internal_panic(msg);
  return a * b;
}

// The names of namespace `torchlean` are hidden, like torch's stable types, except those marked
// `TORCHLEAN_API`, which the library exports: what `invoke` and `io` use, since the native tests
// and a downstream package's native exports have their own copies of these templates, what such
// exports are written with (`tensor`, `box`, `on`, `run_kernel`, `kernel_text`, `matmul_source`,
// `finite`), and what the macros that mark them replayable call (`replay::call`, `replay::guard`).
//
// They are C++: they take and give `Tensor`, `std::string`, `std::vector`, `std::optional`,
// `std::shared_ptr` and a replay's `std::function` thunks, and exceptions pass through them both
// ways, so a downstream library must be compiled with the backend's C++ ABI: a compiler of the
// same ABI, the same C++ standard library, and the same `_GLIBCXX_USE_CXX11_ABI` (the build's
// `libtorch/cmake/sdk.txt` records the backend's compiler and torch's flags). Torch's Stable ABI
// covers the calls into torch, not these. A link checks only their names, and no name holds the
// layout of what they exchange, such as the `Thunk` that `Maker::make` returns.
#define TORCHLEAN_API __attribute__((visibility("default")))

namespace torchlean __attribute__((visibility("hidden"))) {
namespace replay {

// The two thread-local variables are `constinit`, so reading them calls no initialization
// function, which the library would otherwise import.
struct Region;
// The replay region open on this thread, if any (`replay.h`).
TORCHLEAN_API extern constinit thread_local Region* region;
// Inside a replayable call's own body, a capture or an eager recomputation, where exports run as
// usual without the region seeing them.
TORCHLEAN_API extern constinit thread_local int depth;
// An export that is not replayable reached the region on this thread: before it runs, a recorded
// region gives up replaying and a replayed one computes its calls so far eagerly.
TORCHLEAN_API void unreplayable(const char* where);
// Whether this thread is capturing a region or recomputing one, where a failed operation fails
// the capture or stops the replay rather than the process.
TORCHLEAN_API bool throwing();

struct Depth {
  Depth() { ++depth; }
  ~Depth() { --depth; }
  Depth(const Depth&) = delete;
  Depth& operator=(const Depth&) = delete;
};

// An export called again with object arguments the replay builds and its recorded scalars.
using Thunk = std::function<lean_obj_res(lean_object* const* objects)>;

// How to make the thunk of a call when the replay records it.
struct Maker {
  Thunk (*make)(void* function, const void* arguments);
  void* function;
  const void* arguments;
};

// The result of a call the region recorded or replayed, or nothing when the export's own body
// should run. An island is an export that may read device data on the host (`TORCHLEAN_ISLAND`).
TORCHLEAN_API std::optional<lean_obj_res> call(void* function, bool io, bool island,
                                               const uint64_t* words, size_t wordCount,
                                               lean_object* const* objects, size_t objectCount,
                                               const Maker& maker);

// A guard's flag, read on the host: an export's host result computed from device data, such as
// whether a product lost range. Outside a region it is `item<bool>(flag)`. A recording logs it.
// A capture takes the logged value, so the export's body goes the way it went, and captures a
// check that the flag still has that value; a replay returns the logged result, and its end reads,
// once, whether any check failed. A recomputation reads the flag and fails the region when it
// differs. An export may be replayable with guards if its other host results do not depend on
// device data.
TORCHLEAN_API bool guard(const Tensor& flag);

template <typename T>
uint64_t word(T value) {
  if constexpr (std::is_floating_point_v<T>) {
    return std::bit_cast<uint64_t>(static_cast<double>(value));
  } else {
    static_assert(std::is_integral_v<T>, "replayable exports take Lean objects and scalars");
    return static_cast<uint64_t>(value);
  }
}

template <typename T>
inline constexpr bool is_object = std::is_same_v<T, lean_object*>;

// The position of argument `I` among the object arguments.
template <size_t I, typename... P>
constexpr size_t object_index() {
  constexpr bool objects[] = {is_object<P>..., false};
  size_t n = 0;
  for (size_t i = 0; i < I; ++i) n += objects[i];
  return n;
}

template <typename T>
T pick(T value, lean_object* const* objects, size_t index) {
  if constexpr (is_object<T>) return objects[index];
  else return value;
}

// A thunk returns a Lean object; an export returning a scalar has it boxed.
template <typename R, typename... P>
Thunk make_thunk(void* function, const void* arguments) {
  const auto export_ = reinterpret_cast<R (*)(P...)>(function);
  const auto values = *static_cast<const std::tuple<P...>*>(arguments);
  return [export_, values](lean_object* const* objects) -> lean_obj_res {
    const auto result = [&]<size_t... I>(std::index_sequence<I...>) {
      return export_(pick(std::get<I>(values), objects, object_index<I, P...>())...);
    }(std::index_sequence_for<P...>{});
    if constexpr (std::is_same_v<R, lean_obj_res>) return result;
    else return lean_box(static_cast<size_t>(result));
  };
}

template <typename R, typename... P>
std::optional<R> replayable(bool io, bool island, R (*function)(P...),
                            std::type_identity_t<P>... arguments) {
  // A boxed scalar has one bit less than a word, so wider scalars are not boxed.
  static_assert(std::is_same_v<R, lean_obj_res> || (std::is_integral_v<R> && sizeof(R) <= 4),
                "replayable exports return Lean objects or scalars of at most 32 bits");
  constexpr size_t objectCount = (size_t{0} + ... + size_t{is_object<P>});
  constexpr size_t wordCount = sizeof...(P) - objectCount;
  std::array<lean_object*, objectCount == 0 ? 1 : objectCount> objects{};
  std::array<uint64_t, wordCount == 0 ? 1 : wordCount> words{};
  size_t o = 0, w = 0;
  ([&](auto value) {
    if constexpr (is_object<decltype(value)>) objects[o++] = value;
    else words[w++] = word(value);
  }(arguments), ...);
  const std::tuple<P...> values{arguments...};
  const auto out = call(reinterpret_cast<void*>(function), io, island, words.data(), wordCount,
                        objects.data(), objectCount,
                        Maker{&make_thunk<R, P...>, reinterpret_cast<void*>(function), &values});
  if constexpr (std::is_same_v<R, lean_obj_res>) return out;
  else if (out) return static_cast<R>(lean_unbox(*out));
  else return std::nullopt;
}

}  // namespace replay

namespace profiler {

// The calling thread's counts of native work since it started, which the profiler reads as
// differences over a span (`torchlean_profiler_counter`, `TorchLean.LibTorch.Timing`): kernels
// compiled by the runtime compiler and the nanoseconds the compiler took, kernel lookups that
// found a loaded module or compiled machine code, launches of generated kernels, exports run
// (the outermost `Operation` of each, so a native call inside another counts once), bytes copied
// from host to device (device copies of host tensors and copies from host memory, counted by
// their host bytes) and from device to host (`host_copy` of a device tensor, by its device bytes),
// and marks the profiler could not take, and the reads of device values on the host, each of
// which waits for the device: every `host_copy` of a device tensor and every guard's flag read
// (`replay::guard` outside a replay's capture or replay). A call that a replay region replays runs
// no export and counts nothing.
struct Counts {
  uint64_t compiles = 0;
  uint64_t compile_ns = 0;
  uint64_t cache_hits = 0;
  uint64_t launches = 0;
  uint64_t calls = 0;
  uint64_t upload_bytes = 0;
  uint64_t download_bytes = 0;
  uint64_t dropped_marks = 0;
  uint64_t host_reads = 0;
};
TORCHLEAN_API extern constinit thread_local Counts counts;

}  // namespace profiler
}  // namespace torchlean

// Replayable exports (`replay.h`). An export may be marked replayable only if, as audited: every
// object argument is borrowed; its result is a function of its scalar arguments, the values,
// dtypes, sizes and formats of its buffer arguments, the structure of its other object arguments
// (closures by code and captured values) and the bridge's runtime settings (those of
// `torchlean_libtorch_get_setting` and whether torch requires deterministic algorithms, which a
// region compares with its recording's at its start and watches until its end); the parts of its
// result that are not buffers do not depend on device data; it reads no device data on the host; it
// works only on the current stream of one device, that of its buffers or, when it has none, the
// selected one; and the only change it makes to a handle it is given is to release it, which the
// replay checks when it records the call. A replay matches an export by its address and arguments
// alone, so anything else its result depends on, such as a setting of its own library, is one of
// its arguments or does not change while a replay holds one of its calls. A replay keeps a thunk of
// each call it records, code of the export's library, which it runs when it captures, checks or
// recomputes a region and destroys when the replay is freed, and its graphs may launch that
// library's kernels; so the library stays loaded, its exports at the same addresses, until every
// replay that recorded one of their calls is freed, as a library linked into the executable does.
// The macros need only this header, so a downstream package's native exports, linked against this
// library, are marked as the bridge's own are.
//
// The first statement of a replayable export, with the export and its arguments in order; `_IO`
// for one that returns an `IO` result.
#define TORCHLEAN_REPLAY_CALL(IO, ISLAND, FUNCTION, ...)                                      \
  do {                                                                                        \
    if (::torchlean::replay::region && ::torchlean::replay::depth == 0)                       \
      if (auto replayed =                                                                     \
              ::torchlean::replay::replayable(IO, ISLAND, &FUNCTION, __VA_ARGS__))           \
        return *replayed;                                                                     \
  } while (false)
#define TORCHLEAN_REPLAYABLE(FUNCTION, ...) \
  TORCHLEAN_REPLAY_CALL(false, false, FUNCTION, __VA_ARGS__)
#define TORCHLEAN_REPLAYABLE_IO(FUNCTION, ...) \
  TORCHLEAN_REPLAY_CALL(true, false, FUNCTION, __VA_ARGS__)
// The first statement of an island: an export that meets the conditions above except that parts
// of its result may be host data read from the device, such as a download or a guard's flag, that
// it may work on the current streams of several devices, as a copy between them does, and that it
// need not be capturable. A replay launches the calls before it, runs it as usual, and captures
// the calls after it into a graph of their own.
#define TORCHLEAN_ISLAND(FUNCTION, ...) TORCHLEAN_REPLAY_CALL(false, true, FUNCTION, __VA_ARGS__)
#define TORCHLEAN_ISLAND_IO(FUNCTION, ...) TORCHLEAN_REPLAY_CALL(true, true, FUNCTION, __VA_ARGS__)
// The first statement of an export that reads no device data and changes nothing a region
// depends on, such as a dtype query: it runs as usual inside a region.
#define TORCHLEAN_REPLAY_NEUTRAL ::torchlean::replay::Depth torchlean_replay_neutral

namespace torchlean __attribute__((visibility("hidden"))) {

TORCHLEAN_API void initialize();
// The index of the CUDA device of the running operation: that of the buffers it has read so far,
// else the device selected for the calling thread, else the process's (`controls.cpp`). New
// tensors are made there.
TORCHLEAN_API std::int32_t device_index();

inline Device device() { return Device(kCUDA, device_index()); }

// One export's run on this thread. An export runs on the device of its buffers: the first buffer
// it reads (`tensor`, or `on` for a handle read directly) makes that device current, so the
// tensors the export makes afterwards (`options`) and the kernels it launches are on it, and a
// buffer on any other device fails the export. An export without buffer arguments, such as an
// upload, runs on the selected device. That device is current while the operation lives, and the
// previous one afterwards.
class TORCHLEAN_API Operation {
 public:
  Operation();
  ~Operation();
  Operation(const Operation&) = delete;
  Operation& operator=(const Operation&) = delete;

 private:
  int outer_device_;
  CUDAGuardHandle outer_guard_;
  CUDAGuardHandle guard_ = nullptr;
};
// The running export reads a buffer on CUDA device `index`.
TORCHLEAN_API void on(std::int32_t index);
// The running export reads `value`, which must be a CUDA tensor.
inline void on(const Tensor& value) {
  TORCHLEAN_CHECK(value.is_cuda(), "LibTorch: expected a CUDA buffer");
  on(value.get_device_index());
}

// The calling thread's floating-point environment while an export runs (`invoke`, `io` and
// `attempt` set it): rounding to nearest even, every exception masked with its flag clear and, on
// x86, subnormal inputs and results kept (MXCSR's DAZ and FTZ bits clear), as `Dtype.round` and
// the device's arithmetic round, whatever environment the caller set. On other architectures the
// flush-to-zero controls stay as the caller set them. The export's host arithmetic on this thread
// rounds in it, the conversion of its scalars to a dtype (`rounded`) and the host optimizer steps
// among it; ATen's CPU worker threads keep their own. `feholdexcept` saves the caller's
// environment and the guard's destruction installs it again (`fesetenv`), flags included, so an
// exception the export raises neither traps nor reaches the caller's flags. On x86 the guard also
// saves and restores the whole MXCSR, as a C library's environment need not hold its DAZ and FTZ
// bits; `fesetround` sets the rounding of the x87 unit and of MXCSR, so the two bits are cleared
// in the register it leaves.
struct HostFloatMode {
  std::fenv_t caller;
#if defined(__x86_64__) || defined(__i386__)
  unsigned csr = _mm_getcsr();
#endif
  HostFloatMode() {
    std::feholdexcept(&caller);
    std::fesetround(FE_TONEAREST);
#if defined(__x86_64__) || defined(__i386__)
    _mm_setcsr(_mm_getcsr() & ~0x8040u);
#endif
  }
  ~HostFloatMode() {
    std::fesetenv(&caller);
#if defined(__x86_64__) || defined(__i386__)
    _mm_setcsr(csr);
#endif
  }
};

// The Lean tape owns differentiation. Native calls must not record a second graph.
template <typename F>
auto invoke(F&& body, const char* where = __builtin_FUNCTION()) -> decltype(body()) {
  if (replay::region && replay::depth == 0) replay::unreplayable(where);
  try {
    const HostFloatMode environment;
    initialize();
    const no_grad grad_mode;
    const Operation operation;
    return std::forward<F>(body)();
  } catch (const std::exception& error) {
    if (replay::throwing()) throw;
    lean_internal_panic(error.what());
    std::abort();
  }
}

// The IO form of invoke: an exception becomes a Lean IO error, and an allocation failure the error
// `resourceExhausted`. Inside a capture or a recomputation of a replay region the exception
// propagates instead, as `invoke`'s does.
template <typename F>
lean_obj_res io(F&& body, const char* where = __builtin_FUNCTION()) {
  if (replay::region && replay::depth == 0) replay::unreplayable(where);
  try {
    const HostFloatMode environment;
    initialize();
    const no_grad grad_mode;
    const Operation operation;
    return lean_io_result_mk_ok(std::forward<F>(body)());
  } catch (const out_of_memory& error) {
    if (replay::throwing()) throw;
    return lean_io_result_mk_error(
        lean_mk_io_error_resource_exhausted(0, lean_mk_string(error.what())));
  } catch (const std::bad_alloc& error) {
    if (replay::throwing()) throw;
    return lean_io_result_mk_error(
        lean_mk_io_error_resource_exhausted(0, lean_mk_string(error.what())));
  } catch (const std::exception& error) {
    if (replay::throwing()) throw;
    return lean_io_result_mk_error(
        lean_mk_io_error_other_error(0, lean_mk_string(error.what())));
  }
}

// The `Except String` form of invoke, for a pure operation whose caller handles its failure: the
// result is `Except.ok`, and an exception becomes `Except.error` with its message. Inside a capture
// or a recomputation of a replay region the exception propagates instead, as `invoke`'s does.
template <typename F>
lean_obj_res attempt(F&& body, const char* where = __builtin_FUNCTION()) {
  if (replay::region && replay::depth == 0) replay::unreplayable(where);
  try {
    const HostFloatMode environment;
    initialize();
    const no_grad grad_mode;
    const Operation operation;
    lean_object* value = std::forward<F>(body)();
    lean_object* ok = lean_alloc_ctor(1, 1, 0);
    lean_ctor_set(ok, 0, value);
    return ok;
  } catch (const std::exception& error) {
    if (replay::throwing()) throw;
    lean_object* failure = lean_alloc_ctor(0, 1, 0);
    lean_ctor_set(failure, 0, lean_mk_string(error.what()));
    return failure;
  }
}

// The entry of an export that reads or sets only the bridge's own state, such as a buffer's dtype
// or device, the thread's selected device or a setting: it runs no torch operation, makes no
// tensor and launches nothing, so it skips what `invoke` sets up for those (the floating-point
// environment, the grad mode and the device guard of `Operation`; one that needs torch's state
// calls `initialize`, which runs once), and the count of native calls (`profiler::counts.calls`)
// does not count it. Such an export is marked `TORCHLEAN_REPLAY_NEUTRAL`. An exception ends the
// process as in `invoke`; `state_io` is the `IO` form, whose exception becomes an IO error, as in
// `io`.
template <typename F>
auto state(F&& body) -> decltype(body()) {
  try {
    return std::forward<F>(body)();
  } catch (const std::exception& error) {
    if (replay::throwing()) throw;
    lean_internal_panic(error.what());
    std::abort();
  }
}

template <typename F>
lean_obj_res state_io(F&& body) {
  try {
    return lean_io_result_mk_ok(std::forward<F>(body)());
  } catch (const std::exception& error) {
    if (replay::throwing()) throw;
    return lean_io_result_mk_error(
        lean_mk_io_error_other_error(0, lean_mk_string(error.what())));
  }
}

// The tensor of a live buffer, a new reference to it. The running export then runs on its device.
TORCHLEAN_API Tensor tensor(b_lean_obj_arg object);
tensor_options options();
torchlean_cuda_buffer* owned(Tensor value);
TORCHLEAN_API lean_obj_res box(Tensor value);
// A new handle on `value`, a byte tensor of whole scalar words of `width` bytes in `format`.
lean_obj_res encoded(Tensor value, b_lean_obj_arg format, size_t width);
// Whether two `FloatFormat` descriptors are equal, or both absent (`nullptr`, a native buffer's). A
// descriptor holds `expWidth`, `fracWidth` and `exponentBias` as `Nat` objects and then its
// `encoding` byte. Its proofs are erased.
bool same_format(b_lean_obj_arg x, b_lean_obj_arg y);
// The bytes of `run` for another buffer: `run` itself when it spans its whole storage, else a copy.
// Sharing rests on the backend's rule that no native operation writes into a buffer it is given.
Tensor share(const Tensor& run);
// Whether each entry is finite.
TORCHLEAN_API Tensor finite(const Tensor& x);

// Lean's `Dtype` constructor index as an ATen dtype (binary32, binary64, encoded, which is never a
// native tensor, binary16, bfloat16), and the index of a native buffer's dtype.
ScalarType scalar_type(uint8_t dtype);
uint8_t dtype_code(ScalarType dtype);
bool sixteen_bit(ScalarType dtype);
// The real dtypes a native buffer can hold.
bool native_real(ScalarType dtype);
// The smallest positive normal value of a native real dtype.
double min_normal(ScalarType dtype);
// `value` converted to `dtype`, binary64 entries rounded once to the 16-bit dtypes (`buffer.cpp`).
Tensor narrowed(const Tensor& value, ScalarType dtype);
// Each entry divided once by its exact count, as `Algebraic.divNat` (`torchlean.cpp`): `counts` an
// integer tensor broadcast to the shape of `x`, every count at most `bound`.
Tensor divide_by_counts(const Tensor& x, const Tensor& counts, uint64_t bound);
// Each entry divided once by the exact `count`, `divide_by_counts` at one count.
Tensor divide_by_count(const Tensor& x, uint64_t count);
// The bound `divide_by_counts` checks for the integer `counts` of a `dtype` division, given the
// host bound `bound` (`torchlean.cpp`): `bound` where the division is proved for it, else the
// largest count read from the device (refused in a replay region, `what`), `0` for no counts.
uint64_t count_bound(const Tensor& counts, uint64_t bound, ScalarType dtype, const char* what);

/// The bytes of the elements of `x`.
inline uint64_t byte_size(const Tensor& x) {
  return static_cast<uint64_t>(x.numel()) * static_cast<uint64_t>(x.element_size());
}

/// `x.to(kCPU, dtype).contiguous()`: a contiguous host copy of `x`, in `dtype` if one is given.
inline Tensor host_copy(const Tensor& x, std::optional<ScalarType> dtype = std::nullopt) {
  if (x.is_cuda()) {
    profiler::counts.download_bytes += byte_size(x);
    ++profiler::counts.host_reads;
  }
  return aten<"contiguous">(aten<"to.dtype_layout">(x, tensor_options{dtype, Device(kCPU)}));
}

// Lean passes and receives scalar words as little-endian bytes (`Bytes.pushWordLE`,
// `Bytes.wordFromLE`). `host_words` and `word_bytes` copy them to and from tensors byte for byte,
// so the native backend builds only for little-endian hosts, as every host of a CUDA device is.
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
              "the native backend copies Lean's little-endian words in host byte order");

// A contiguous host tensor of `dtype` whose elements are the little-endian words of `bytes`, one
// per `element_size(dtype)` bytes. `what` names the block in the error for a partial word.
Tensor host_words(b_lean_obj_arg bytes, ScalarType dtype, const char* what);
// The elements of `x`, converted to `dtype` if one is given, as a byte array of little-endian
// words.
lean_obj_res word_bytes(const Tensor& x, std::optional<ScalarType> dtype = std::nullopt);

/// `host.to(options().dtype(dtype), false, true)`: a copy of `host` on the selected device in
/// `dtype`. The copy blocks, so the host storage may change once it returns.
inline Tensor device_copy(const Tensor& host, ScalarType dtype) {
  profiler::counts.upload_bytes += byte_size(host);
  return aten<"to.dtype_layout">(host, options().dtype(dtype), false, true);
}

// The block width of thread and row kernels. Such a kernel computes its index as
// `blockIdx.x * blockDim.x + threadIdx.x` and runs under any width, the width a thread kernel's
// source carries by default (`TorchLean.Kernel.CUDA.Source.lanes`); a block kernel's guard
// requires its own.
constexpr uint64_t thread_lanes = 256;

// One launch of a generated kernel: its number of threads and its arguments, each a 64-bit
// device address or size.
struct launch {
  uint64_t count;
  std::vector<uint64_t> arguments;
};

// Queue, on the current stream of `destination`'s device and without waiting, the copy of the
// bytes of `destination`, a contiguous device tensor, from the host memory at `source`, which
// must stay valid and unchanged until the copy has run.
void copy_from_host(const Tensor& destination, const void* source);

// A copy of `source`, a contiguous tensor of another CUDA device, on CUDA device `target`, with
// the same dtype and entries, queued without waiting (`kernels.cpp`). It is copied on a stream of
// its own that waits only for the work queued on the current stream of the source's device before
// the call, and the work queued after the call on the current stream of either device waits for
// the copy. The memory of the source and of the result is kept until the work that reads it is
// done.
Tensor copy_between_devices(const Tensor& source, int32_t target);

// An uninitialized vector of `size` entries of `dtype` in pinned host memory (`buffer.cpp`).
Tensor pinned_host(int64_t size, ScalarType dtype);

// Makes the primary context of CUDA device `index`, the context of torch's CUDA work on it,
// current on this thread.
void make_current(std::int32_t index);

// Notes that this thread begins a stream capture on CUDA device `index`, before the stream begins
// capturing (`begun`), or that the capture has ended, after it has (`replay_capture.cpp`). A module
// of a generated kernel that the cache evicts while a noted capture is under way on the evicting
// thread or on the module's device stays loaded, and the end of a capture unloads the modules kept
// for which neither the ending thread nor their device has one under way: unloading a module fails
// a capture on the calling thread, and the wait for its device before it one on that device.
// Captures that the bridge does not make are not noted.
void note_capture(std::int32_t index, bool begun);

// The output of the generated kernel `source` (`kernels.cpp`): `count` scalars of `stride` entries
// of `scalar` each, reading `inputs`, contiguous tensors of `scalar` on the operation's device,
// with one thread per output scalar, or `workers` threads for a kernel whose threads store
// several, in blocks of `lanes` threads, the source's (`TorchLean.Kernel.CUDA.Source.lanes`),
// which the device and the compiled kernel must allow. With `checked`, wait for the kernel, and a
// read it reports out of range throws.
TORCHLEAN_API Tensor run_kernel(const std::string& source, const std::vector<Tensor>& inputs,
                                ScalarType scalar, uint64_t count, uint64_t stride = 1,
                                bool checked = true,
                                std::optional<uint64_t> workers = std::nullopt,
                                uint64_t lanes = thread_lanes);

// The source of a generated kernel, which the copies of this share, and its hash
// (`std::hash<std::string_view>`), by which the module cache finds the kernel's module. Make it
// with `kernel_text`.
struct KernelText {
  std::shared_ptr<const std::string> text;
  size_t hash = 0;
};

// The UTF-8 bytes of the Lean string `text`, all of them: the C string `lean_string_cstr` gives
// ends at the first U+0000 the text holds.
inline std::string string_of(b_lean_obj_arg text) {
  return std::string(lean_string_cstr(text), lean_string_size(text) - 1);
}

// The same bytes without a copy, valid while the Lean string is.
inline std::string_view view_of(b_lean_obj_arg text) {
  return std::string_view(lean_string_cstr(text), lean_string_size(text) - 1);
}

// `text` as a `KernelText`, hashed once.
TORCHLEAN_API KernelText kernel_text(std::string text);

// The kernel text `make()` builds for `key`, below `Keys`, for a call site whose source is a
// function of `key` alone: built and hashed by the first call with that key, kept for the life of
// the process, and read by later calls, on any thread, without a lock. Each call site has its own
// table, since each lambda `make` has its own type.
template <std::size_t Keys, typename Make>
const KernelText& kernel_text_of(std::size_t key, const Make& make) {
  struct Slot {
    std::once_flag made;
    KernelText text;
  };
  static auto* table = new std::array<Slot, Keys>();  // never destroyed
  TORCHLEAN_CHECK(key < Keys, "kernel: source key ", key, " is outside 0 to ", Keys - 1);
  auto& slot = (*table)[key];
  std::call_once(slot.made, [&] { slot.text = kernel_text(make()); });
  return slot.text;
}


// A generated kernel compiled with the module cache and floating-point policy of custom
// operations. Its module stays loaded while the handle is held, also after the cache has
// evicted it.
using rows_kernel = std::shared_ptr<const void>;

// Compile the source of a kernel that Lean generated, the Lean string `source`, into a
// `rows_kernel`, through the module cache. The launches of Lean strings (this one,
// `torchlean_kernel_run_resident` and `torchlean_kernel_run_bytes`) find each string in a table of
// the calling thread by its address (`kernels.cpp`), which holds a reference to the string so that
// the address names the text: a string's first launch on the thread hashes it, its second copies
// it, and the later ones read none of its characters, so a source its caller keeps, such as a
// `Kernel.Launch` built once, is launched in constant time whatever its length. A string built
// again for every launch is hashed at each and never copied. Each thread keeps up to 256 strings
// and 64 MiB of copies, and the strings launched once for at most 512 KiB of their text, dropping
// those first.
rows_kernel compile_rows(b_lean_obj_arg source);

// Run the launches of a compiled kernel in order on the current stream, `thread_lanes` threads
// to a block, skipping launches without threads. Returns when the launches have finished.
void launch_rows(const rows_kernel& kernel, std::vector<launch>& launches);

// Queue the launches of the generated kernel `source.text` on the current stream of the
// operation's device without waiting for them, as `run_kernel` with `checked` false does: a
// capture keeps the module, and the allocator keeps the memory of `tensors`, which the launches
// read or write, until the launches have run. The module cache keeps the text shared rather than
// copied, so a launch whose module the cache holds neither copies nor hashes it.
void enqueue_rows(const KernelText& source, std::vector<launch>& launches,
                  const std::vector<Tensor>& tensors);

// `run_kernel` of the source `source.text`, which the module cache keeps shared rather than
// copied. The cache is one for the process, with a front of up to 256 kernels for each thread,
// which the thread reads without a lock (`kernels.cpp`). A launch whose source the calling
// thread's front or the cache holds for the device's context copies and hashes none of the
// source. It compares none of the source's characters when the entry found holds `source.text`
// itself, which the entry takes at the launch and keeps until a launch by another `KernelText` of
// the same text takes its place, so launches alternating between two such texts compare the
// characters at each switch. A launch that both miss copies and hashes the source with the
// device's architecture, to find its machine code or compile it: the source's first launch on
// the context, and any after the cache has evicted its entry and the thread's front has dropped
// it, also while a `rows_kernel` or a replay keeps the evicted module loaded. The cache's lock is
// held only to look entries up and insert them, never while a kernel compiles or its module loads.
TORCHLEAN_API Tensor run_kernel(const KernelText& source, const std::vector<Tensor>& inputs,
                                ScalarType scalar, uint64_t count, uint64_t stride = 1,
                                bool checked = true,
                                std::optional<uint64_t> workers = std::nullopt,
                                uint64_t lanes = thread_lanes);

// A generated kernel of the reproducible product, its thread count, the threads of its blocks, the
// output entries its threads store once each and the scalars each input must hold
// (`TorchLean.Kernel.Matmul.Launch`).
struct MatmulLaunch {
  KernelText kernel;
  uint64_t threads = 0;
  uint64_t lanes = 0;
  uint64_t count = 0;
  std::vector<uint64_t> need;
};

// The kernel of the reproducible product kept under `owner` and `key`, from `generate`, a Lean
// `Unit → TorchLean.Kernel.Matmul.Launch`, when none is kept (`matmul.cpp`). The kernel is a
// function of the key (dtype, the operands' shapes and layouts, and the variant Lean chose), so
// Lean generates it about once per call shape rather than once per call; concurrent misses or an
// eviction can generate it again, with the same result. The kernel's text is hashed once, when
// Lean generates it, and the launch shares it with the module cache, so the launch of a kept kernel
// by `run_kernel` that the module cache holds for the device's context copies and hashes none of
// the text (the `run_kernel` of a `KernelText` says when it compares the text's characters and
// what a launch that the module cache misses copies). The cache keeps up to 1024 kernels and
// 256 MiB of their texts, or its newest kernel alone. It is one for the process, shared by every
// caller that launches such a kernel with `run_kernel`, and callers of different owners (the
// bridge's own products are under "torchlean") never share an entry, whatever their keys. Each
// thread also keeps the kernels it has found, at most 256, and finds them again without the
// cache's lock, also after the cache has evicted them.
TORCHLEAN_API MatmulLaunch matmul_source(const std::string& owner, const std::string& key,
                                         b_lean_obj_arg generate);

// The number of visible CUDA devices, 0 when the driver cannot be initialized.
int device_count();

// The compute capability of CUDA device `index`, `10 * major + minor` (80 on an A100).
uint32_t compute_capability(int32_t index);

// The operation's device's free memory, or its total memory if `total`, as the driver reports it.
uint64_t memory_info(bool total);

// Returns when the operation's device has finished all its work.
void synchronize();

inline void require(bool condition, const char* message) {
  if (!condition) {
    if (replay::throwing()) throw std::runtime_error(message);
    lean_internal_panic(message);
    std::abort();
  }
}

inline std::vector<int64_t> dimensions(b_lean_obj_arg values, const char* message) {
  const size_t n = lean_array_size(values);
  std::vector<int64_t> result;
  result.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    result.push_back(nat_to_u32_or_panic(lean_array_uget(values, i), message));
  }
  return result;
}

// The number of entries of `shape`. The shape is rejected by `check(false, message)`, which does
// not return, when an extent is negative or the count, one for a rank-zero shape, exceeds `bound`.
// Every extent is checked before a zero extent empties the shape whatever its other extents are.
// Pure kernels check with `require`, IO operations with `io_check`.
template <typename Check>
inline uint64_t checked_volume(ints shape, uint64_t bound, Check check) {
  for (int64_t dim : shape) check(dim >= 0, "LibTorch: negative dimension");
  if (std::find(shape.begin(), shape.end(), 0) != shape.end()) return 0;
  uint64_t count = 1;
  check(count <= bound, "LibTorch: shape size overflow");
  for (int64_t dim : shape) {
    const auto extent = static_cast<uint64_t>(dim);
    check(count <= bound / extent, "LibTorch: shape size overflow");
    count *= extent;
  }
  return count;
}

// The number of entries of `shape`, an ATen size, for pure kernels.
inline int64_t element_count(ints shape) {
  return static_cast<int64_t>(checked_volume(shape, INT64_MAX, require));
}

// A tensor checked to hold the entries of `shape`, and with `checked` reshaped to it.
inline void require_size(const Tensor& value, ints shape) {
  require(value.numel() == element_count(shape),
          "LibTorch kernels: buffer size does not match shape");
}

inline Tensor checked(const Tensor& value, ints shape) {
  require_size(value, shape);
  return torchlean::reshape(value, shape);
}

inline Tensor checked(b_lean_obj_arg object, ints shape) {
  return checked(tensor(object), shape);
}

// ATen's contiguous strides multiply the extents after the first, reading a zero extent as one,
// so they can overflow for a shape with a zero extent, which has no entries. A kernel returns the
// result of such a shape before it builds a tensor of that shape.
inline Tensor no_entries(const Tensor& like) {
  return aten<"empty.memory_format">({0}, options(like));
}

inline std::vector<int64_t> shape_array(b_lean_obj_arg object) {
  require(lean_is_array(const_cast<lean_object*>(object)),
          "LibTorch kernels: expected Array Nat");
  auto shape = dimensions(object, "LibTorch kernels: dimension exceeds UInt32");
  element_count(shape);
  return shape;
}

// Round a binary64 value once to the binary format with `digits` significand bits, smallest
// normal exponent `min_exponent` and largest finite value `largest`, to nearest with ties to even
// in the environment an export runs in (`HostFloatMode`). Scaling by powers of two is exact here,
// and `nearbyint` rounds in the environment's mode.
inline double round_to_format(double value, int digits, int min_exponent, double largest) {
  if (!std::isfinite(value) || value == 0.0) return value;
  int exponent = 0;
  std::frexp(value, &exponent);
  const int quantum = std::max(exponent - 1, min_exponent) - (digits - 1);
  const double result = std::ldexp(std::nearbyint(std::ldexp(value, -quantum)), quantum);
  return std::fabs(result) > largest ? std::copysign(INFINITY, value) : result;
}

// The double `value` rounded once to nearest even in the buffer dtype `dtype`, as Lean's
// `Dtype.round`, in the environment an export runs in (`HostFloatMode`) whatever the caller's.
// Coefficients from Lean scalars are already values of the dtype, so for them this is exact. The
// result is then exact in binary32, so ATen's conversions of the scalar keep it.
inline double rounded(double value, ScalarType dtype) {
  switch (dtype) {
    case kFloat: return static_cast<double>(static_cast<float>(value));
    case kHalf: return round_to_format(value, 11, -14, 65504.0);
    case kBFloat16: return round_to_format(value, 8, -126, std::ldexp(255.0, 120));
    default: return value;
  }
}

// The pure ABI's dimension helpers panic. IO operations must reject malformed metadata by
// throwing instead, so `io` can return an ordinary Lean error without terminating the process.
inline std::vector<int64_t> io_dimensions(b_lean_obj_arg object) {
  TORCHLEAN_CHECK(lean_is_array(object), "LibTorch: expected dimension array");
  std::vector<int64_t> result;
  result.reserve(lean_array_size(object));
  for (size_t i = 0; i < lean_array_size(object); ++i) {
    const auto dim = lean_array_uget(object, i);
    TORCHLEAN_CHECK(lean_is_scalar(dim) && lean_unbox(dim) <= UINT32_MAX,
                    "LibTorch: dimension exceeds UInt32 ABI");
    result.push_back(static_cast<int64_t>(lean_unbox(dim)));
  }
  return result;
}

// `require` for IO operations: a failed check throws, whatever the replay mode.
inline void io_check(bool condition, const char* message) { TORCHLEAN_CHECK(condition, message); }

// `element_count` for IO operations.
inline int64_t io_volume(ints shape) {
  return static_cast<int64_t>(checked_volume(shape, INT64_MAX, io_check));
}

inline Tensor io_tensor(b_lean_obj_arg object, const std::vector<int64_t>& shape) {
  auto value = tensor(object);
  TORCHLEAN_CHECK(value.numel() == io_volume(shape), "LibTorch: buffer size mismatch");
  return value;
}

// Lean `A × B` is a constructor with two object fields; longer tuples nest to the right.
inline lean_obj_res cons(lean_obj_res first, lean_obj_res second) {
  lean_object* out = lean_alloc_ctor(0, 2, 0);
  lean_ctor_set(out, 0, first);
  lean_ctor_set(out, 1, second);
  return out;
}

// The Lean tuple `b₁ × (b₂ × ⋯ × bₙ)` of the tensors' buffers, the buffer itself when n = 1. Every
// tensor is owned before the first buffer is boxed, so a tensor that `owned` rejects frees the
// buffers owned before it and boxes none.
template <std::same_as<Tensor>... Rest>
inline lean_obj_res product(Tensor first, Rest... rest) {
  using Owner =
      std::unique_ptr<torchlean_cuda_buffer, decltype(&torchlean_cuda_buffer_drop_unboxed)>;
  std::array<Owner, 1 + sizeof...(Rest)> owners{
      Owner(owned(std::move(first)), torchlean_cuda_buffer_drop_unboxed),
      Owner(owned(std::move(rest)), torchlean_cuda_buffer_drop_unboxed)...};
  auto out = torchlean_cuda_buffer_box(owners.back().release());
  for (auto i = owners.size() - 1; i-- > 0;)
    out = cons(torchlean_cuda_buffer_box(owners[i].release()), out);
  return out;
}

}  // namespace torchlean
