// Buffers: the Lean handles and their ownership counters, dtypes, transfers between the host and
// the device, constructors and copies.
#include "torchlean_libtorch.h"
#include "replay.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace torchlean {

// An uninitialized vector of `size` entries of `dtype` in pinned host memory.
Tensor pinned_host(int64_t size, ScalarType dtype) {
  const int64_t stride = 1;
  AtenTensorHandle handle = nullptr;
  check(aoti_torch_empty_strided_pinned(1, &size, &stride, code(dtype),
                                        aoti_torch_device_type_cpu(), 0, &handle));
  return Tensor(handle);
}

}  // namespace torchlean

namespace {

using namespace torchlean;

struct Counter {
  std::atomic<uint64_t> live{0}, peak{0}, created{0}, retired{0};

  void add(uint64_t amount) {
    created.fetch_add(1, std::memory_order_relaxed);
    const uint64_t next = live.fetch_add(amount, std::memory_order_relaxed) + amount;
    uint64_t previous = peak.load(std::memory_order_relaxed);
    while (previous < next &&
           !peak.compare_exchange_weak(previous, next, std::memory_order_relaxed)) {}
  }

  void remove(uint64_t amount) {
    retired.fetch_add(1, std::memory_order_relaxed);
    live.fetch_sub(amount, std::memory_order_relaxed);
  }
};

// Logical ownership counters charge every nonempty boxed buffer its logical bytes, so storage that
// several buffers share counts once for each; ATen temporaries are not counted.
// The separate upstream allocator counters include storage allocated inside ATen kernels.
Counter payloads;
Counter wrappers;

// The bytes of `x`'s elements.
size_t nbytes(const Tensor& x) {
  return static_cast<size_t>(x.numel()) * static_cast<size_t>(x.element_size());
}

// Drop the handle's storage ownership; `release_data` also notifies a replay region holding it
// (`replay::forget`).
bool drop_data(torchlean_cuda_buffer* buffer) {
  if (!buffer || !buffer->tensor) return false;
  const size_t size = buffer->size;
  const size_t bytes = nbytes(*buffer->tensor);
  buffer->tensor.reset();
  buffer->size = 0;
  if (size != 0) payloads.remove(bytes);
  return size != 0;
}

bool release_data(torchlean_cuda_buffer* buffer) {
  if (!buffer) return false;
  if (buffer->replay_epoch.load(std::memory_order_relaxed)) torchlean::replay::forget(buffer);
  return drop_data(buffer);
}

void finalize(void* pointer) {
  auto* buffer = static_cast<torchlean_cuda_buffer*>(pointer);
  if (!buffer) return;
  release_data(buffer);
  if (buffer->format) lean_dec(buffer->format);
  delete buffer;
  wrappers.remove(1);
}

void foreach_reference(void* pointer, b_lean_obj_arg visitor) {
  auto* buffer = static_cast<torchlean_cuda_buffer*>(pointer);
  if (buffer && buffer->format) {
    lean_inc(visitor);
    lean_inc(buffer->format);
    lean_dec(lean_apply_1(visitor, buffer->format));
  }
}

lean_external_class* buffer_class() {
  static lean_external_class* result =
      lean_register_external_class(finalize, foreach_reference);
  return result;
}

int64_t signed_bits(uint64_t value) {
  int64_t result;
  std::memcpy(&result, &value, sizeof(result));
  return result;
}

Tensor shift_right(const Tensor& value, int64_t amount) {
  // ATen int64 shifts are arithmetic; masking recovers the unsigned SplitMix shift.
  const auto mask = static_cast<int64_t>(UINT64_MAX >> amount);
  return aten<"bitwise_and.Tensor">(
      aten<"bitwise_right_shift.Tensor">(value, scalar_for(value, amount)),
      scalar_for(value, mask));
}

// `key` is one Long entry on the device: the draws of other keys run the same kernels.
Tensor splitmix_draws(uint32_t n, const Tensor& key) {
  const auto counter = arange(static_cast<int64_t>(n), torchlean::options().dtype(kLong));
  auto value =
      add(counter, add(key, scalar_for(key, signed_bits(UINT64_C(0x9e3779b97f4a7c15)))));
  value = aten<"mul.Tensor">(aten<"bitwise_xor.Tensor">(value, shift_right(value, 30)),
                             scalar_for(value, signed_bits(UINT64_C(0xbf58476d1ce4e5b9))));
  value = aten<"mul.Tensor">(aten<"bitwise_xor.Tensor">(value, shift_right(value, 27)),
                             scalar_for(value, signed_bits(UINT64_C(0x94d049bb133111eb))));
  return aten<"bitwise_and.Tensor">(aten<"bitwise_xor.Tensor">(value, shift_right(value, 31)),
                                    scalar_for(value, INT64_C(0xffffffff)));
}

// Draws on the grid `u / 2^32`, each rounded once to `dtype`.
Tensor uniform(uint32_t n, const Tensor& key, ScalarType dtype) {
  const auto draws = aten<"to.dtype">(splitmix_draws(n, key), kDouble);
  return narrowed(aten<"div.Tensor">(draws, scalar_for(draws, 4294967296.0)), dtype);
}

Tensor bernoulli(uint32_t n, double probability, const Tensor& key, ScalarType dtype) {
  const double p = rounded(probability, dtype);
  if (!(p > 0.0)) return aten<"zeros">({n}, torchlean::options().dtype(dtype));
  if (!(1.0 > p)) return aten<"ones">({n}, torchlean::options().dtype(dtype));
  const auto draws = uniform(n, key, dtype);
  return aten<"to.dtype">(aten<"lt.Tensor">(draws, scalar_for(draws, p)), dtype);
}

Tensor upload(b_lean_obj_arg object, ScalarType dtype) {
  const size_t n = lean_sarray_size(object);
  TORCHLEAN_CHECK(n <= INT64_MAX, "LibTorch upload: input is too large");
  if (n == 0) return aten<"empty.memory_format">({0}, torchlean::options().dtype(dtype));
  const auto size = static_cast<int64_t>(n);
  // The values are copied into pinned memory before Lean can release or mutate the borrowed
  // host array. The transfer from there does not block the host: ATen's caching host allocator
  // keeps the pinned block until the copy has run on the current stream.
  // A replay being captured copies from its own pinned buffer, which each replay fills.
  if (auto* staging = torchlean::replay::staging(object, dtype, n)) {
    auto out = aten<"empty.memory_format">({size}, torchlean::options().dtype(dtype));
    copy_from_host(out, staging->const_data_ptr());
    return out;
  }
  auto pinned = pinned_host(size, dtype);
  torchlean::stage(object, dtype, pinned);
  torchlean::profiler::counts.upload_bytes += torchlean::byte_size(pinned);
  return aten<"to.dtype_layout">(pinned, tensor_options{}.device(torchlean::device()), true, true);
}

// A draw's key on the device, one Long entry `high * 2^32 + low` (modulo 2^64), from the halves
// `[high, low]` of a `FloatArray`. The halves go through `upload`, so a replay copies each call's
// key in, as it does an upload's values, and compares only that there are two.
Tensor device_key(b_lean_obj_arg halves) {
  TORCHLEAN_CHECK(lean_sarray_size(halves) == 2, "LibTorch random draw: a key has two halves");
  const auto words = upload(halves, kLong);
  return add(aten<"mul.Tensor">(aten<"narrow">(words, 0, 0, 1),
                                scalar_for(words, INT64_C(1) << 32)),
             aten<"narrow">(words, 0, 1, 1));
}

lean_obj_res download(b_lean_obj_arg object) {
  const auto* buffer = torchlean_cuda_buffer_unbox(object);
  std::optional<Tensor> host;
  if (buffer->size != 0) host = host_copy(torchlean::tensor(object), kDouble);
  lean_object* out = lean_mk_empty_float_array(lean_box(buffer->size));
  lean_sarray_set_size(out, buffer->size);
  if (buffer->size != 0)
    std::memcpy(lean_float_array_cptr(out), host->const_data_ptr<double>(),
                checked_mul_size(buffer->size, sizeof(double), "FloatArray size overflow"));
  return out;
}

Tensor upload_bytes(b_lean_obj_arg object, ScalarType dtype, ScalarType source_dtype) {
  const auto host =
      host_words(object, source_dtype, "checkpoint payload length does not match its dtype");
  if (sixteen_bit(dtype)) {
    const auto narrow = narrowed(host, dtype);
    torchlean::profiler::counts.upload_bytes += torchlean::byte_size(narrow);
    return aten<"to.dtype_layout">(narrow, tensor_options{}.device(torchlean::device()), false,
                                   true);
  }
  return device_copy(host, dtype);
}

lean_obj_res download_bytes(b_lean_obj_arg object, ScalarType dtype) {
  const auto* buffer = torchlean_cuda_buffer_unbox(object);
  if (buffer->size == 0) return lean_alloc_sarray(1, 0, 0);
  return word_bytes(torchlean::tensor(object), dtype);
}

}  // namespace

namespace torchlean {

// Lean's `Dtype` constructor index: binary32, binary64, encoded (never a native tensor), binary16,
// bfloat16.
ScalarType scalar_type(uint8_t dtype) {
  switch (dtype) {
    case 0: return kFloat;
    case 1: return kDouble;
    case 3: return kHalf;
    case 4: return kBFloat16;
    default: fail("LibTorch: unsupported buffer dtype");
  }
}

bool sixteen_bit(ScalarType dtype) { return dtype == kHalf || dtype == kBFloat16; }

// The real dtypes a native buffer can hold.
bool native_real(ScalarType dtype) {
  return dtype == kFloat || dtype == kDouble || sixteen_bit(dtype);
}

// The Lean `Dtype` constructor index of a native buffer's dtype, inverse to `scalar_type`.
uint8_t dtype_code(ScalarType dtype) {
  switch (dtype) {
    case kFloat: return 0;
    case kDouble: return 1;
    case kHalf: return 3;
    case kBFloat16: return 4;
    default: fail("LibTorch: buffer holds an unsupported dtype");
  }
}

// The smallest positive normal value and the largest finite value of a native real dtype.
double min_normal(ScalarType dtype) {
  switch (dtype) {
    case kFloat: return std::numeric_limits<float>::min();
    case kHalf: return std::ldexp(1.0, -14);
    case kBFloat16: return std::ldexp(1.0, -126);
    default: return std::numeric_limits<double>::min();
  }
}

double max_finite(ScalarType dtype) {
  switch (dtype) {
    case kFloat: return std::numeric_limits<float>::max();
    case kHalf: return 65504.0;
    case kBFloat16: return std::ldexp(255.0, 120);
    default: return std::numeric_limits<double>::max();
  }
}

// Convert a tensor to `dtype`, rounding binary64 entries once. ATen narrows binary64 to binary16
// and bfloat16 through binary32, which rounds twice. Rounding the binary32 step to odd instead
// (keep an inexact result's last bit set) makes the second rounding give the correctly rounded
// value, since binary32 has at least two more bits than either format.
Tensor host_words(b_lean_obj_arg bytes, ScalarType dtype, const char* what) {
  const size_t total = lean_sarray_size(bytes);
  const size_t width = element_size(dtype);
  TORCHLEAN_CHECK(total % width == 0 && total / width <= INT64_MAX, what);
  auto host = aten<"empty.memory_format">({static_cast<int64_t>(total / width)},
                                          tensor_options{dtype, Device(kCPU)});
  if (total) std::memcpy(host.mutable_data_ptr(), lean_sarray_cptr(bytes), total);
  return host;
}

lean_obj_res word_bytes(const Tensor& x, std::optional<ScalarType> dtype) {
  const auto host = host_copy(x, dtype);
  const size_t total = checked_mul_size(static_cast<size_t>(host.numel()),
                                        element_size(host.scalar_type()), "byte size overflow");
  lean_object* out = lean_alloc_sarray(1, total, total);
  if (total) std::memcpy(lean_sarray_cptr(out), host.const_data_ptr(), total);
  return out;
}

Tensor narrowed(const Tensor& value, ScalarType dtype) {
  if (value.scalar_type() != kDouble || !sixteen_bit(dtype)) return aten<"to.dtype">(value, dtype);
  const auto single = aten<"contiguous">(aten<"to.dtype">(value, kFloat));
  const auto back = aten<"to.dtype">(single, kDouble);
  const auto word = aten<"view.dtype">(single, kInt);
  const auto inexact = aten<"logical_and">(aten<"ne.Tensor">(back, value),
                                           aten<"logical_not">(aten<"isnan">(value)));
  const auto even = aten<"eq.Tensor">(
      aten<"bitwise_and.Tensor">(word, scalar_for(word, std::int64_t{1})),
      scalar_for(word, std::int64_t{0}));
  // The neighbour toward the exact value: one word up in magnitude, or one down.
  const auto step = where(aten<"lt.Tensor">(aten<"abs">(back), aten<"abs">(value)),
                                       aten<"ones_like">(word), full_like(word, std::int64_t{-1}));
  const auto odd = where(aten<"logical_and">(inexact, even), add(word, step), word);
  return aten<"to.dtype">(aten<"view.dtype">(odd, kFloat), dtype);
}

// A buffer's tensor never requires gradients: the bridge never requests them, the entry points
// other than `of_handle` compute in no-grad mode, and the native tests check what they box.
Tensor tensor(b_lean_obj_arg object) {
  const auto* buffer = torchlean_cuda_buffer_unbox(object);
  TORCHLEAN_CHECK(buffer->tensor.has_value(), "LibTorch: buffer has been released");
  const auto& value = *buffer->tensor;
  TORCHLEAN_CHECK(value.is_cuda() && native_real(value.scalar_type()),
                  "LibTorch: expected a CUDA real buffer");
  TORCHLEAN_CHECK(value.numel() == static_cast<int64_t>(buffer->size),
                  "LibTorch: buffer size disagrees with storage");
  on(value);
  return value;
}

// `value` as one contiguous run; a tensor that already is one is kept as it is.
Tensor run_of(Tensor value) {
  if (value.dim() == 1 && value.is_contiguous()) return value;
  return aten<"contiguous">(aten<"reshape">(value, {-1}));
}

// The scalar count of a new buffer. `owned` and `encoded`, which make every buffer, reject a count
// that the `UInt32` of `Buffer.size` cannot represent.
size_t tape_count(uint64_t count) {
  TORCHLEAN_CHECK(count <= UINT32_MAX, "LibTorch: buffer scalar count exceeds UInt32");
  return static_cast<size_t>(count);
}

torchlean_cuda_buffer* owned(Tensor value) {
  TORCHLEAN_CHECK(value.defined() && value.is_cuda() && native_real(value.scalar_type()),
                  "LibTorch: expected a CUDA real result");
  auto buffer = std::make_unique<torchlean_cuda_buffer>();
  buffer->tensor = run_of(std::move(value));
  buffer->size = tape_count(static_cast<uint64_t>(buffer->tensor->numel()));
  const auto bytes = checked_mul_size(buffer->size, buffer->tensor->element_size(),
                                      "LibTorch buffer byte size overflow");
  if (buffer->size != 0) payloads.add(bytes);
  return buffer.release();
}

lean_obj_res box(Tensor value) {
  return torchlean_cuda_buffer_box(owned(std::move(value)));
}

lean_obj_res encoded(Tensor value, b_lean_obj_arg format, size_t width) {
  TORCHLEAN_CHECK(value.is_cuda() && value.scalar_type() == kByte && width > 0 &&
                  value.numel() % width == 0, "encoded buffer: invalid storage extent");
  const size_t count = tape_count(static_cast<uint64_t>(value.numel()) / width);
  auto buffer = std::make_unique<torchlean_cuda_buffer>();
  buffer->tensor = run_of(std::move(value));
  buffer->size = count;
  buffer->width = width;
  buffer->format = format;
  lean_inc(format);
  if (buffer->size) payloads.add(nbytes(*buffer->tensor));
  return torchlean_cuda_buffer_box(buffer.release());
}

bool same_format(b_lean_obj_arg x, b_lean_obj_arg y) {
  if (x == nullptr || y == nullptr) return x == y;
  const unsigned fields = lean_ctor_num_objs(x);
  if (fields != lean_ctor_num_objs(y)) return false;
  for (unsigned i = 0; i < fields; ++i)
    if (!lean_nat_eq(lean_ctor_get(x, i), lean_ctor_get(y, i))) return false;
  const unsigned encoding = fields * sizeof(void*);
  return lean_ctor_get_uint8(x, encoding) == lean_ctor_get_uint8(y, encoding);
}

bool is_buffer(b_lean_obj_arg object) {
  return !lean_is_scalar(object) && lean_is_external(object) &&
         lean_get_external_class(object) == buffer_class();
}

lean_obj_res box_as(Tensor value, lean_object* format, size_t width) {
  return format ? encoded(std::move(value), format, width) : box(std::move(value));
}

void stage(b_lean_obj_arg object, ScalarType dtype, Tensor& into) {
  const auto host = host_view(lean_float_array_cptr(object),
                              static_cast<int64_t>(lean_sarray_size(object)), kDouble);
  // The 16-bit formats round once on the host and copy two bytes per value; binary32 rounds to
  // nearest on the host.
  if (sixteen_bit(dtype)) aten<"copy_">(into, narrowed(host, dtype));
  else aten<"copy_">(into, host);
}

void drop(torchlean_cuda_buffer* buffer) { (void)drop_data(buffer); }

void poison(torchlean_cuda_buffer* buffer) {
  if (!buffer) return;
  const size_t size = buffer->size;
  (void)drop_data(buffer);
  buffer->size = size;
}

// The bytes of `run` for another buffer. A tensor that spans its whole storage is shared, and a
// copy would hold the same bytes at an address aligned like any allocation. Sharing is sound only
// under the backend's rule that no native operation writes into a buffer it is given
// (csrc/libtorch/README.md, docs/TRUST_BOUNDARIES.md), which every export must keep. Part of a
// larger allocation is copied, so the new buffer neither keeps that allocation alive nor reads at
// an offset, which ATen's vectorized reductions split differently.
Tensor share(const Tensor& run) {
  int64_t storage_bytes = 0;
  check(aoti_torch_get_storage_size(run.get(), &storage_bytes));
  if (run.storage_offset() == 0 && nbytes(run) == static_cast<size_t>(storage_bytes)) return run;
  return aten<"clone">(run);
}

}  // namespace torchlean

extern "C" torchlean_cuda_buffer* torchlean_cuda_buffer_unbox(b_lean_obj_arg object) {
  torchlean::require(lean_is_external(object), "LibTorch: expected an external buffer");
  TORCHLEAN_CHECK(lean_get_external_class(object) == buffer_class(),
                  "LibTorch: external object is not a tensor buffer");
  return static_cast<torchlean_cuda_buffer*>(lean_get_external_data(object));
}

extern "C" lean_obj_res torchlean_cuda_buffer_box(torchlean_cuda_buffer* buffer) {
  auto* result = lean_alloc_external(buffer_class(), buffer);
  wrappers.add(1);
  return result;
}

extern "C" void torchlean_cuda_buffer_drop_unboxed(torchlean_cuda_buffer* buffer) {
  if (!buffer) return;
  release_data(buffer);
  if (buffer->format) lean_dec(buffer->format);
  delete buffer;
}

// Ownership counters are relaxed atomic loads, so reading them never initializes CUDA.
#define TORCHLEAN_COUNTER(NAME, VALUE)                                             \
  extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_##NAME() {                     \
    return lean_io_result_mk_ok(                                                   \
        lean_box_uint64((VALUE).load(std::memory_order_relaxed)));                 \
  }
TORCHLEAN_COUNTER(allocator_live_bytes, payloads.live)
TORCHLEAN_COUNTER(allocator_peak_bytes, payloads.peak)
TORCHLEAN_COUNTER(allocator_alloc_count, payloads.created)
TORCHLEAN_COUNTER(allocator_free_count, payloads.retired)
TORCHLEAN_COUNTER(wrapper_live_count, wrappers.live)
TORCHLEAN_COUNTER(wrapper_peak_count, wrappers.peak)
TORCHLEAN_COUNTER(wrapper_alloc_count, wrappers.created)
TORCHLEAN_COUNTER(wrapper_finalize_count, wrappers.retired)
#undef TORCHLEAN_COUNTER

// The count fits: `tape_count` checked it when the buffer was made.
extern "C" LEAN_EXPORT uint32_t torchlean_cuda_buffer_size(b_lean_obj_arg object) {
  return static_cast<uint32_t>(torchlean_cuda_buffer_unbox(object)->size);
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_size_io(b_lean_obj_arg object) {
  return lean_io_result_mk_ok(lean_box_uint32(torchlean_cuda_buffer_size(object)));
}

extern "C" LEAN_EXPORT uint32_t torchlean_cuda_buffer_release(b_lean_obj_arg object) {
  return release_data(torchlean_cuda_buffer_unbox(object)) ? 1 : 0;
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_release_io(
    b_lean_obj_arg object) {
  return lean_io_result_mk_ok(lean_box_uint32(torchlean_cuda_buffer_release(object)));
}

// For native tests built against ATen (`torchlean_libtorch.h`).
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_of_handle(AtenTensorHandle handle) {
  return torchlean::box(Tensor(handle));
}

// The handle stays valid while the buffer is live: the tensor returned here shares it.
extern "C" LEAN_EXPORT AtenTensorHandle torchlean_cuda_buffer_handle(b_lean_obj_arg object) {
  return torchlean::tensor(object).get();
}

// Parentheses keep argument lists intact while expanding the signature macros.
#define TORCHLEAN_ARGUMENTS(...) __VA_ARGS__
#define TORCHLEAN_CONSTRUCTOR(NAME, PARAMETERS, ARGUMENTS, EXPRESSION)              \
  extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_##NAME PARAMETERS {     \
    TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_##NAME, TORCHLEAN_ARGUMENTS ARGUMENTS);  \
    return torchlean::invoke([&] { return torchlean::box(EXPRESSION); });             \
  }                                                                               \
  extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_##NAME##_io PARAMETERS { \
    TORCHLEAN_REPLAYABLE_IO(torchlean_cuda_buffer_##NAME##_io, TORCHLEAN_ARGUMENTS ARGUMENTS); \
    return io([&] { return torchlean::box(EXPRESSION); });                            \
  }
TORCHLEAN_CONSTRUCTOR(zeros, (uint32_t n, uint8_t dtype), (n, dtype),
                     aten<"zeros">({n}, torchlean::options().dtype(scalar_type(dtype))))
TORCHLEAN_CONSTRUCTOR(full, (uint32_t n, double v, uint8_t dtype), (n, v, dtype),
                     full({n}, rounded(v, scalar_type(dtype)),
                          torchlean::options().dtype(scalar_type(dtype))))
TORCHLEAN_CONSTRUCTOR(of_float_array, (b_lean_obj_arg object, uint8_t dtype), (object, dtype),
                     upload(object, scalar_type(dtype)))
#undef TORCHLEAN_CONSTRUCTOR
#undef TORCHLEAN_ARGUMENTS

// The key comes as its halves (`device_key`), uploaded also where a mask needs no draw (`p` at
// most 0 or at least 1): a replay compares a host array that a call does not upload by its values.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_rand_uniform_io(
    uint32_t n, b_lean_obj_arg key, uint8_t dtype) {
  TORCHLEAN_REPLAYABLE_IO(torchlean_cuda_buffer_rand_uniform_io, n, key, dtype);
  return io([&] { return torchlean::box(uniform(n, device_key(key), scalar_type(dtype))); });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_bernoulli_mask_io(
    uint32_t n, double p, b_lean_obj_arg key, uint8_t dtype) {
  TORCHLEAN_REPLAYABLE_IO(torchlean_cuda_buffer_bernoulli_mask_io, n, p, key, dtype);
  return io([&] { return torchlean::box(bernoulli(n, p, device_key(key), scalar_type(dtype))); });
}

extern "C" LEAN_EXPORT uint8_t torchlean_cuda_buffer_dtype(b_lean_obj_arg object) {
  TORCHLEAN_REPLAY_NEUTRAL;
  return torchlean::invoke([&]() -> uint8_t {
    const auto* buffer = torchlean_cuda_buffer_unbox(object);
    if (buffer->format) {
      TORCHLEAN_CHECK(buffer->tensor.has_value(), "encoded buffer: released handle");
      return 2;
    }
    return dtype_code(torchlean::tensor(object).scalar_type());
  });
}

// The CUDA device that holds a buffer's storage.
extern "C" LEAN_EXPORT uint32_t torchlean_cuda_buffer_device(b_lean_obj_arg object) {
  TORCHLEAN_REPLAY_NEUTRAL;
  return torchlean::invoke([&]() -> uint32_t {
    const auto* buffer = torchlean_cuda_buffer_unbox(object);
    TORCHLEAN_CHECK(buffer->tensor.has_value(), "device: released buffer");
    return static_cast<uint32_t>(buffer->tensor->get_device_index());
  });
}

namespace {

// Whether a buffer's values are copied between devices to reach CUDA device `index`.
bool crosses(b_lean_obj_arg object, uint32_t index) {
  const auto* buffer = torchlean_cuda_buffer_unbox(object);
  return buffer->tensor && buffer->tensor->get_device_index() != static_cast<int32_t>(index);
}

}  // namespace

// The buffer's values on CUDA device `index`, in the same dtype or format: the buffer's own bytes
// when it is there already (`share`), else a copy of them made by ATen's copy between devices,
// which does no arithmetic. The copy is an island of a replay region, as it works on both devices'
// current streams.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_to_device(
    b_lean_obj_arg object, uint32_t index) {
  TORCHLEAN_REPLAY_CALL(false, crosses(object, index), torchlean_cuda_buffer_to_device, object,
                        index);
  return torchlean::invoke([&] {
    TORCHLEAN_CHECK(index < static_cast<uint32_t>(device_count()),
                    "toDevice: CUDA device ", index, " does not exist");
    const auto* buffer = torchlean_cuda_buffer_unbox(object);
    TORCHLEAN_CHECK(buffer->tensor.has_value(), "toDevice: released buffer");
    const auto& source = *buffer->tensor;
    const auto target = static_cast<int32_t>(index);
    auto value = source.get_device_index() == target
        ? torchlean::share(source)
        : aten<"to.dtype_layout">(source, tensor_options{}.device(Device(kCUDA, target)),
                                  /*non_blocking=*/false, /*copy=*/true);
    return buffer->format ? torchlean::encoded(value, buffer->format, buffer->width)
                          : torchlean::box(value);
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_fail(b_lean_obj_arg message) {
  return torchlean::invoke([&]() -> lean_obj_res {
    fail(lean_string_cstr(message));
  });
}

namespace {

// `count` zeros in the complete scalar format of `reference`.
lean_obj_res zeros_like(b_lean_obj_arg reference, uint32_t count) {
  auto* buffer = torchlean_cuda_buffer_unbox(reference);
  TORCHLEAN_CHECK(buffer->tensor.has_value(), "zeros: released buffer");
  const uint64_t width = buffer->format ? buffer->width : 1;
  TORCHLEAN_CHECK(width > 0 && count <= INT64_MAX / width, "zeros: invalid extent");
  auto value = aten<"zeros">({static_cast<int64_t>(count * width)},
                             torchlean::options(*buffer->tensor));
  return buffer->format ? torchlean::encoded(value, buffer->format, width) : torchlean::box(value);
}

}  // namespace

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_zeros_like(
    b_lean_obj_arg reference, uint32_t count) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_zeros_like, reference, count);
  return torchlean::invoke([&] { return zeros_like(reference, count); });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_zeros_like_io(
    b_lean_obj_arg reference, uint32_t count) {
  TORCHLEAN_REPLAYABLE_IO(torchlean_cuda_buffer_zeros_like_io, reference, count);
  return io([&] { return zeros_like(reference, count); });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_copy(b_lean_obj_arg reference) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_copy, reference);
  return torchlean::invoke([&] {
    auto* buffer = torchlean_cuda_buffer_unbox(reference);
    TORCHLEAN_CHECK(buffer->tensor.has_value(), "copy: released buffer");
    auto value = torchlean::share(*buffer->tensor);
    return buffer->format ? torchlean::encoded(value, buffer->format, buffer->width)
                          : torchlean::box(value);
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_duplicate(b_lean_obj_arg reference) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_duplicate, reference);
  return torchlean::invoke([&] {
    auto* buffer = torchlean_cuda_buffer_unbox(reference);
    TORCHLEAN_CHECK(buffer->tensor.has_value(), "duplicate: released buffer");
    const auto value = torchlean::share(*buffer->tensor);
    auto* result = lean_alloc_ctor(0, 2, 0);
    for (unsigned i = 0; i < 2; ++i)
      lean_ctor_set(result, i, buffer->format
        ? torchlean::encoded(value, buffer->format, buffer->width) : torchlean::box(value));
    return result;
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_to_float_array(b_lean_obj_arg object) {
  TORCHLEAN_ISLAND(torchlean_cuda_buffer_to_float_array, object);
  return torchlean::invoke([&] { return download(object); });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_to_float_array_io(b_lean_obj_arg object) {
  TORCHLEAN_ISLAND_IO(torchlean_cuda_buffer_to_float_array_io, object);
  return io([&] { return download(object); });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_format(b_lean_obj_arg object) {
  auto* buffer = torchlean_cuda_buffer_unbox(object);
  if (!buffer->format) return lean_box(0);
  auto* result = lean_alloc_ctor(1, 1, 0);
  lean_inc(buffer->format);
  lean_ctor_set(result, 0, buffer->format);
  return result;
}

namespace {

// A new encoded buffer of the complete words `bytes` of `width` bytes in `format`.
lean_obj_res upload_encoded(b_lean_obj_arg bytes, b_lean_obj_arg format, uint64_t width) {
  TORCHLEAN_CHECK(width && lean_sarray_size(bytes) % width == 0,
                  "encoded buffer: truncated scalar word");
  return torchlean::encoded(upload_bytes(bytes, kByte, kByte), format, width);
}

// The complete words of an encoded buffer, signed zeros and exceptional encodings included.
// With `width` set, a buffer stored in words of another width is rejected, empty or not, as the
// configured kernels reject it.
lean_obj_res download_encoded(b_lean_obj_arg object, std::optional<uint64_t> width = {}) {
  auto* buffer = torchlean_cuda_buffer_unbox(object);
  TORCHLEAN_CHECK(buffer->format && buffer->tensor, "encoded buffer: invalid handle");
  TORCHLEAN_CHECK(!width || buffer->width == *width,
                  "encoded buffer: incompatible input storage");
  return word_bytes(*buffer->tensor);
}

}  // namespace

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_of_encoded_io(
    b_lean_obj_arg bytes, b_lean_obj_arg format, uint64_t width) {
  return io([&] { return upload_encoded(bytes, format, width); });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_to_encoded_io(
    b_lean_obj_arg object) {
  return io([&] { return download_encoded(object); });
}

// The pure forms, for the host arithmetic of configured formats. Not replayable: a region that
// reaches either goes on call by call.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_of_encoded(
    b_lean_obj_arg bytes, b_lean_obj_arg format, uint64_t width) {
  return torchlean::invoke([&] { return upload_encoded(bytes, format, width); });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_to_encoded(
    b_lean_obj_arg object, uint64_t width) {
  return torchlean::invoke([&] { return download_encoded(object, width); });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_to_bytes_io(
    b_lean_obj_arg object, uint8_t dtype) {
  return io([&] { return download_bytes(object, scalar_type(dtype)); });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_of_bytes_io(
    b_lean_obj_arg object, uint8_t dtype, uint8_t source) {
  return io([&] {
    return torchlean::box(upload_bytes(object, scalar_type(dtype), scalar_type(source)));
  });
}

