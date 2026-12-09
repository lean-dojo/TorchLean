// Matrix products on CUDA buffers.
//
// The file has three parts. The first is the cache of kernel sources for the reproducible product,
// whose CUDA kernel Lean generates (`TorchLean.Kernel.Matmul`). The second is the batched product,
// computed either by that kernel or by ATen's `bmm`. The third is the scaled batched product,
// which also returns a range-loss flag: when the flag is set, Lean recomputes the product on the
// host from the original operands. In this file "replay" means that host recomputation. The flag
// is read on the host through `replay::guard`, so under the CUDA graph replay of `replay.h` it
// becomes a guard that the graph checks on the device.
#include "torchlean_libtorch.h"
#include "replay.h"

#include <cmath>
#include <limits>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>

namespace torchlean {

// The kernel-source cache of the reproducible product (`torchlean_libtorch.h`).
MatmulLaunch matmul_source(const std::string& owner, const std::string& key,
                           b_lean_obj_arg generate) {
  using Entry = std::pair<std::string, MatmulLaunch>;
  static std::mutex lock;
  // An LRU cache, most recently used first. It holds at most 1024 kernels and at most `bytes` of
  // keys and texts, except that the newest kernel is always kept; the least recently used kernel
  // is evicted first.
  constexpr size_t bytes = size_t{256} << 20;
  static std::list<Entry> order;
  static std::unordered_map<std::string, std::list<Entry>::iterator> found;
  static size_t held = 0;
  // The key starts with the owner's length, so distinct (owner, key) pairs give distinct keys.
  const auto entry = std::to_string(owner.size()) + " " + owner + " " + key;
  {
    std::lock_guard<std::mutex> guard(lock);
    if (auto it = found.find(entry); it != found.end()) {
      order.splice(order.begin(), order, it->second);
      return it->second->second;
    }
  }
  lean_inc(const_cast<lean_object*>(generate));
  struct Release {
    lean_object* launch;
    ~Release() { lean_dec(launch); }
  } launch{lean_apply_1(const_cast<lean_object*>(generate), lean_box(0))};
  // `Launch` has two object fields, the text and the inputs' extents (an array of boxed `UInt64`),
  // then three `UInt64` scalar fields, the thread count, the threads of a block and the output
  // entries, in declaration order.
  const auto scalars = 2 * sizeof(void*);
  MatmulLaunch source{kernel_text(string_of(lean_ctor_get(launch.launch, 0))),
                      lean_ctor_get_uint64(launch.launch, scalars),
                      lean_ctor_get_uint64(launch.launch, scalars + sizeof(uint64_t)),
                      lean_ctor_get_uint64(launch.launch, scalars + 2 * sizeof(uint64_t)),
                      {}};
  const auto need = lean_ctor_get(launch.launch, 1);
  for (size_t i = 0; i < lean_array_size(need); ++i)
    source.need.push_back(lean_unbox_uint64(lean_array_get_core(need, i)));
  std::lock_guard<std::mutex> guard(lock);
  if (found.find(entry) == found.end()) {
    held += entry.size() + source.kernel.text->size();
    order.push_front({entry, source});
    found[entry] = order.begin();
    while (order.size() > 1024 || (held > bytes && order.size() > 1)) {
      held -= order.back().first.size() + order.back().second.kernel.text->size();
      found.erase(order.back().first);
      order.pop_back();
    }
  }
  return source;
}

}  // namespace torchlean

namespace torchlean::operators {

namespace {

// Reproducible matrix product (`FloatLib.Numerics.BlockedDot.kernelEntry`). Entry (i, j) adds, left
// to right, the partial sums of the K-blocks [32 u, 32 u + 32), each partial a chain of fused
// multiply-adds from zero, so an entry is a function of its row of `a` and its column of `b` when
// the device computes as one arithmetic, which NaN payloads may not follow (IEEE 754 leaves open
// which of several input NaNs a result carries). The kernel is `source`, which Lean generates for
// these operands (`TorchLean.Kernel.Matmul.launch`): one thread per entry of the `[batch, m, p]`
// output, one per tile of entries (`TorchLean.Kernel.Matmul.Tiled`), or a block's lanes per tile
// staged through shared memory (`TorchLean.Kernel.Matmul.Staged`), in blocks of the launch's lanes,
// reading the flat storage of `a` and `b` through the address maps of the source.
Tensor rgemm(const MatmulLaunch& source, const Tensor& a, const Tensor& b,
             int64_t batch, int64_t m, int64_t p) {
  TORCHLEAN_CHECK(!sixteen_bit(a.scalar_type()) && !sixteen_bit(b.scalar_type()),
                  "rgemm: the reproducible matrix product supports binary32 and binary64 only; "
                  "binary16 and bfloat16 training must leave reproducibleMatmul off");
  TORCHLEAN_CHECK(a.scalar_type() == b.scalar_type() &&
                  (a.scalar_type() == kFloat || a.scalar_type() == kDouble),
                  "rgemm: operands must be binary32 or binary64 tensors of one dtype");
  TORCHLEAN_CHECK(source.kernel.text && !source.kernel.text->empty(),
                  "rgemm: no generated kernel for these operands");
  const auto count = element_count({batch, m, p});
  require(count <= UINT32_MAX, "rgemm: the product has more than 2^32 - 1 entries");
  std::vector<Tensor> inputs{aten<"reshape">(aten<"contiguous">(a), {-1}),
                             aten<"reshape">(aten<"contiguous">(b), {-1})};
  if (count == 0) return aten<"empty.memory_format">({batch, m, p}, options(a));
  // The output is allocated uninitialized: the kernel's threads store each of the source's `count`
  // entries once (`TorchLean.Kernel.Thread.Program.Owns`, `TorchLean.Kernel.Block.Program.Owns`)
  // when its guard passes, and a guard that rejects the inputs returns without storing. So the
  // launch checks the guard's extents here and fails instead.
  TORCHLEAN_CHECK(source.count == static_cast<uint64_t>(count) &&
                  source.need.size() == inputs.size(),
                  "rgemm: the generated kernel's output or inputs do not match the operands");
  for (size_t i = 0; i < inputs.size(); ++i)
    TORCHLEAN_CHECK(static_cast<uint64_t>(inputs[i].numel()) >= source.need[i],
                    "rgemm: input ", i, " holds fewer scalars than the kernel reads");
  // The kernel reads directly, and its guard checks the sizes above against the extents it reads,
  // once, before its body (`TorchLean.Kernel.Matmul.fits` and its tiled and staged companions), so
  // the launch skips the error-record readback.
  return aten<"view">(run_kernel(source.kernel, inputs, a.scalar_type(),
                                 static_cast<uint64_t>(count), 1, false, source.threads,
                                 source.lanes),
                      {batch, m, p});
}

// The operands of a batched product, after the checks every entry point makes before its empty
// batch returns: transpose and shared flags of zero or one, the stored sizes `[batch, m, n]` and
// `[batch, n, p]`, with one matrix in place of `batch` for a shared operand, an output extent that
// fits, and one dtype.
std::pair<Tensor, Tensor> bmm_operands(b_lean_obj_arg first, b_lean_obj_arg second,
                                       uint32_t batch, uint32_t m, uint32_t n, uint32_t p,
                                       uint32_t transposeA, uint32_t transposeB,
                                       uint32_t sharedA = 0, uint32_t sharedB = 0) {
  require(transposeA <= 1 && transposeB <= 1,
          "batched product: transpose flag must be zero or one");
  require(sharedA <= 1 && sharedB <= 1, "batched product: shared flag must be zero or one");
  auto first_value = tensor(first);
  auto second_value = tensor(second);
  require_size(first_value, {sharedA ? 1 : batch, m, n});
  require_size(second_value, {sharedB ? 1 : batch, n, p});
  element_count({batch, m, p});
  require(first_value.scalar_type() == second_value.scalar_type(),
          "batched product: dtype mismatch");
  return {std::move(first_value), std::move(second_value)};
}

// `stored` as the logical operand: its last two axes exchanged when `transposed`.
Tensor logical(const Tensor& stored, uint32_t transposed) {
  return transposed ? aten<"transpose.int">(stored, 1, 2) : stored;
}

// The batched product of the stored operands `a` (`[batch, m, n]`, or `[batch, n, m]` with
// `transposeA`) and `b` (`[batch, n, p]`, or `[batch, p, n]` with `transposeB`), where a shared
// operand (`sharedA`, `sharedB`) is one stored matrix, `[1, m, n]` for instance, that every product
// reads. With `reproducible`, `generate` gives the generated kernel of the reproducible product for
// these operands (`TorchLean.Kernel.Matmul.Problem.batched`, with an address step of zero from one
// matrix of a shared operand to the next), which reads the stored operands; otherwise the product
// is ATen's `bmm`, which reads a shared operand through a view of the batch with a zero stride.
// Neither path copies a shared operand here. Lean reads the setting once, and that read selects
// the path.
Tensor batched_product(uint8_t reproducible, b_lean_obj_arg generate, b_lean_obj_arg variant,
                       const Tensor& a, const Tensor& b, uint32_t batch, uint32_t m,
                       uint32_t n, uint32_t p, uint32_t transposeA, uint32_t transposeB,
                       uint32_t sharedA = 0, uint32_t sharedB = 0) {
  if (reproducible) {
    // The kernel of a product with a shared operand reads other addresses, so it has a key of
    // its own.
    const auto shared = sharedA || sharedB ? " shared " + std::to_string(sharedA) + " " +
                                                 std::to_string(sharedB)
                                           : std::string();
    const auto source = matmul_source(
        "torchlean", "batched " + string_of(variant) + " " +
            std::to_string(static_cast<int>(a.scalar_type())) + " " +
            std::to_string(batch) + " " + std::to_string(m) + " " + std::to_string(n) + " " +
            std::to_string(p) + " " + std::to_string(transposeA) + " " +
            std::to_string(transposeB) + shared,
        generate);
    return rgemm(source, a, b, batch, m, p);
  }
  // A shared operand's one matrix, viewed as `batch` matrices.
  const auto each = [&](const Tensor& stored, uint32_t is_shared) {
    return is_shared ? aten<"expand">(stored, {batch, stored.size(1), stored.size(2)}) : stored;
  };
  return aten<"bmm">(logical(each(a, sharedA), transposeA), logical(each(b, sharedB), transposeB));
}

// `scale` times the batched product, and the range-loss flag under which Lean recomputes it on the
// host from the original operands. The product is `batched_product`'s: the reproducible kernel
// when `reproducible` is set, else ATen's `bmm`. The flag is a Boolean tensor of shape `[]` for the
// whole batch or, with `each_product`, of shape `[batch]`, where each entry reads only its own
// product's operands and result. The caller still has to gate it by the finiteness of `scale`.
//
// The flag is conservative. It is set when any of these holds, a "tiny" value being one below the
// least normal magnitude of the dtype, zero included:
// - the product of the least nonzero magnitudes of the operands is below the least normal
//   magnitude, or the product of their greatest magnitudes exceeds the greatest finite value;
// - for 0 < |scale| < 1, scaling makes a nonzero operand entry tiny;
// - otherwise, the unscaled product has a nonfinite entry, or a tiny entry whose row of `a` and
//   column of `b` each have a nonzero entry;
// - the scaled result has a nonfinite entry, or such a tiny entry.
// It is cleared when an operand has a nonfinite entry, so that the native result is kept.
struct ScaledProduct {
  Tensor value;
  Tensor risky;
};

ScaledProduct scaled_product(uint8_t reproducible, b_lean_obj_arg generate,
                             b_lean_obj_arg variant, const Tensor& first_value,
                             const Tensor& second_value, uint32_t batch, uint32_t m, uint32_t n,
                             uint32_t p, uint32_t transposeA, uint32_t transposeB, double scale,
                             bool each_product) {
  auto storedA = transposeA ? aten<"reshape">(first_value, {batch, n, m})
                            : aten<"reshape">(first_value, {batch, m, n});
  auto storedB = transposeB ? aten<"reshape">(second_value, {batch, p, n})
                            : aten<"reshape">(second_value, {batch, n, p});
  // The product of the logical operands: ATen's `bmm` on them, or the reproducible kernel on
  // their stored layouts.
  const auto product = [&](const Tensor& left, const Tensor& right) {
    if (!reproducible) return aten<"bmm">(left, right);
    return batched_product(reproducible, generate, variant, logical(left, transposeA),
                           logical(right, transposeB), batch, m, n, p, transposeA, transposeB);
  };
  auto a = logical(storedA, transposeA);
  auto b = logical(storedB, transposeB);
  const auto minimum = min_normal(a.scalar_type());
  const auto maximum = max_finite(a.scalar_type());
  const auto nonzero = [](const Tensor& t) {
    return aten<"ne.Tensor">(t, scalar_for(t, std::int64_t{0}));
  };
  // Whether |t| is below the least normal magnitude of the dtype.
  const auto tiny = [&](const Tensor& t) {
    return aten<"lt.Tensor">(aten<"abs">(t), scalar_for(t, minimum));
  };
  // Whether an entry of `t` is set: over the batch, or for each product over its slice of `t`.
  const auto any = [&](const Tensor& t) {
    if (!each_product) return aten<"any">(t);
    return aten<"any.dim">(aten<"reshape">(t, {batch, t.numel() / batch}), 1, false);
  };
  // The least and greatest entry of `[batch, rows, cols]` `t`, over the batch or for each product.
  const auto least_of = [&](const Tensor& t) {
    return each_product ? aten<"amin">(t, {1, 2}) : aten<"amin">(t);
  };
  const auto most_of = [&](const Tensor& t) {
    return each_product ? aten<"amax">(t, {1, 2}) : aten<"amax">(t);
  };
  auto risky = each_product ? aten<"zeros">({batch}, options(a).dtype(kBool))
                            : aten<"zeros">({}, options(a).dtype(kBool));
  if (a.numel() != 0 && b.numel() != 0) {
    const auto abs_a = aten<"abs">(a);
    const auto abs_b = aten<"abs">(b);
    const auto least_a = least_of(where(nonzero(abs_a), abs_a,
        full_like(abs_a, std::numeric_limits<double>::infinity())));
    const auto least_b = least_of(where(nonzero(abs_b), abs_b,
        full_like(abs_b, std::numeric_limits<double>::infinity())));
    // These bounds are conservative: they may flag the product because of two magnitudes that
    // never meet in one contraction. They also catch products that round to zero before a growing
    // scale could recover them.
    const auto least = aten<"mul.Tensor">(least_a, least_b);
    const auto most = aten<"mul.Tensor">(most_of(abs_a), most_of(abs_b));
    risky = aten<"logical_or">(aten<"lt.Tensor">(least, scalar_for(least, minimum)),
                               aten<"gt.Tensor">(most, scalar_for(most, maximum)));
  }
  // An output entry whose row of `a` or column of `b` is all zero has no nonzero product to
  // recover, so zero padding alone does not force a host recomputation. An entry whose row and
  // column are nonzero but orthogonal is still flagged, conservatively.
  const auto contributes = aten<"logical_and">(aten<"any.dim">(nonzero(a), 2, true),
                                               aten<"any.dim">(nonzero(b), 1, true));
  std::optional<Tensor> value;
  if (scale != 0.0 && std::abs(scale) < 1.0) {
    // Split the scale between the operands: a power of two near sqrt(|scale|) on the left and the
    // remainder on the right. This avoids a rounded square root, and for a power-of-two scale it
    // introduces no rounding while the factors and the scaled operands are representable in the
    // dtype.
    int exponent = 0;
    std::frexp(scale, &exponent);
    const auto power = std::ldexp(1.0, exponent / 2);
    const auto left = aten<"mul.Tensor">(a, scalar_for(a, power));
    const auto right = aten<"mul.Tensor">(b, scalar_for(b, scale / power));
    // Zero counts as tiny: a nonzero original entry can underflow to zero before the
    // contraction.
    risky = aten<"logical_or">(risky, aten<"logical_or">(
        any(aten<"logical_and">(nonzero(a), tiny(left))),
        any(aten<"logical_and">(nonzero(b), tiny(right)))));
    value = product(left, right);
  } else {
    const auto whole = product(a, b);
    // Cancellation can leave a tiny or zero sum even when every term is normal. A growing scale
    // must be applied to the original contraction, not to its already rounded result.
    risky = aten<"logical_or">(risky, any(aten<"logical_or">(
        aten<"logical_not">(aten<"isfinite">(whole)),
        aten<"logical_and">(contributes, tiny(whole)))));
    value = scale == 1.0 ? whole : aten<"mul.Tensor">(whole, scalar_for(whole, scale));
  }
  risky = aten<"logical_or">(risky, any(aten<"logical_or">(
      aten<"logical_not">(aten<"isfinite">(*value)),
      aten<"logical_and">(contributes, tiny(*value)))));
  // Keep the native result when an original operand is nonfinite. Downloading a NaN through a
  // widened host FloatArray could change its payload.
  const auto nonfinite = [&](const Tensor& t) {
    return any(aten<"logical_not">(aten<"isfinite">(t)));
  };
  risky = aten<"logical_and">(risky, aten<"logical_not">(
      aten<"logical_or">(nonfinite(a), nonfinite(b))));
  return {std::move(*value), std::move(risky)};
}

}  // namespace

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_bmm_with_transpose(
    uint8_t reproducible, b_lean_obj_arg generate, b_lean_obj_arg variant, b_lean_obj_arg first,
    b_lean_obj_arg second, uint32_t batch, uint32_t m, uint32_t n, uint32_t p, uint32_t transposeA,
    uint32_t transposeB) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_bmm_with_transpose, reproducible, generate, variant,
                       first, second, batch, m, n, p, transposeA, transposeB);
  return invoke([&] {
    const auto [first_value, second_value] =
        bmm_operands(first, second, batch, m, n, p, transposeA, transposeB);
    if (batch == 0) return box(no_entries(first_value));
    auto a = transposeA ? aten<"reshape">(first_value, {batch, n, m})
                        : aten<"reshape">(first_value, {batch, m, n});
    auto b = transposeB ? aten<"reshape">(second_value, {batch, p, n})
                        : aten<"reshape">(second_value, {batch, n, p});
    return box(batched_product(reproducible, generate, variant, a, b, batch, m, n, p, transposeA,
                               transposeB));
  });
}

// The batched product of `torchlean_cuda_buffer_bmm_with_transpose` where, with `sharedA`
// (`sharedB`), `first` (`second`) holds one matrix, `[m, n]` or `[n, m]` (`[n, p]` or `[p, n]`),
// that every product of the batch reads, with no copy of it for each product.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_bmm_shared(
    uint8_t reproducible, b_lean_obj_arg generate, b_lean_obj_arg variant, b_lean_obj_arg first,
    b_lean_obj_arg second, uint32_t batch, uint32_t m, uint32_t n, uint32_t p, uint32_t transposeA,
    uint32_t transposeB, uint32_t sharedA, uint32_t sharedB) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_bmm_shared, reproducible, generate, variant, first,
                       second, batch, m, n, p, transposeA, transposeB, sharedA, sharedB);
  return invoke([&] {
    const auto [first_value, second_value] = bmm_operands(first, second, batch, m, n, p,
                                                          transposeA, transposeB, sharedA, sharedB);
    if (batch == 0) return box(no_entries(first_value));
    const auto stored = [&](const Tensor& value, uint32_t shared, uint32_t rows, uint32_t cols) {
      return aten<"reshape">(value, {shared ? 1 : batch, rows, cols});
    };
    auto a = transposeA ? stored(first_value, sharedA, n, m) : stored(first_value, sharedA, m, n);
    auto b = transposeB ? stored(second_value, sharedB, p, n) : stored(second_value, sharedB, n, p);
    return box(batched_product(reproducible, generate, variant, a, b, batch, m, n, p, transposeA,
                               transposeB, sharedA, sharedB));
  });
}

// `scale` times the batched product, and whether range loss makes Lean recompute it on the host
// from the original operands (`scaled_product` over the whole batch).
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_scaled_bmm(
    uint8_t reproducible, b_lean_obj_arg generate, b_lean_obj_arg variant, b_lean_obj_arg first,
    b_lean_obj_arg second, uint32_t batch, uint32_t m, uint32_t n, uint32_t p, uint32_t transposeA,
    uint32_t transposeB, double scale) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_scaled_bmm, reproducible, generate, variant, first,
                       second, batch, m, n, p, transposeA, transposeB, scale);
  return invoke([&] {
    const auto [first_value, second_value] =
        bmm_operands(first, second, batch, m, n, p, transposeA, transposeB);
    if (batch == 0) {
      // An empty batch has no product to replay.
      auto* result = lean_alloc_ctor(0, 2, 0);
      lean_ctor_set(result, 0, box(no_entries(first_value)));
      lean_ctor_set(result, 1, lean_box(false));
      return result;
    }
    auto [value, risky] = scaled_product(reproducible, generate, variant, first_value,
                                         second_value, batch, m, n, p, transposeA, transposeB,
                                         scale, false);
    // A single guard decides host recovery. Because tiny values include exact zeros, the guard
    // is conservative.
    const bool replay = std::isfinite(scale) && torchlean::replay::guard(risky);
    auto* result = lean_alloc_ctor(0, 2, 0);
    lean_ctor_set(result, 0, box(std::move(value)));
    lean_ctor_set(result, 1, lean_box(replay));
    return result;
  });
}

// `scale` times the batched product, a flag for each product of the batch whose range loss makes
// Lean recompute it on the host from its original operands, and whether any flag is set
// (`scaled_product` for each product). Each flag reads its own product's operands and result, so
// it does not depend on the other products of the batch. The flags are a buffer of `batch` entries
// of the operands' dtype, one for a flagged product and zero otherwise, and all zero when `scale`
// is not finite.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_scaled_bmm_groups(
    uint8_t reproducible, b_lean_obj_arg generate, b_lean_obj_arg variant, b_lean_obj_arg first,
    b_lean_obj_arg second, uint32_t batch, uint32_t m, uint32_t n, uint32_t p, uint32_t transposeA,
    uint32_t transposeB, double scale) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_scaled_bmm_groups, reproducible, generate, variant,
                       first, second, batch, m, n, p, transposeA, transposeB, scale);
  return invoke([&] {
    const auto [first_value, second_value] =
        bmm_operands(first, second, batch, m, n, p, transposeA, transposeB);
    // The value, the flags and whether any flag is set.
    const auto result = [](Tensor value, Tensor flags, bool replay) {
      auto* rest = lean_alloc_ctor(0, 2, 0);
      lean_ctor_set(rest, 0, box(std::move(flags)));
      lean_ctor_set(rest, 1, lean_box(replay));
      auto* pair = lean_alloc_ctor(0, 2, 0);
      lean_ctor_set(pair, 0, box(std::move(value)));
      lean_ctor_set(pair, 1, rest);
      return pair;
    };
    if (batch == 0) {
      // An empty batch has no product to replay.
      return result(no_entries(first_value), no_entries(first_value), false);
    }
    auto [value, risky] = scaled_product(reproducible, generate, variant, first_value,
                                         second_value, batch, m, n, p, transposeA, transposeB,
                                         scale, true);
    const auto dtype = value.scalar_type();
    if (!std::isfinite(scale)) {
      auto none = aten<"zeros">({batch}, options(value).dtype(dtype));
      return result(std::move(value), std::move(none), false);
    }
    // A single guard decides host recovery. Because tiny values include exact zeros, the guard
    // is conservative.
    const bool replay = torchlean::replay::guard(aten<"any">(risky));
    return result(std::move(value), aten<"to.dtype">(risky, dtype), replay);
  });
}

}  // namespace torchlean::operators
