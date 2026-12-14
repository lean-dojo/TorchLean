// Matrix products on CUDA buffers.
//
// The file has three parts. The first is the cache of kernel sources for the reproducible product,
// whose CUDA kernel Lean generates (`TorchLean.Kernel.Matmul`). The second is the batched product,
// computed either by that kernel or by ATen's `bmm`. The third is the scaled batched product,
// which also returns a range-loss flag for each product of the batch: where the flag is set, the
// product is recomputed from its original operands exactly and rounded once (`exact.h`), on the
// device, so no flag is read on the host.
#include "torchlean_libtorch.h"
#include "exact.h"
#include "replay.h"

#include <cmath>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>

namespace torchlean {

// The kernel-source cache of the reproducible product (`torchlean_libtorch.h`). Each thread keeps
// the launches it has found in a front of its own, read without a lock, of at most 256 of them (a
// launch found while it holds that many replaces them all); the shared cache's lock is taken only
// when the front misses.
MatmulLaunch matmul_source(const std::string& owner, const std::string& key,
                           b_lean_obj_arg generate) {
  using Entry = std::pair<std::string, MatmulLaunch>;
  constexpr size_t front_size = 256;
  thread_local std::unordered_map<std::string, MatmulLaunch> front;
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
  if (auto it = front.find(entry); it != front.end()) return it->second;
  const auto remember = [&](const MatmulLaunch& launch) {
    if (front.size() >= front_size) front.clear();
    front.emplace(entry, launch);
    return launch;
  };
  {
    std::lock_guard<std::mutex> guard(lock);
    if (auto it = found.find(entry); it != found.end()) {
      order.splice(order.begin(), order, it->second);
      return remember(it->second->second);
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
  return remember(source);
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
  std::vector<Tensor> inputs{torchlean::reshape(aten<"contiguous">(a), {-1}),
                             torchlean::reshape(aten<"contiguous">(b), {-1})};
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

// `scale` times the batched product, and the range-loss flag of each product of the batch, under
// which it is recomputed exactly from the original operands. The product is `batched_product`'s:
// the reproducible kernel when `reproducible` is set, else ATen's `bmm`. The flag is a Boolean
// tensor of shape `[batch]`, where each entry reads only its own product's operands and result.
// The caller still has to gate it by the finiteness of `scale`.
//
// The flag is conservative. It is set when any of these holds, a "tiny" value being one below the
// least normal magnitude of the dtype, zero included:
// - the product of the least nonzero magnitudes of the operands is below the least normal
//   magnitude, or the product of their greatest magnitudes exceeds the greatest finite value;
// - for 0 < |scale| < 1, scaling makes a nonzero operand entry tiny;
// - otherwise, the unscaled product has a nonfinite entry, or a tiny entry whose row of `a` and
//   column of `b` each have a nonzero entry;
// - the scaled result has a nonfinite entry, or such a tiny entry.
// It is cleared when an operand has a nonfinite entry, so that the native result is kept. The
// products of magnitudes and the scaled operands are rounded as ATen rounds them in the dtype, and
// one kernel computes every flag of the batch (`exact::flags`).
struct ScaledProduct {
  Tensor value;
  exact::Flags risky;
};

ScaledProduct scaled_product(uint8_t reproducible, b_lean_obj_arg generate,
                             b_lean_obj_arg variant, const Tensor& first_value,
                             const Tensor& second_value, uint32_t batch, uint32_t m, uint32_t n,
                             uint32_t p, uint32_t transposeA, uint32_t transposeB, double scale) {
  auto storedA = transposeA ? torchlean::reshape(first_value, {batch, n, m})
                            : torchlean::reshape(first_value, {batch, m, n});
  auto storedB = transposeB ? torchlean::reshape(second_value, {batch, p, n})
                            : torchlean::reshape(second_value, {batch, n, p});
  // The product of the logical operands: ATen's `bmm` on them, or the reproducible kernel on
  // their stored layouts.
  const auto product = [&](const Tensor& left, const Tensor& right) {
    if (!reproducible) return aten<"bmm">(left, right);
    return batched_product(reproducible, generate, variant, logical(left, transposeA),
                           logical(right, transposeB), batch, m, n, p, transposeA, transposeB);
  };
  auto a = logical(storedA, transposeA);
  auto b = logical(storedB, transposeB);
  // The operands read in place: `a` at `(g, i, k)` and `b` at `(g, k, j)`.
  const exact::Strided left{&first_value, uint64_t{m} * n, transposeA ? 1 : uint64_t{n},
                            transposeA ? uint64_t{m} : 1};
  const exact::Strided right{&second_value, uint64_t{n} * p, transposeB ? 1 : uint64_t{p},
                             transposeB ? uint64_t{n} : 1};
  // The scalar operands as ATen reads them beside a tensor of the dtype (`scalar_for`): binary64
  // beside binary64, binary32 beside the other dtypes.
  const bool wide = a.scalar_type() == kDouble;
  const auto operand = [&](double x) { return wide ? x : static_cast<double>(static_cast<float>(x)); };
  if (scale != 0.0 && std::abs(scale) < 1.0) {
    // Split the scale between the operands: a power of two near sqrt(|scale|) on the left and the
    // remainder on the right. This avoids a rounded square root, and for a power-of-two scale it
    // introduces no rounding while the factors and the scaled operands are representable in the
    // dtype.
    int exponent = 0;
    std::frexp(scale, &exponent);
    const auto power = std::ldexp(1.0, exponent / 2);
    auto value = product(aten<"mul.Tensor">(a, scalar_for(a, power)),
                         aten<"mul.Tensor">(b, scalar_for(b, scale / power)));
    auto risky = exact::flags(left, right, value, value, true, operand(power),
                              operand(scale / power), batch, m, n, p);
    return {std::move(value), std::move(risky)};
  }
  auto whole = product(a, b);
  // Cancellation can leave a tiny or zero sum even when every term is normal. A growing scale
  // must be applied to the original contraction, not to its already rounded result.
  auto value = scale == 1.0 ? whole : aten<"mul.Tensor">(whole, scalar_for(whole, scale));
  auto risky = exact::flags(left, right, whole, value, false, 0.0, 0.0, batch, m, n, p);
  return {std::move(value), std::move(risky)};
}

// The scaled products `scale * S B` and `scale * Sᵀ C` of the stored operand `S`
// (`[batch, m, n]`), `B` (`[batch, n, p]`) and `C` (`[batch, m, q]`), each the product, value and
// flags that `scaled_product` computes for it (`S` read as stored for the first and transposed,
// `transposeA`, for the second; `generateB` and `generateC` the reproducible kernels of the two),
// with `S` scaled once for both when the scale splits and its range checks made in one pass
// (`exact::pair_flags`).
std::pair<ScaledProduct, ScaledProduct> scaled_pair(
    uint8_t reproducible, b_lean_obj_arg generateB, b_lean_obj_arg variantB,
    b_lean_obj_arg generateC, b_lean_obj_arg variantC, const Tensor& shared, const Tensor& bValue,
    const Tensor& cValue, uint32_t batch, uint32_t m, uint32_t n, uint32_t p, uint32_t q,
    double scale) {
  const auto stored = torchlean::reshape(shared, {batch, m, n});
  const auto right1 = torchlean::reshape(bValue, {batch, n, p});
  const auto right2 = torchlean::reshape(cValue, {batch, m, q});
  // The products of the logical operands: ATen's `bmm`, or the reproducible kernel on the stored
  // layouts, `S` itself for the first and the transposed logical `Sᵀ` read back as stored for the
  // second.
  const auto first = [&](const Tensor& left, const Tensor& right) {
    if (!reproducible) return aten<"bmm">(left, right);
    return batched_product(reproducible, generateB, variantB, left, right, batch, m, n, p, 0, 0);
  };
  const auto second = [&](const Tensor& left, const Tensor& right) {
    if (!reproducible) return aten<"bmm">(left, right);
    return batched_product(reproducible, generateC, variantC, logical(left, 1), right, batch, n,
                           m, q, 1, 0);
  };
  const bool wide = stored.scalar_type() == kDouble;
  const auto operand = [&](double x) { return wide ? x : static_cast<double>(static_cast<float>(x)); };
  if (scale != 0.0 && std::abs(scale) < 1.0) {
    // The split of `scaled_product`: `S` times the power of two, made once by the pass that
    // checks `S`'s range, read by both products.
    int exponent = 0;
    std::frexp(scale, &exponent);
    const auto power = std::ldexp(1.0, exponent / 2);
    const auto range = exact::pair_operands(shared, right1, right2, true, operand(power),
                                            operand(scale / power), batch, m, n, p, q);
    const auto scaled = torchlean::reshape(range.scaled, {batch, m, n});
    auto v1 = first(scaled, aten<"mul.Tensor">(right1, scalar_for(right1, scale / power)));
    auto v2 = second(logical(scaled, 1),
                     aten<"mul.Tensor">(right2, scalar_for(right2, scale / power)));
    auto [f1, f2] = exact::pair_flags(range, v1, v1, v2, v2);
    return {{std::move(v1), std::move(f1)}, {std::move(v2), std::move(f2)}};
  }
  const auto range =
      exact::pair_operands(shared, right1, right2, false, 0.0, 0.0, batch, m, n, p, q);
  auto w1 = first(stored, right1);
  auto v1 = scale == 1.0 ? w1 : aten<"mul.Tensor">(w1, scalar_for(w1, scale));
  auto w2 = second(logical(stored, 1), right2);
  auto v2 = scale == 1.0 ? w2 : aten<"mul.Tensor">(w2, scalar_for(w2, scale));
  auto [f1, f2] = exact::pair_flags(range, w1, v1, w2, v2);
  return {{std::move(v1), std::move(f1)}, {std::move(v2), std::move(f2)}};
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
    auto a = transposeA ? torchlean::reshape(first_value, {batch, n, m})
                        : torchlean::reshape(first_value, {batch, m, n});
    auto b = transposeB ? torchlean::reshape(second_value, {batch, p, n})
                        : torchlean::reshape(second_value, {batch, n, p});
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
      return torchlean::reshape(value, {shared ? 1 : batch, rows, cols});
    };
    auto a = transposeA ? stored(first_value, sharedA, n, m) : stored(first_value, sharedA, m, n);
    auto b = transposeB ? stored(second_value, sharedB, p, n) : stored(second_value, sharedB, n, p);
    return box(batched_product(reproducible, generate, variant, a, b, batch, m, n, p, transposeA,
                               transposeB, sharedA, sharedB));
  });
}

// `scale` times the batched product and a flag for each product of the batch whose range loss
// asks for its exact recomputation from its original operands (`scaled_product`). Each flag reads
// its own product's operands and result, so it does not depend on the other products of the batch.
// The flags are a buffer of `batch` entries of the operands' dtype, one for a flagged product and
// zero otherwise, and all zero when `scale` is not finite. With `recover`, every entry of a flagged
// product is the exact `scale * (a b)` entry rounded once, computed on the device
// (`exact::contraction`); without, the product is the ordinary one. No flag is read on the host.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_scaled_bmm_groups(
    uint8_t reproducible, b_lean_obj_arg generate, b_lean_obj_arg variant, b_lean_obj_arg first,
    b_lean_obj_arg second, uint32_t batch, uint32_t m, uint32_t n, uint32_t p, uint32_t transposeA,
    uint32_t transposeB, double scale, uint8_t recover) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_scaled_bmm_groups, reproducible, generate, variant,
                       first, second, batch, m, n, p, transposeA, transposeB, scale, recover);
  return invoke([&] {
    const auto [first_value, second_value] =
        bmm_operands(first, second, batch, m, n, p, transposeA, transposeB);
    // An empty batch has no product to recompute.
    if (batch == 0) return product(no_entries(first_value), no_entries(first_value));
    auto [value, risky] = scaled_product(reproducible, generate, variant, first_value,
                                         second_value, batch, m, n, p, transposeA, transposeB,
                                         scale);
    const auto dtype = value.scalar_type();
    if (!std::isfinite(scale)) {
      auto none = aten<"zeros">({batch}, options(value).dtype(dtype));
      return product(std::move(value), std::move(none));
    }
    if (recover) {
      // `a` is stored `[batch, m, n]`, or `[batch, n, m]` with `transposeA`, and `b` is stored
      // `[batch, n, p]`, or `[batch, p, n]` with `transposeB`.
      const exact::Strided left{&first_value, uint64_t{m} * n, transposeA ? 1 : uint64_t{n},
                                transposeA ? uint64_t{m} : 1};
      const exact::Strided right{&second_value, uint64_t{n} * p, transposeB ? 1 : uint64_t{p},
                                 transposeB ? uint64_t{n} : 1};
      // The product is this call's own, so the flagged matrices are written into it.
      value = exact::contraction(torchlean::reshape(value, {-1}), risky.bytes, left, nullptr, right,
                                 nullptr, scale, batch, m, n, p, true);
    }
    return product(std::move(value), std::move(risky.words));
  });
}

// `scale * S B` and `scale * Sᵀ C` for the stored `S` (`[batch, m, n]`), `B` (`[batch, n, p]`) and
// `C` (`[batch, m, q]`): the results of `torchlean_cuda_buffer_scaled_bmm_groups` with recovery for
// `S, B` (transpose flags zero) and for `S, C` with `transposeA`, entry for entry, with the scaled
// copy of `S` and its range checks shared by the two. Each flagged product is recomputed exactly on
// the device, and no flag is read on the host. Returns `(scale * S B, scale * Sᵀ C)`.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_scaled_bmm_pair(
    uint8_t reproducible, b_lean_obj_arg generateB, b_lean_obj_arg variantB,
    b_lean_obj_arg generateC, b_lean_obj_arg variantC, b_lean_obj_arg sharedObj,
    b_lean_obj_arg bObj, b_lean_obj_arg cObj, uint32_t batch, uint32_t m, uint32_t n, uint32_t p,
    uint32_t q, double scale) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_scaled_bmm_pair, reproducible, generateB, variantB,
                       generateC, variantC, sharedObj, bObj, cObj, batch, m, n, p, q, scale);
  return invoke([&] {
    const auto [shared, bValue] = bmm_operands(sharedObj, bObj, batch, m, n, p, 0, 0);
    auto cValue = tensor(cObj);
    require_size(cValue, {batch, m, q});
    element_count({batch, n, q});
    require(cValue.scalar_type() == shared.scalar_type(), "batched product: dtype mismatch");
    if (batch == 0) return product(no_entries(shared), no_entries(shared));
    auto [first, second] = scaled_pair(reproducible, generateB, variantB, generateC, variantC,
                                       shared, bValue, cValue, batch, m, n, p, q, scale);
    if (!std::isfinite(scale)) return product(std::move(first.value), std::move(second.value));
    const exact::Strided rows{&shared, uint64_t{m} * n, n, 1};
    const exact::Strided columns{&shared, uint64_t{m} * n, 1, n};
    const exact::Strided right1{&bValue, uint64_t{n} * p, p, 1};
    const exact::Strided right2{&cValue, uint64_t{m} * q, q, 1};
    auto v1 = exact::contraction(torchlean::reshape(first.value, {-1}), first.risky.bytes, rows,
                                 nullptr, right1, nullptr, scale, batch, m, n, p, true);
    auto v2 = exact::contraction(torchlean::reshape(second.value, {-1}), second.risky.bytes,
                                 columns, nullptr, right2, nullptr, scale, batch, n, m, q, true);
    return product(std::move(v1), std::move(v2));
  });
}

}  // namespace torchlean::operators
