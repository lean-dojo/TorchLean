// Lean-LibTorch interface: elementwise operations and tensor operators, with their explicit
// backward calls. Buffers are in `buffer.cpp`, the runtime controls in `controls.cpp`, generated
// kernels in `kernels.cpp`, matrix products in `matmul.cpp` and the class-axis losses in
// `losses.cpp`.
#include "torchlean_libtorch.h"
#include "exact.h"
#include "replay.h"
#include "unstable.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace torchlean {

// Algebraic.divNat on the device: each entry of `x` divided once by its exact count, `counts` an
// integer tensor that broadcasts to the shape of `x`, every count at most `bound`. The counts are
// read in binary64, exact below 2^53, so no count is rounded in the dtype of `x` first. ATen turns
// a CPU scalar divisor into a product with its rounded reciprocal, which changes bits: binary32
// 147 * 2^-149 / 98 rounds to 2^-148, the product to 2^-149; the divisor here is a device tensor.
// binary64 divides once. binary32 divides in binary64 and then rounds to binary32; for finite s
// and 1 <= n < 2^29, RN32(RN64(s / n)) = RN32(s / n). Since |s| >= |s / n|, s is a multiple of the
// binary32 spacing D at s / n and n * M of D / 2 for a binary32 midpoint M, so a quotient other than
// M lies at least D / (2n) > D * 2^-30 from M, more than binary64's half spacing there: the
// binary64 rounding cannot reach or cross M, and a midpoint quotient is exact in binary64 and takes
// binary32's tie rule. Subnormal quotients have D = 2^-149, and a nonzero quotient exceeds 2^-178,
// a normal binary64 number. Zeros keep their sign; infinities and NaNs pass both roundings; the
// count zero is the IEEE division by zero.
Tensor divide_by_counts(const Tensor& x, const Tensor& counts, uint64_t bound) {
  const auto dtype = x.scalar_type();
  const auto n = aten<"to.dtype">(counts, kDouble);
  if (dtype == kDouble) {
    require(bound < (uint64_t{1} << 53), "divCount: a binary64 count must be below 2^53");
    return aten<"div.Tensor">(x, n);
  }
  if (dtype == kHalf || dtype == kBFloat16) {
    // Algebraic.divNat of binary16 and bfloat16: the exact quotient rounded once to the format. The
    // binary32 quotient r = RN32(s / n) is made round-to-odd: where the binary64 residual s - r n
    // is finite and nonzero and r has an even last bit, r moves one binary32 unit toward s / n.
    // The residual is exact: r n has at most 53 bits and is within a factor 2 of s (Sterbenz), or
    // both are multiples of 2^-149. With 24 >= p + 2 bits, rounding a round-to-odd value to the
    // format is the single rounding of s / n (Boldo and Melquiond), at every count below 2^29;
    // RN16(RN32(s / n)) alone rounds twice from 2^13 + 3 (binary16) and 65791 (bfloat16).
    require(bound < (uint64_t{1} << 29), "divCount: a 16-bit count must be below 2^29");
    const auto wide = aten<"to.dtype">(x, kDouble);
    const auto r = aten<"to.dtype">(aten<"div.Tensor">(wide, n), kFloat);
    const auto residual = sub(wide, aten<"mul.Tensor">(aten<"to.dtype">(r, kDouble), n));
    const auto inexact = aten<"logical_and">(
        aten<"isfinite">(residual),
        aten<"ne.Tensor">(residual, scalar_for(residual, std::int64_t{0})));
    const auto word = aten<"view.dtype">(r, kInt);
    const auto even = aten<"eq.Tensor">(
        aten<"bitwise_and.Tensor">(word, scalar_for(word, std::int64_t{1})),
        scalar_for(word, std::int64_t{0}));
    const double infinity = std::numeric_limits<double>::infinity();
    const auto toward = where(
        aten<"gt.Tensor">(residual, scalar_for(residual, std::int64_t{0})),
        scalar_tensor(infinity, torchlean::options(r)),
        scalar_tensor(-infinity, torchlean::options(r)));
    return aten<"to.dtype">(
        where(aten<"logical_and">(inexact, even), aten<"nextafter">(r, toward), r),
        dtype);
  }
  require(dtype == kFloat, "divCount: a floating-point buffer is required");
  require(bound < (uint64_t{1} << 29), "divCount: a binary32 count must be below 2^29");
  return aten<"to.dtype">(aten<"div.Tensor">(aten<"to.dtype">(x, kDouble), n), kFloat);
}

// `divide_by_counts` with the one count `count` for every entry.
Tensor divide_by_count(const Tensor& x, uint64_t count) {
  return divide_by_counts(
      x, scalar_tensor(static_cast<double>(count), torchlean::options(x).dtype(kDouble)), count);
}

// The bound `divide_by_counts` checks for `counts`, of which `bound` is an upper bound known on the
// host: `bound` itself where the division of `dtype` is proved for it (binary64, or below 2^29),
// else the largest count, read from the device, so that counts that stay small pass whatever the
// host bound, and `0` for no counts. That read is refused inside a replay region first, since a
// replay records no read.
uint64_t count_bound(const Tensor& counts, uint64_t bound, ScalarType dtype, const char* what) {
  if (bound < (uint64_t{1} << 29) || dtype == kDouble) return bound;
  if (counts.numel() == 0) return 0;  // no fiber: no count to divide by
  if (replay::region) replay::unreplayable(what);
  return static_cast<uint64_t>(item<std::int64_t>(
      aten<"amax">(torchlean::reshape(counts, {counts.numel()}), {0}, false)));
}

// Native buffers are real: an ordered magnitude bound rejects both infinities and NaNs.
Tensor finite(const Tensor& x) {
  return aten<"lt.Tensor">(aten<"abs">(x), scalar_for(x, std::numeric_limits<double>::infinity()));
}

}  // namespace torchlean

// Elementwise operations

namespace torchlean::elementwise {

namespace {

using torchlean::box;
using torchlean::divide_by_count;
using torchlean::invoke;
using torchlean::product;
using torchlean::require;
using torchlean::tensor;

Tensor flat(b_lean_obj_arg object) {
  return torchlean::reshape(tensor(object), {-1});
}

void same_size(const Tensor& a, const Tensor& b, const char* message) {
  require(a.numel() == b.numel(), message);
  require(a.scalar_type() == b.scalar_type(), "LibTorch buffer operation: dtype mismatch");
}

Tensor selected_sqrt(const Tensor& x) {
  // Ordered comparison preserves NaN and selects positive zero for both signed zeros.
  return aten<"sqrt">(
      where(aten<"le.Tensor">(x, scalar_for(x, 0.0)), scalar_for(x, 0.0), x));
}

Tensor selected_relu(const Tensor& x) {
  // Match Activation.relu's ordered maximum: preserve NaN, but normalize both zeros to +0.
  return where(aten<"le.Tensor">(x, scalar_for(x, 0.0)), scalar_for(x, 0.0), x);
}

// a + b c with c rounded to the dtype, as fma(b, c, a): one rounding. CUDA addcmul evaluates this
// std::fma when its value is exactly one (DeviceAddCmulCdiv.cuh), but that value is a Scalar, which
// the stable dispatcher does not pass, and add with alpha fuses only if the SDK's compiler
// contracted it, so a generated kernel calls the fma. TorchLeanTest/CUDA/Numerics.lean checks it.
// With c first rounded to the dtype, binary32 and binary64 results are rounded once. binary16 and
// bfloat16 operands are computed in binary32, where they and c are exact, and the fused result,
// rounded to binary32, is then rounded to the dtype, as ATen's addcmul rounds through its binary32
// opmath type; that can differ from one rounding in the last place. The launch does not wait, so
// a replay region captures it. On the host (the host optimizer steps) each entry is the C library's
// `fma` of the same operands, the same single rounding.
Tensor axpy(const Tensor& a, const Tensor& b, double c) {
  const auto dtype = a.scalar_type();
  TORCHLEAN_CHECK(native_real(dtype) && b.scalar_type() == dtype && b.numel() == a.numel(),
                  "axpy: operands of one size and real dtype expected");
  if (sixteen_bit(dtype)) {
    return aten<"to.dtype">(
        axpy(aten<"to.dtype">(a, kFloat), aten<"to.dtype">(b, kFloat), rounded(c, dtype)), dtype);
  }
  const auto x = aten<"contiguous">(a);
  const auto y = aten<"contiguous">(b);
  const auto result = aten<"empty_like">(x);
  if (!x.is_cuda()) {
    const auto n = x.numel();
    if (dtype == kFloat) {
      const auto coefficient = static_cast<float>(rounded(c, dtype));
      const auto* xs = static_cast<const float*>(x.const_data_ptr());
      const auto* ys = static_cast<const float*>(y.const_data_ptr());
      auto* out = static_cast<float*>(result.mutable_data_ptr());
      for (int64_t i = 0; i < n; ++i) out[i] = std::fma(ys[i], coefficient, xs[i]);
    } else {
      const double coefficient = rounded(c, dtype);
      const auto* xs = static_cast<const double*>(x.const_data_ptr());
      const auto* ys = static_cast<const double*>(y.const_data_ptr());
      auto* out = static_cast<double*>(result.mutable_data_ptr());
      for (int64_t i = 0; i < n; ++i) out[i] = std::fma(ys[i], coefficient, xs[i]);
    }
    return result;
  }
  const std::string type = dtype == kFloat ? "float" : "double";
  const auto& source = kernel_text_of<2>(dtype == kFloat ? 0 : 1, [&]() -> std::string {
    return "extern \"C\" __global__ void torchlean_kernel(const " + type + "* a, const " + type +
      "* b, " + type + "* out, double c, unsigned long long n) {\n"
      "  unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;\n"
      "  if (index < n) out[index] = " + (dtype == kFloat ? "fmaf" : "fma") + "(b[index], (" +
      type + ")c, a[index]);\n"
      "}\n";
  });
  // The coefficient travels as the bits of a binary64 argument.
  const double coefficient = rounded(c, dtype);
  uint64_t bits = 0;
  std::memcpy(&bits, &coefficient, sizeof bits);
  const auto n = static_cast<uint64_t>(x.numel());
  std::vector<launch> launches{{n, {reinterpret_cast<uint64_t>(x.const_data_ptr()),
                                    reinterpret_cast<uint64_t>(y.const_data_ptr()),
                                    reinterpret_cast<uint64_t>(result.mutable_data_ptr()),
                                    bits, n}}};
  enqueue_rows(source, launches, {x, y, result});
  return result;
}

Tensor mean_update(const Tensor& mean, const Tensor& sample, double weight) {
  require(std::isfinite(weight) && weight > 0.0 && weight <= 1.0,
          "LibTorch running mean: weight must be finite and in (0, 1]");
  const double previous_weight = rounded(1.0 - weight, mean.scalar_type());
  const auto weighted = aten<"mul.Tensor">(mean, scalar_for(mean, previous_weight));
  add_(weighted, aten<"mul.Tensor">(sample, scalar_for(sample, weight)));
  // Subtraction is safe for same-sign finite values; opposite-sign weighted terms cannot
  // overflow their sum. Bound the finite result by its operands to contain rounding overshoot.
  const auto candidate = [&] {
    const auto shifted = sub(sample, mean);
    add_(aten<"mul_.Tensor">(shifted, scalar_for(shifted, weight)), mean);
    return where(
        aten<"eq.Tensor">(aten<"signbit">(mean), aten<"signbit">(sample)), shifted, weighted);
  }();
  // Only fresh workspaces are mutated; keep peak storage bounded for large parameter tensors.
  const auto inf = std::numeric_limits<double>::infinity();
  const auto bound = aten<"minimum">(mean, sample);
  aten<"maximum.out">(candidate, bound, candidate);
  // Both operands are finite exactly when their minimum and maximum are: both propagate NaN.
  const auto both_finite = aten<"gt.Tensor">(bound, scalar_for(bound, -inf));
  aten<"maximum.out">(mean, sample, bound);
  aten<"minimum.out">(candidate, bound, candidate);
  aten<"logical_and_">(both_finite, aten<"lt.Tensor">(bound, scalar_for(bound, inf)));
  return where(both_finite, candidate, weighted);
}

// The constants of `Activation.geluTanh`: `0.044715`, rounded to the dtype by `rounded`
// (binary32 0x3d372713, binary64 the value nearest 0.044715), and `sqrt(2 / pi)` computed in the
// dtype, the square root of the rounded quotient of 2 by the rounded pi: binary32 0x3f4c4229, one
// unit in the last place below PyTorch's kBeta rounded to binary32; binary64 the value nearest.
constexpr double kGeluKappa = 0.044715;

double gelu_beta(ScalarType dtype) {
  if (dtype == kFloat) {
    const float pi = static_cast<float>(M_PI);
    return static_cast<double>(std::sqrt(2.0f / pi));
  }
  require(dtype == kDouble, "gelu: the LibTorch buffers compute binary32 or binary64 only");
  return std::sqrt(2.0 / M_PI);
}

// The kernel of `fused_activation` for one scalar `T`, binary32 (`TL_WIDE` 1, whose repaired
// slope is replayed in binary64) or binary64: each thread runs, on its entry, the operations of
// `stable_sigmoid` (`TL_VALUE` 1) or of `activation_backward` (sigmoid, or tanh with `TL_TANH` 1)
// below for that format, in their order and with their selections, as ATen's kernels evaluate
// each of them on one entry, so it writes the words the composition writes, in one launch where
// the composition queues about forty kernels and as many host dispatches.
constexpr char activation_kernel[] = R"CUDA(
#if TL_WIDE
#define TL_EXP expf
#define TL_ABS fabsf
#define TL_LEAST __int_as_float(0x00800000)
#define TL_INF __int_as_float(0x7f800000)
#else
#define TL_EXP exp
#define TL_ABS fabs
#define TL_LEAST __longlong_as_double(0x0010000000000000LL)
#define TL_INF __longlong_as_double(0x7ff0000000000000LL)
#endif

__device__ inline T value(T x) {
  const T z = TL_EXP(-TL_ABS(x));
  const T denominator = z + (T)1;
  return x > (T)0 ? (T)1 / denominator : z / denominator;
}

__device__ inline T slope(T x, T g) {
  const T magnitude = TL_ABS(x);
  const T z = TL_EXP(-magnitude);
  const T denominator = (TL_TANH ? z * z : z) + (T)1;
  T local;
  if (TL_TANH) {
    const T reciprocalCosh = (z + z) / denominator;
    local = reciprocalCosh * reciprocalCosh;
  } else {
    local = z / (denominator * denominator);
  }
  const T ordinary = local * g;
  const T halfArgument = magnitude * (T)-0.5;
  const T q = TL_EXP(halfArgument);
  const T gradientMagnitude = TL_ABS(g);
  const T least = TL_LEAST;
#if TL_WIDE
  const double wideQ = q < least ? exp((double)magnitude * -0.5) : (double)q;
  double power = wideQ * wideQ;
  if (TL_TANH) power = power * power;
  const double wideDenominator = power + 1.0;
  double weighted = (power * (double)g) / (wideDenominator * wideDenominator);
  if (TL_TANH) {
    weighted = weighted * 4.0;
  } else if (magnitude > (T)0 && halfArgument > -least) {
    weighted = nextafter(weighted, weighted * 0.0);
  }
  const T repaired = (T)weighted;
#else
  T amplitude = sqrt(gradientMagnitude) * q;
  if (TL_TANH) amplitude = (amplitude * q) * (T)2;
  amplitude = amplitude / denominator;
  const T repaired = copysign(amplitude * amplitude, g);
#endif
  const bool lostRange = TL_ABS(local) < least || TL_ABS(ordinary) < least;
  const bool repair = lostRange && TL_ABS(x) < TL_INF && gradientMagnitude < TL_INF;
  return repair ? repaired : ordinary;
}

extern "C" __global__ void torchlean_kernel(const T* x, const T* g, T* out,
                                            unsigned long long n) {
  const unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (index < n) out[index] = TL_VALUE ? value(x[index]) : slope(x[index], g[index]);
}
)CUDA";

// Sigmoid's value (`kind` 2), or the slope of sigmoid (0) or tanh (1) at `x` times `g`, by the
// kernel `activation_kernel` on binary32 or binary64 CUDA tensors of one shape; `nullopt` for any
// other operands, which take the composition. The launch does not wait, so a replay region
// captures it.
std::optional<Tensor> fused_activation(int kind, const Tensor& x, const Tensor& g) {
  const auto dtype = x.scalar_type();
  if (!x.is_cuda() || (dtype != kFloat && dtype != kDouble) || !g.is_cuda() ||
      g.scalar_type() != dtype || g.dim() != x.dim()) {
    return std::nullopt;
  }
  for (int64_t axis = 0; axis < x.dim(); ++axis) {
    if (g.size(axis) != x.size(axis)) return std::nullopt;
  }
  const auto& source = kernel_text_of<6>((dtype == kFloat ? 0 : 3) + kind, [&] {
    return std::string("typedef ") + (dtype == kFloat ? "float" : "double") + " T;\n" +
           "#define TL_WIDE " + (dtype == kFloat ? "1" : "0") + "\n#define TL_TANH " +
           (kind == 1 ? "1" : "0") + "\n#define TL_VALUE " + (kind == 2 ? "1" : "0") + "\n" +
           activation_kernel;
  });
  const auto input = aten<"contiguous">(x);
  const auto upstream = aten<"contiguous">(g);
  const auto result = aten<"empty_like">(input);
  const auto n = static_cast<uint64_t>(input.numel());
  if (n == 0) return result;
  std::vector<launch> launches{{n, {address(input), address(upstream),
                                    reinterpret_cast<uint64_t>(result.mutable_data_ptr()), n}}};
  enqueue_rows(source, launches, {input, upstream, result});
  return result;
}

Tensor stable_sigmoid(const Tensor& x) {
  if (auto fused = fused_activation(2, x, x)) return *fused;
  const auto z = aten<"exp">(aten<"neg">(aten<"abs">(x)));
  const auto denominator = add(z, scalar_for(z, 1.0));
  return where(aten<"gt.Tensor">(x, scalar_for(x, 0.0)),
                            aten<"reciprocal">(denominator), aten<"div.Tensor">(z, denominator));
}

Tensor activation_backward(const Tensor& x, const Tensor& g, bool is_tanh) {
  if (auto fused = fused_activation(is_tanh ? 1 : 0, x, g)) return *fused;
  const auto magnitude = aten<"abs">(x);
  const auto z = aten<"exp">(aten<"neg">(magnitude));
  const auto denominator = add(is_tanh ? aten<"mul.Tensor">(z, z) : z, scalar_for(z, 1.0));
  std::optional<Tensor> slope;
  if (is_tanh) {
    const auto reciprocal_cosh = aten<"div.Tensor">(add(z, z), denominator);
    slope = aten<"mul.Tensor">(reciprocal_cosh, reciprocal_cosh);
  } else {
    slope = aten<"div.Tensor">(z, aten<"mul.Tensor">(denominator, denominator));
  }
  const auto ordinary = aten<"mul.Tensor">(*slope, g);

  const auto half_argument = aten<"mul.Tensor">(magnitude, scalar_for(magnitude, -0.5));
  const auto q = aten<"exp">(half_argument);
  const auto gradient_magnitude = aten<"abs">(g);
  const double least = torchlean::min_normal(x.scalar_type());
  std::optional<Tensor> repaired;
  if (x.scalar_type() == kFloat) {
    // The replay of TorchLean.Numeric.sigmoidTanhSlope, q^2 g / (1 + q^2)^2 or
    // 4 q^4 g / (1 + q^4)^2, evaluated in binary64 and rounded once to binary32. Its binary64
    // error, below 8 units of 2^-53 relative, decides that rounding only next to a midpoint.
    // A binary32 q below the least normal sends the rule to its enclosure of the exact slope,
    // for which the binary64 exp stands in.
    const auto wide_magnitude = aten<"to.dtype">(magnitude, kDouble);
    const auto wide_q = where(
        aten<"lt.Tensor">(q, scalar_for(q, least)),
        aten<"exp">(aten<"mul.Tensor">(wide_magnitude, scalar_for(wide_magnitude, -0.5))),
        aten<"to.dtype">(q, kDouble));
    auto power = aten<"mul.Tensor">(wide_q, wide_q);
    if (is_tanh) power = aten<"mul.Tensor">(power, power);
    const auto wide_denominator = add(power, scalar_for(power, 1.0));
    auto weighted = aten<"div.Tensor">(aten<"mul.Tensor">(power, aten<"to.dtype">(g, kDouble)),
                                       aten<"mul.Tensor">(wide_denominator, wide_denominator));
    if (is_tanh) {
      weighted = aten<"mul.Tensor">(weighted, scalar_for(weighted, 4.0));
    } else {
      // At a nonzero x whose half argument rounds below the least normal, the rule encloses the
      // exact slope, which lies below the replay's 1/4 by a relative x^2/4 < 2^-250. One binary64
      // step toward zero rounds as the exact value does: both lie below g/4 and above every
      // binary32 number or midpoint below it. weighted * 0 keeps the sign of a zero.
      const auto enclosed = aten<"logical_and">(
          aten<"gt.Tensor">(magnitude, scalar_for(magnitude, 0.0)),
          aten<"gt.Tensor">(half_argument, scalar_for(half_argument, -least)));
      weighted = where(
          enclosed,
          aten<"nextafter">(weighted, aten<"mul.Tensor">(weighted, scalar_for(weighted, 0.0))),
          weighted);
    }
    repaired = aten<"to.dtype">(weighted, kFloat);
  } else {
    // For binary64, which has no wider device type, and for binary16 and bfloat16, share the
    // incoming magnitude between the exponential factors before squaring, so the weighted gradient
    // fits where a rounded slope is zero.
    auto amplitude = aten<"mul.Tensor">(aten<"sqrt">(gradient_magnitude), q);
    if (is_tanh) {
      amplitude = aten<"mul.Tensor">(aten<"mul.Tensor">(amplitude, q), scalar_for(amplitude, 2.0));
    }
    amplitude = aten<"div.Tensor">(amplitude, denominator);
    repaired = aten<"copysign.Tensor">(aten<"mul.Tensor">(amplitude, amplitude), g);
  }
  const auto lost_range = aten<"logical_or">(
      aten<"lt.Tensor">(aten<"abs">(*slope), scalar_for(*slope, least)),
      aten<"lt.Tensor">(aten<"abs">(ordinary), scalar_for(ordinary, least)));
  const auto finite_gradient = aten<"lt.Tensor">(
      gradient_magnitude,
      scalar_for(gradient_magnitude, std::numeric_limits<double>::infinity()));
  const auto repair =
      aten<"logical_and">(lost_range, aten<"logical_and">(finite(x), finite_gradient));
  return where(repair, *repaired, ordinary);
}

// SiLU, GELU and their slopes take their formulas at every input, as the Lean definitions do:
// at an infinity a formula that computes `inf * 0` gives that NaN.
Tensor staged_silu(const Tensor& x) {
  // Bound the inactive exponential before evaluating either ATen branch.
  const auto negative = aten<"minimum">(x, aten<"zeros_like">(x));
  const auto r = aten<"exp">(aten<"mul.Tensor">(negative, scalar_for(negative, 0.5)));
  const auto denominator = add(aten<"mul.Tensor">(r, r), scalar_for(r, 1.0));
  const auto tail =
      aten<"div.Tensor">(aten<"mul.Tensor">(aten<"mul.Tensor">(x, r), r), denominator);
  return where(aten<"gt.Tensor">(x, scalar_for(x, 0.0)), aten<"mul.Tensor">(x, stable_sigmoid(x)),
               tail);
}

Tensor staged_silu_backward(const Tensor& x, const Tensor& g) {
  const auto negative = aten<"minimum">(x, aten<"zeros_like">(x));
  const auto r = aten<"exp">(aten<"mul.Tensor">(negative, scalar_for(negative, 0.5)));
  const auto denominator = add(aten<"mul.Tensor">(r, r), scalar_for(r, 1.0));
  const auto tail = aten<"div.Tensor">(
      aten<"mul.Tensor">(aten<"mul.Tensor">(add(x, denominator), r), r),
      aten<"mul.Tensor">(denominator, denominator));
  const auto z = aten<"exp">(aten<"neg">(aten<"abs">(x)));
  const auto positive_denominator = add(z, scalar_for(z, 1.0));
  const auto positive_slope =
      aten<"div.Tensor">(z, aten<"mul.Tensor">(positive_denominator, positive_denominator));
  const auto positive =
      add(aten<"reciprocal">(positive_denominator), aten<"mul.Tensor">(x, positive_slope));
  return aten<"mul.Tensor">(where(aten<"gt.Tensor">(x, scalar_for(x, 0.0)), positive, tail), g);
}

Tensor gelu_inner(const Tensor& x) {
  // Each ATen call materializes one rounded stage in the input dtype: beta (x + kappa x^3).
  const auto cube = aten<"mul.Tensor">(aten<"mul.Tensor">(x, x), x);
  const auto inner =
      add(x, aten<"mul.Tensor">(cube, scalar_for(cube, rounded(kGeluKappa, x.scalar_type()))));
  return aten<"mul.Tensor">(inner, scalar_for(inner, gelu_beta(x.scalar_type())));
}

// `Activation.geluTanh` in its order, `(0.5 x) (1 + tanh (beta (x + kappa x^3)))`, one rounded
// ATen stage per operation; the device's `tanh` is its own approximation.
Tensor staged_gelu(const Tensor& x) {
  const auto gate = aten<"tanh">(gelu_inner(x));
  return aten<"mul.Tensor">(aten<"mul.Tensor">(x, scalar_for(x, 0.5)),
                            add(gate, scalar_for(gate, 1.0)));
}

Tensor staged_gelu_backward(const Tensor& x, const Tensor& g) {
  const auto inner = gelu_inner(x);
  const auto gate = stable_sigmoid(add(inner, inner));
  const auto z = aten<"exp">(aten<"neg">(aten<"abs">(inner)));
  const auto reciprocal_cosh =
      aten<"div.Tensor">(add(z, z), add(aten<"mul.Tensor">(z, z), scalar_for(z, 1.0)));
  const auto sech_term = aten<"mul.Tensor">(reciprocal_cosh, reciprocal_cosh);
  const double scaled_coeff = rounded(3.0 * rounded(kGeluKappa, x.scalar_type()), x.scalar_type());
  const auto quadratic0 = aten<"mul.Tensor">(x, scalar_for(x, scaled_coeff));
  const auto quadratic = aten<"mul.Tensor">(quadratic0, x);
  const auto inner_deriv = aten<"mul.Tensor">(add(quadratic, scalar_for(quadratic, 1.0)),
                                              scalar_for(quadratic, gelu_beta(x.scalar_type())));
  const auto derivative_term = where(
      aten<"eq.Tensor">(sech_term, scalar_for(sech_term, 0.0)), aten<"zeros_like">(x),
      aten<"mul.Tensor">(aten<"mul.Tensor">(x, sech_term), inner_deriv));
  const auto numerator = add(add(gate, gate), derivative_term);
  return aten<"mul.Tensor">(aten<"mul.Tensor">(numerator, scalar_for(numerator, 0.5)), g);
}

// Where a and b are equal zeros, of either sign.
Tensor equal_zeros(const Tensor& a, const Tensor& b) {
  return aten<"logical_and">(aten<"eq.Tensor">(a, b),
                             aten<"eq.Tensor">(a, scalar_for(a, std::int64_t{0})));
}

// IEEE 754-2019 9.6 `maximum` from ATen pieces: `aten::maximum` returns a NaN when an operand is
// one, and at equal zeros `a + b` is the larger zero in round to nearest, `+0` unless both are
// `-0`.
Tensor ieee_maximum(const Tensor& a, const Tensor& b) {
  return where(equal_zeros(a, b), add(a, b), aten<"maximum">(a, b));
}

// 9.6 `minimum`: at equal zeros `-((-a) + (-b))` is the smaller zero, `-0` unless both are `+0`.
Tensor ieee_minimum(const Tensor& a, const Tensor& b) {
  return where(equal_zeros(a, b), aten<"neg">(add(aten<"neg">(a), aten<"neg">(b))),
                            aten<"minimum">(a, b));
}

// The gradients of the first (bit 0 of `need`) and second (bit 1) operand; an unrequested one is
// an empty buffer.
lean_obj_res minmax_backward(const Tensor& a, const Tensor& b, const Tensor& g, bool maximum,
                             uint32_t need) {
  const auto a_wins = maximum ? aten<"gt.Tensor">(a, b) : aten<"gt.Tensor">(b, a);
  const auto b_wins = maximum ? aten<"gt.Tensor">(b, a) : aten<"gt.Tensor">(a, b);
  // The CPU rule, by selection: the strict winner receives g bit for bit, the strict loser +0 at
  // every g, and a tie or an unordered pair (a NaN operand) half of g each.
  const auto zero = aten<"zeros_like">(g);
  const auto half = aten<"mul.Tensor">(full_like(g, 0.5), g);
  auto da = (need & 1u) ? where(a_wins, g, where(b_wins, zero, half)) : no_entries(g);
  auto db = (need & 2u) ? where(b_wins, g, where(a_wins, zero, half)) : no_entries(g);
  return product(std::move(da), std::move(db));
}

// The deterministic flat sum, `LibTorch.reduceSumTree`: passes of the 256-lane tree with capped
// grid-stride accumulation (`exact::tree_pass`, one launch each) until one value remains; a single
// value also takes one pass, and no values sum to `+0`. A different reduction tree can change
// finite results even when it is itself deterministic.
Tensor deterministic_sum(const Tensor& input) {
  if (input.numel() == 0) {
    return aten<"zeros">({1}, options(input));
  }
  auto current = torchlean::reshape(input, {-1});
  do {
    current = exact::tree_pass(current);
  } while (current.numel() > 1);
  return current;
}

Tensor reduce_sum(const Tensor& x) {
  if (unstable::deterministic()) {
    return deterministic_sum(x);
  }
  return torchlean::reshape(aten<"sum">(x), {1});
}

Tensor reduce_mean(const Tensor& x) {
  // Op.mean over every axis: the sum divided once by the element count, by one for an empty
  // buffer, whose sum is zero.
  return divide_by_count(reduce_sum(x), std::max<uint64_t>(static_cast<uint64_t>(x.numel()), 1));
}

// Tensor.mseLoss at .mean of the differences d: the sum of the squares divided once by the
// count n, or, where that sum overflows while every difference is finite, the sum of d * (d / n),
// whose exact terms do not exceed the exact mean. Both sums are reduce_sum's.
Tensor mse_mean(const Tensor& d, uint64_t count) {
  const auto total = reduce_sum(aten<"mul.Tensor">(d, d));
  const auto repair =
      aten<"logical_and">(aten<"logical_not">(finite(total)), aten<"all">(finite(d)));
  return where(repair, reduce_sum(aten<"mul.Tensor">(d, divide_by_count(d, count))),
                            divide_by_count(total, count));
}

// Tensor.mseLossBackward's slope 2d / n at .mean at each difference d: a finite d + d divided
// once by n, and otherwise d / n doubled. Both are 2d / n rounded once: a finite d + d is exact,
// and for n >= 2 so is the doubling of d / n, which stays normal at every count divide_by_count
// accepts (the quotient of a d with an overflowing double is subnormal only past 2^(emax - emin)).
Tensor mse_slope(const Tensor& d, uint64_t count) {
  const auto twice = add(d, d);
  const auto quotient = divide_by_count(d, count);
  return where(finite(twice), divide_by_count(twice, count), add(quotient, quotient));
}

// Huber.term at each prediction p and target t with the threshold delta, every operation in
// the buffers' dtype and in the rule's order: (|d| / 2) |d| below delta, else delta (|d| - delta /
// 2), or |delta p - delta t| - (delta / 2) delta where d = p - t is not finite, delta > 0 and that
// weighted difference is finite.
Tensor huber_terms(const Tensor& p, const Tensor& t, double delta) {
  const auto threshold = scalar_tensor(delta, options(p));
  const auto half = aten<"mul.Tensor">(threshold, scalar_for(threshold, 0.5));
  const auto difference = sub(p, t);
  const auto x = aten<"abs">(difference);
  const auto direct = aten<"mul.Tensor">(threshold, sub(x, half));
  const auto weighted =
      aten<"abs">(sub(aten<"mul.Tensor">(threshold, p), aten<"mul.Tensor">(threshold, t)));
  const auto positive = aten<"gt.Tensor">(threshold, scalar_for(threshold, 0.0));
  const auto keep = aten<"logical_or">(
      aten<"logical_or">(finite(difference), aten<"logical_not">(positive)),
      aten<"logical_not">(finite(weighted)));
  const auto linear =
      where(keep, direct, sub(weighted, aten<"mul.Tensor">(half, threshold)));
  return where(aten<"lt.Tensor">(x, threshold),
                            aten<"mul.Tensor">(aten<"mul.Tensor">(x, scalar_for(x, 0.5)), x),
                            linear);
}

// Tensor.huberLossBackward's slope at each difference d before the mean's division: d
// where |d| < delta, else delta, -delta or +0 by the sign of d (+0 at a NaN).
Tensor huber_slope(const Tensor& d, double delta) {
  const auto threshold = scalar_tensor(delta, options(d));
  const auto positive = aten<"gt.Tensor">(d, scalar_for(d, 0.0));
  const auto magnitude = where(positive, d, aten<"neg">(d));
  const auto outer = where(positive, threshold,
      where(aten<"lt.Tensor">(d, scalar_for(d, 0.0)), aten<"neg">(threshold),
                         aten<"zeros_like">(d)));
  return where(aten<"lt.Tensor">(magnitude, threshold), d, outer);
}

// Numeric.mulDiv a b c without its recovery: the product x * y in two roundings of the factors
// (a / c, b) where both |c| > 1 and |a| > |b| hold or neither does, and (a, b / c) elsewhere, with
// a comparison with a NaN false. With it, a flag at each entry where a, b and c are finite, c is
// nonzero and QuotientArithmetic's native flags of the quotient or the product are raised: the
// value is not finite, or is below the least normal value in magnitude while the operands of its
// operation are nonzero. Numeric.mulDiv rounds the exact a * b / c once at those entries only.
std::pair<Tensor, Tensor> mul_div(const Tensor& a, const Tensor& b, const Tensor& c) {
  const auto shrinks = aten<"gt.Tensor">(aten<"abs">(c), scalar_for(c, 1.0));
  const auto larger = aten<"gt.Tensor">(aten<"abs">(a), aten<"abs">(b));
  const auto first = aten<"eq.Tensor">(shrinks, larger);
  const auto numerator = where(first, a, b);
  const auto quotient = aten<"div.Tensor">(numerator, c);
  const auto x = where(first, quotient, a);
  const auto y = where(first, b, quotient);
  auto product = aten<"mul.Tensor">(x, y);
  const auto dtype = product.scalar_type();
  int emax = 0;
  if (dtype == kDouble) emax = 1023;
  else if (dtype == kFloat || dtype == kBFloat16) emax = 127;
  else if (dtype == kHalf) emax = 15;
  else return {std::move(product), aten<"zeros_like">(first)};
  const double min_normal = std::ldexp(1.0, 1 - emax);
  const auto finite = [](const Tensor& v) { return aten<"isfinite">(v); };
  const auto nonzero = [](const Tensor& v) { return aten<"ne.Tensor">(v, scalar_for(v, 0.0)); };
  // The native flag of the result `v` of an operation whose operands are all nonzero where
  // `operands` holds.
  const auto flag = [&](const Tensor& v, const Tensor& operands) {
    return where(aten<"lt.Tensor">(aten<"abs">(v), scalar_for(v, min_normal)), operands,
                 aten<"logical_not">(finite(v)));
  };
  const auto raised = aten<"logical_or">(flag(quotient, nonzero(numerator)),
      flag(product, aten<"logical_and">(nonzero(x), nonzero(y))));
  const auto defined = aten<"logical_and">(
      aten<"logical_and">(finite(a), finite(b)), aten<"logical_and">(finite(c), nonzero(c)));
  return {std::move(product), aten<"logical_and">(raised, defined)};
}

// All generated calls share conversion, validation, device selection, and result ownership.
Tensor argument(b_lean_obj_arg object) { return flat(object); }
double argument(double scalar) { return scalar; }

void check_argument(int64_t& size, ScalarType& dtype, const Tensor& value) {
  if (size < 0) { size = value.numel(); dtype = value.scalar_type(); }
  require(value.numel() == size, "LibTorch buffer operation: size mismatch");
  require(value.scalar_type() == dtype, "LibTorch buffer operation: dtype mismatch");
}
void check_argument(int64_t&, ScalarType&, double) {}

const Tensor& rounded_argument(const Tensor& value, ScalarType) { return value; }
double rounded_argument(double value, ScalarType dtype) { return rounded(value, dtype); }

template <typename Function, typename... Args>
lean_obj_res call_buffer(Function&& function, Args... args) {
  return invoke([&]() {
    auto converted = std::make_tuple(argument(args)...);
    return std::apply([&](const auto&... values) {
      int64_t size = -1;
      ScalarType dtype = kFloat;
      (check_argument(size, dtype, values), ...);
      return box(function(rounded_argument(values, dtype)...));
    }, converted);
  });
}

}  // namespace

// Parentheses keep argument lists intact while expanding the signature macros.
#define TORCHLEAN_ARGUMENTS(...) __VA_ARGS__
#define TORCHLEAN_BUFFER_EXPORT(NAME, PARAMETERS, ARGUMENTS, FUNCTION) \
  extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_##NAME PARAMETERS { \
    TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_##NAME, TORCHLEAN_ARGUMENTS ARGUMENTS); \
    return call_buffer(FUNCTION, TORCHLEAN_ARGUMENTS ARGUMENTS); \
  }
#define TORCHLEAN_UNARY_EXPORT(NAME, EXPRESSION) \
  TORCHLEAN_BUFFER_EXPORT(NAME, (b_lean_obj_arg x), (x), \
      ([](const auto& x) { return EXPRESSION; }))
#define TORCHLEAN_BINARY_EXPORT(NAME, EXPRESSION) \
  TORCHLEAN_BUFFER_EXPORT(NAME, (b_lean_obj_arg a, b_lean_obj_arg b), \
      (a, b), ([](const auto& a, const auto& b) { return EXPRESSION; }))
#define TORCHLEAN_TERNARY_EXPORT(NAME, EXPRESSION) \
  TORCHLEAN_BUFFER_EXPORT(NAME, (b_lean_obj_arg a, b_lean_obj_arg b, b_lean_obj_arg c), \
      (a, b, c), ([](const auto& a, const auto& b, const auto& c) { return EXPRESSION; }))
#define TORCHLEAN_UNARY_SCALAR_EXPORT(NAME, EXPRESSION) \
  TORCHLEAN_BUFFER_EXPORT(NAME, (b_lean_obj_arg x, double scalar), \
      (x, scalar), ([](const auto& x, double scalar) { return EXPRESSION; }))
#define TORCHLEAN_BINARY_SCALAR_EXPORT(NAME, EXPRESSION) \
  TORCHLEAN_BUFFER_EXPORT(NAME, (b_lean_obj_arg a, b_lean_obj_arg b, double scalar), \
      (a, b, scalar), \
      ([](const auto& a, const auto& b, double scalar) { return EXPRESSION; }))
#define TORCHLEAN_VJP_EXPORT(NAME, EXPRESSION) \
  TORCHLEAN_BUFFER_EXPORT(NAME##_bwd, (b_lean_obj_arg x, b_lean_obj_arg g), \
      (x, g), ([](const auto& x, const auto& g) { return EXPRESSION; }))

#include "operations.h"

#undef TORCHLEAN_VJP_EXPORT
#undef TORCHLEAN_BINARY_SCALAR_EXPORT
#undef TORCHLEAN_UNARY_SCALAR_EXPORT
#undef TORCHLEAN_TERNARY_EXPORT
#undef TORCHLEAN_BINARY_EXPORT
#undef TORCHLEAN_UNARY_EXPORT
#undef TORCHLEAN_ARGUMENTS
#undef TORCHLEAN_BUFFER_EXPORT

// `mul_div` of three buffers of one size and dtype, with each flagged entry the exact `a b / c`
// rounded once, recomputed on the device (`exact::quotient`): no flag is read on the host. In
// binary32 and binary64 one kernel computes both (`exact::mul_div`); the sixteen-bit formats take
// the composite, whose NaN words are ATen's conversions'.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_mul_div(
    b_lean_obj_arg AObj, b_lean_obj_arg BObj, b_lean_obj_arg CObj) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_mul_div, AObj, BObj, CObj);
  return invoke([&]() {
    const auto a = flat(AObj);
    const auto b = flat(BObj);
    const auto c = flat(CObj);
    same_size(a, b, "torchlean_cuda_buffer_mul_div: size mismatch");
    same_size(a, c, "torchlean_cuda_buffer_mul_div: size mismatch");
    const auto dtype = a.scalar_type();
    if ((dtype == kFloat || dtype == kDouble) && b.scalar_type() == dtype &&
        c.scalar_type() == dtype)
      return box(exact::mul_div(a, b, c));
    auto [value, flags] = mul_div(a, b, c);
    return box(exact::quotient(value, flags, a, b, c));
  });
}

// `exact::quotient` with the flags given: at each entry where `flags` is nonzero, the exact
// `a b / c` rounded once, and `ordinary`'s entry elsewhere, five buffers of one size and dtype. The
// flags are compared with zero on the device: no flag is read on the host.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_quotient_at(
    b_lean_obj_arg OrdinaryObj, b_lean_obj_arg FlagsObj, b_lean_obj_arg AObj, b_lean_obj_arg BObj,
    b_lean_obj_arg CObj) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_quotient_at, OrdinaryObj, FlagsObj, AObj, BObj, CObj);
  return invoke([&]() {
    const auto ordinary = flat(OrdinaryObj);
    const auto flags = flat(FlagsObj);
    const auto a = flat(AObj);
    const auto b = flat(BObj);
    const auto c = flat(CObj);
    for (const auto* t : {&flags, &a, &b, &c})
      same_size(ordinary, *t, "torchlean_cuda_buffer_quotient_at: size mismatch");
    for (const auto* t : {&a, &b, &c})
      require(t->scalar_type() == ordinary.scalar_type(),
              "torchlean_cuda_buffer_quotient_at: dtype mismatch");
    return box(exact::quotient(ordinary, aten<"ne.Tensor">(flags, scalar_for(flags, 0.0)), a, b,
                               c));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_mse_mean(
    b_lean_obj_arg input, uint64_t count) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_mse_mean, input, count);
  return invoke([&] { return box(mse_mean(tensor(input), count)); });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_mse_slope(
    b_lean_obj_arg input, uint64_t count) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_mse_slope, input, count);
  return invoke([&] { return box(mse_slope(tensor(input), count)); });
}

// The values of a buffer in another native dtype, rounded once, on the buffer's device.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_cast(
    b_lean_obj_arg XObj, uint8_t dtype) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_cast, XObj, dtype);
  return invoke([&]() {
    const auto x = flat(XObj);
    return box(narrowed(x, scalar_type(dtype)));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_abs_bwd(
    b_lean_obj_arg XObj, b_lean_obj_arg GObj) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_abs_bwd, XObj, GObj);
  return invoke([&]() {
    const auto x = flat(XObj);
    const auto g = flat(GObj);
    same_size(x, g, "torchlean_cuda_buffer_abs_bwd: size mismatch");
    const auto sign = where(
        aten<"gt.Tensor">(x, scalar_for(x, 0.0)), scalar_for(x, 1.0),
        where(aten<"lt.Tensor">(x, scalar_for(x, 0.0)), scalar_for(x, -1.0), x));
    // Context.sign: x itself at a zero or NaN, so a NaN propagates and a zero keeps its sign.
    return box(aten<"mul.Tensor">(sign, g));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_sqrt_clamp_negative_bwd(
    b_lean_obj_arg XObj, b_lean_obj_arg GObj) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_sqrt_clamp_negative_bwd, XObj, GObj);
  return invoke([&]() {
    const auto x = flat(XObj);
    const auto g = flat(GObj);
    same_size(x, g, "torchlean_cuda_buffer_sqrt_clamp_negative_bwd: size mismatch");
    const auto positive = aten<"gt.Tensor">(x, scalar_for(x, 0.0));
    const auto root = aten<"sqrt">(where(positive, x, scalar_for(x, 1.0)));
    // The rule of Op.sqrt .clampNegative rounds g / (2 root) once and multiplies a zero factor
    // where x > 0 fails, which gives -0 at a negative g and a NaN at a nonfinite one.
    return box(where(
        positive, aten<"div.Tensor">(g, aten<"mul.Tensor">(root, scalar_for(root, 2.0))),
        aten<"mul.Tensor">(aten<"zeros_like">(g), g)));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_clamp(
    b_lean_obj_arg BObj, double lo, double hi) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_clamp, BObj, lo, hi);
  return invoke([&]() {
    const auto x = flat(BObj);
    const auto lower = scalar_tensor(rounded(lo, x.scalar_type()), options(x));
    const auto upper = scalar_tensor(rounded(hi, x.scalar_type()), options(x));
    // `Context.clamp`: minimum (maximum x lo) hi with 9.6's operations, so a NaN operand or bound
    // gives a NaN and, for a number x, lo > hi gives hi.
    return box(ieee_minimum(ieee_maximum(x, lower), upper));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_clamp_bwd(
    b_lean_obj_arg XObj, b_lean_obj_arg GObj, double lo, double hi) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_clamp_bwd, XObj, GObj, lo, hi);
  return invoke([&]() {
    const auto x = flat(XObj);
    const auto g = flat(GObj);
    same_size(x, g, "torchlean_cuda_buffer_clamp_bwd: size mismatch");
    const auto interior = aten<"logical_and">(
        aten<"gt.Tensor">(x, scalar_for(x, rounded(lo, x.scalar_type()))),
        aten<"lt.Tensor">(x, scalar_for(x, rounded(hi, x.scalar_type()))));
    // `clampDerivative x lo hi * g`: the coefficient 1 or 0 times the cotangent.
    return box(aten<"mul.Tensor">(
        where(interior, aten<"ones_like">(g), aten<"zeros_like">(g)), g));
  });
}

// `Context.nanToNum`: a NaN to `nan`, an infinity to `posinf` above zero and `neginf` below, each
// replacement rounded to the dtype, and every other entry, a signed zero included, copied.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_nan_to_num(
    b_lean_obj_arg BObj, double nan, double posinf, double neginf) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_nan_to_num, BObj, nan, posinf, neginf);
  return invoke([&]() {
    const auto x = flat(BObj);
    const auto dtype = x.scalar_type();
    const auto if_nan = scalar_tensor(rounded(nan, dtype), options(x));
    const auto if_positive = scalar_tensor(rounded(posinf, dtype), options(x));
    const auto if_negative = scalar_tensor(rounded(neginf, dtype), options(x));
    const auto infinite =
        where(aten<"gt.Tensor">(x, scalar_for(x, 0.0)), if_positive, if_negative);
    return box(where(aten<"isnan">(x), if_nan, where(aten<"isinf">(x), infinite, x)));
  });
}

// `Tensor.nanToNumBackward`: the cotangent at a finite entry and `+0` at the others.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_nan_to_num_bwd(
    b_lean_obj_arg XObj, b_lean_obj_arg GObj) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_nan_to_num_bwd, XObj, GObj);
  return invoke([&]() {
    const auto x = flat(XObj);
    const auto g = flat(GObj);
    same_size(x, g, "torchlean_cuda_buffer_nan_to_num_bwd: size mismatch");
    return box(where(aten<"isfinite">(x), g, aten<"zeros_like">(g)));
  });
}

// Op.dropout in both passes: an entry is kept iff its uniform sample u is at least p (IEEE >=, so a
// NaN p keeps none); a kept entry is one IEEE division x / (1 - p), a dropped one x * 0 (NaN at an
// infinite or NaN x, -0 at a negative one), and every entry is +0 when p >= 1. The divisor is a
// device tensor, since ATen turns a CPU scalar divisor into a product with its rounded reciprocal.
// p is rounded to the dtype first; binary32 forms 1 - p in binary64 and rounds it once more, which
// is the binary32 difference (53 >= 2 * 24 + 2 bits).
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_dropout(
    b_lean_obj_arg XObj, b_lean_obj_arg UObj, double probability) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_dropout, XObj, UObj, probability);
  return invoke([&]() {
    const auto x = flat(XObj);
    const auto u = flat(UObj);
    same_size(x, u, "torchlean_cuda_buffer_dropout: size mismatch");
    const auto dtype = x.scalar_type();
    const double p = rounded(probability, dtype);
    if (p >= 1.0) return box(aten<"zeros_like">(x));
    const auto divisor = scalar_tensor(rounded(1.0 - p, dtype), options(x));
    return box(where(aten<"ge.Tensor">(u, scalar_for(u, p)),
                                  aten<"div.Tensor">(x, divisor),
                                  aten<"mul.Tensor">(x, scalar_for(x, 0.0))));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_max_bwd(
    b_lean_obj_arg AObj, b_lean_obj_arg BObj, b_lean_obj_arg GObj, uint32_t need) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_max_bwd, AObj, BObj, GObj, need);
  return invoke([&]() {
    const auto a = flat(AObj);
    const auto b = flat(BObj);
    const auto g = flat(GObj);
    same_size(a, b, "torchlean_cuda_buffer_max_bwd: size mismatch");
    same_size(a, g, "torchlean_cuda_buffer_max_bwd: size mismatch");
    return minmax_backward(a, b, g, true, need);
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_min_bwd(
    b_lean_obj_arg AObj, b_lean_obj_arg BObj, b_lean_obj_arg GObj, uint32_t need) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_min_bwd, AObj, BObj, GObj, need);
  return invoke([&]() {
    const auto a = flat(AObj);
    const auto b = flat(BObj);
    const auto g = flat(GObj);
    same_size(a, b, "torchlean_cuda_buffer_min_bwd: size mismatch");
    same_size(a, g, "torchlean_cuda_buffer_min_bwd: size mismatch");
    return minmax_backward(a, b, g, false, need);
  });
}

namespace {

// The square root of every entry, rounded once. On a device this is ATen's `sqrt`. ATen's CPU
// kernel of `sqrt` need not round correctly (torch 2.13 gives the binary32 word 943659720 where the
// correctly rounded root, and CUDA's, is 943659721), so on the host every entry takes the C
// library's `sqrt`, which IEEE 754 rounds once; binary16 and bfloat16 through binary32, as ATen's
// kernels compute them.
Tensor rounded_sqrt(const Tensor& x) {
  if (x.is_cuda()) return aten<"sqrt">(x);
  const auto dtype = x.scalar_type();
  if (sixteen_bit(dtype)) return aten<"to.dtype">(rounded_sqrt(aten<"to.dtype">(x, kFloat)), dtype);
  const auto c = aten<"contiguous">(x);
  auto out = aten<"empty_like">(c);
  const auto n = c.numel();
  if (dtype == kFloat) {
    const auto* xs = static_cast<const float*>(c.const_data_ptr());
    auto* ys = static_cast<float*>(out.mutable_data_ptr());
    for (int64_t i = 0; i < n; ++i) ys[i] = std::sqrt(xs[i]);
  } else {
    const auto* xs = static_cast<const double*>(c.const_data_ptr());
    auto* ys = static_cast<double*>(out.mutable_data_ptr());
    for (int64_t i = 0; i < n; ++i) ys[i] = std::sqrt(xs[i]);
  }
  return out;
}

// One Adam-family update (`torchlean_cuda_buffer_adam_step`, and `torchlean_host_adam_step` on
// host tensors): the updated parameters and the two moments. `decay` is none for Adam.
std::tuple<Tensor, Tensor, Tensor> adam_update(const Tensor& parameters, const Tensor& gradient,
    const Tensor& first_moment, const Tensor& second_moment, double beta1, double oneMinusBeta1,
    double beta2, double oneMinusBeta2, double firstMomentDenominator,
    double secondMomentDenominator, double epsilon, std::optional<double> decay,
    double updateScale) {
  // Preserve independent coefficients and round each in the parameter dtype.
  const auto dtype = parameters.scalar_type();
  const double beta1_f = rounded(beta1, dtype);
  const double one_minus_beta1_f = rounded(oneMinusBeta1, dtype);
  const double beta2_f = rounded(beta2, dtype);
  const double one_minus_beta2_f = rounded(oneMinusBeta2, dtype);
  const double first_correction = rounded(1.0 / firstMomentDenominator, dtype);
  const double second_correction = rounded(1.0 / secondMomentDenominator, dtype);
  const double epsilon_f = rounded(epsilon, dtype);
  const double update_scale = rounded(updateScale, dtype);

  // Each intermediate is made inside the step that needs it and goes when that step ends, so at
  // most a few parameter-sized temporaries are alive at once besides the inputs and the results.
  auto m = [&] {
    const auto m_scaled = aten<"mul.Tensor">(first_moment, scalar_for(first_moment, beta1_f));
    return axpy(m_scaled, gradient, one_minus_beta1_f);
  }();
  auto v = [&] {
    const auto g2 = aten<"mul.Tensor">(gradient, gradient);
    const auto v_scaled = aten<"mul.Tensor">(second_moment, scalar_for(second_moment, beta2_f));
    const auto finite_square =
        aten<"lt.Tensor">(g2, scalar_for(g2, std::numeric_limits<double>::infinity()));
    const auto ordinary = axpy(v_scaled, g2, one_minus_beta2_f);
    const auto weighted_square = aten<"mul.Tensor">(
        aten<"mul.Tensor">(gradient, scalar_for(gradient, one_minus_beta2_f)), gradient);
    return where(finite_square, ordinary, add(v_scaled, weighted_square));
  }();
  // Retain the ordinary host-computed reciprocal, but do not require it to fit the dtype.
  const auto correct_moment = [&](const Tensor& moment, double inverse, double divisor) {
    if (std::isfinite(inverse)) return aten<"mul.Tensor">(moment, scalar_for(moment, inverse));
    return aten<"div.Tensor">(moment, full_like(moment, rounded(divisor, dtype)));
  };
  const auto m_hat = correct_moment(m, first_correction, firstMomentDenominator);
  const auto denominator = [&] {
    const auto v_hat = correct_moment(v, second_correction, secondMomentDenominator);
    // The IEEE root of Buffer.sqrt (.unclamped), not Buffer.sqrt .clampNegative: a negative
    // v_hat stays NaN, where the CPU's Optimizer.correctedRMS clamps it to zero.
    auto corrected_root = rounded_sqrt(v_hat);
    const double second_divisor = rounded(secondMomentDenominator, dtype);
    if (second_divisor > 0) {
      const auto correction_root = rounded_sqrt(full({}, second_divisor, options(v)));
      const auto scaled_root = aten<"div.Tensor">(rounded_sqrt(v),
          correction_root);
      corrected_root = where(finite(v_hat), corrected_root, scaled_root);
    }
    return add(corrected_root, scalar_for(corrected_root, epsilon_f));
  }();
  // Keep a tensor denominator: ATen's scalar-divisor optimization uses a
  // rounded reciprocal followed by multiplication, which can change bits.
  const auto normalized_update = aten<"div.Tensor">(m_hat, denominator);
  // Adam passes none: even a zero coefficient turns an infinite parameter into NaN.
  const auto decayed_parameters =
      decay ? axpy(parameters, parameters, rounded(*decay, dtype)) : parameters;
  auto updated = axpy(decayed_parameters, normalized_update, update_scale);
  // A finite weighted update can survive an unrepresentable unscaled quotient.
  // Keep the ordinary FMA above; rescale exceptional entries by exact powers of two.
  if (std::isfinite(update_scale)) {
    const double least = torchlean::min_normal(dtype);
    const auto nonzero = [](const Tensor& t) {
      return aten<"ne.Tensor">(t, scalar_for(t, std::int64_t{0}));
    };
    const auto repair = [&] {
      const auto range_loss = [&] {
        const auto quotient_magnitude = aten<"abs">(normalized_update);
        const auto quotient_finite = aten<"lt.Tensor">(
            quotient_magnitude,
            scalar_for(quotient_magnitude, std::numeric_limits<double>::infinity()));
        return aten<"logical_or">(aten<"logical_not">(quotient_finite),
            aten<"logical_and">(
                aten<"lt.Tensor">(quotient_magnitude, scalar_for(quotient_magnitude, least)),
                nonzero(m_hat)));
      }();
      const auto finite_inputs = [&] {
        const auto largest_input = aten<"maximum">(
            aten<"maximum">(aten<"abs">(decayed_parameters), aten<"abs">(m_hat)),
            aten<"abs">(denominator));
        return aten<"logical_and">(
            aten<"lt.Tensor">(largest_input,
                              scalar_for(largest_input, std::numeric_limits<double>::infinity())),
            nonzero(denominator));
      }();
      return aten<"logical_and">(range_loss, finite_inputs);
    }();
    if (update_scale == 0) {
      // Multiplying finite inputs first also preserves the sign of a zero update.
      const auto zero_update = aten<"div.Tensor">(
          aten<"mul.Tensor">(m_hat, scalar_for(m_hat, update_scale)), denominator);
      updated = where(repair, add(decayed_parameters, zero_update), updated);
    } else {
      int scale_exponent = 0;
      const double scale_fraction = std::frexp(update_scale, &scale_exponent);
      const auto recovered = [&] {
        const auto m_parts = aten<"frexp.Tensor">(m_hat);
        const auto d_parts = aten<"frexp.Tensor">(denominator);
        const auto& m_fraction = std::get<0>(m_parts);
        const auto& m_exponent = std::get<1>(m_parts);
        const auto& d_fraction = std::get<0>(d_parts);
        const auto& d_exponent = std::get<1>(d_parts);
        const auto fraction = [&] {
          const auto quotient = aten<"div.Tensor">(m_fraction, d_fraction);
          return aten<"mul.Tensor">(quotient, scalar_for(quotient, scale_fraction));
        }();
        const auto exponent = [&] {
          const auto difference = sub(m_exponent, d_exponent);
          return add(difference, scalar_for(difference, std::int64_t{scale_exponent}));
        }();
        const auto scaled_parameters =
            aten<"ldexp.Tensor">(decayed_parameters, aten<"neg">(exponent));
        const auto rescaled = aten<"ldexp.Tensor">(add(scaled_parameters, fraction), exponent);
        // If this scaling overflows, the parameter dwarfs the update at its own precision.
        return where(finite(scaled_parameters), rescaled, decayed_parameters);
      }();
      updated = where(repair, recovered, updated);
    }
  }
  return {std::move(updated), std::move(m), std::move(v)};
}

// The entries of a flat buffer that one `adam_update` takes at once. A longer buffer is updated in
// consecutive parts of this many entries, each written into the results, so the update's temporary
// memory is a few parts at most whatever the parameter's size, where one pass over a large
// parameter (a vocabulary table) holds several temporaries of its size. Every operation of the
// update is elementwise, so each entry has the bits it has in one pass.
constexpr int64_t kAdamPart = int64_t{1} << 22;

std::tuple<Tensor, Tensor, Tensor> adam_update_parts(const Tensor& parameters,
    const Tensor& gradient, const Tensor& first_moment, const Tensor& second_moment, double beta1,
    double oneMinusBeta1, double beta2, double oneMinusBeta2, double firstMomentDenominator,
    double secondMomentDenominator, double epsilon, std::optional<double> decay,
    double updateScale) {
  const int64_t count = parameters.numel();
  if (count <= kAdamPart)
    return adam_update(parameters, gradient, first_moment, second_moment, beta1, oneMinusBeta1,
        beta2, oneMinusBeta2, firstMomentDenominator, secondMomentDenominator, epsilon, decay,
        updateScale);
  auto updated = aten<"empty_like">(parameters);
  auto m = aten<"empty_like">(first_moment);
  auto v = aten<"empty_like">(second_moment);
  for (int64_t start = 0; start < count; start += kAdamPart) {
    const int64_t length = std::min(kAdamPart, count - start);
    const auto part = [&](const Tensor& t) { return aten<"narrow">(t, 0, start, length); };
    const auto [u, m_part, v_part] = adam_update(part(parameters), part(gradient),
        part(first_moment), part(second_moment), beta1, oneMinusBeta1, beta2, oneMinusBeta2,
        firstMomentDenominator, secondMomentDenominator, epsilon, decay, updateScale);
    aten<"copy_">(part(updated), u);
    aten<"copy_">(part(m), m_part);
    aten<"copy_">(part(v), v_part);
  }
  return {std::move(updated), std::move(m), std::move(v)};
}

// The decay of `DecayObj`, an `Option Float`.
std::optional<double> decay_of(b_lean_obj_arg DecayObj) {
  if (lean_is_scalar(DecayObj)) return std::nullopt;
  return lean_unbox_float(lean_ctor_get(DecayObj, 0));
}

// The length of `x` in a flat buffer: its own, rounded up to whole 512-byte blocks.
int64_t padded(const Tensor& x) {
  const int64_t block = 512 / static_cast<int64_t>(x.element_size());
  return (x.numel() + block - 1) / block * block;
}

// The bytes of the storage of `x`, and the address its storage starts at.
int64_t storage_bytes(const Tensor& x) {
  int64_t bytes = 0;
  check(aoti_torch_get_storage_size(x.get(), &bytes));
  return bytes;
}

uintptr_t storage_start(const Tensor& x) {
  return reinterpret_cast<uintptr_t>(x.const_data_ptr()) -
         static_cast<uintptr_t>(x.storage_offset()) * x.element_size();
}

// Whether `x` is not lazily negated: resolving the negation of such a tensor returns it.
bool plain(const Tensor& x) {
  return aten<"resolve_neg">(x).const_data_ptr() == x.const_data_ptr();
}

// Buffers updated together on one flat buffer that holds each at a multiple of 512 bytes, as
// aligned as an allocation of its own: their indices, their offsets there, and its length.
struct FlatGroup {
  std::vector<size_t> members;
  std::vector<int64_t> offsets;
  int64_t total = 0;
};

// The groups of the buffers `xs`: each joins the first group of its dtype whose first buffer
// `joins` it and whose buffers stay within 2^24 bytes together, or else starts one; a larger
// buffer is alone.
template <typename Joins>
std::vector<FlatGroup> flat_groups(const std::vector<Tensor>& xs, Joins joins) {
  constexpr int64_t most = int64_t{1} << 24;
  std::vector<FlatGroup> groups;
  for (size_t i = 0; i < xs.size(); ++i) {
    const auto& x = xs[i];
    const int64_t n = padded(x);
    size_t g = 0;
    while (g < groups.size() &&
           !((groups[g].total + n) * static_cast<int64_t>(x.element_size()) <= most &&
             xs[groups[g].members[0]].scalar_type() == x.scalar_type() &&
             joins(groups[g].members[0], i)))
      ++g;
    if (g == groups.size()) groups.emplace_back();
    groups[g].members.push_back(i);
    groups[g].offsets.push_back(groups[g].total);
    groups[g].total += n;
  }
  return groups;
}

// The flat buffer of the buffers `parts` of `group`. Parts that are the parts of an earlier
// result in this layout, and not lazily negated, are read where they are; others are
// concatenated, with zeros between them.
Tensor flat_of(const std::vector<Tensor>& parts, const FlatGroup& group) {
  const auto& first = parts[group.members[0]];
  const auto element = static_cast<int64_t>(first.element_size());
  bool laid_out = storage_bytes(first) == group.total * element;
  for (size_t k = 0; k < group.members.size() && laid_out; ++k) {
    const auto& part = parts[group.members[k]];
    // The storage of `first`: the same start and, as that storage has no other, size.
    laid_out = part.is_contiguous() && plain(part) &&
               storage_start(part) == storage_start(first) &&
               storage_bytes(part) == storage_bytes(first) &&
               part.storage_offset() == group.offsets[k];
  }
  if (laid_out) return aten<"as_strided">(first, {group.total}, {1}, 0);
  std::optional<Tensor> zeros;
  std::vector<Tensor> pieces;
  for (const auto i : group.members) {
    pieces.push_back(parts[i]);
    const int64_t gap = padded(parts[i]) - parts[i].numel();
    if (gap == 0) continue;
    if (!zeros) zeros = aten<"zeros">({512 / element}, options(first));
    pieces.push_back(aten<"narrow">(*zeros, 0, 0, gap));
  }
  return aten<"cat">(pieces);
}

}  // namespace

// `mean_update` of `means[i]` and `samples[i]` for every `i`, with one weight. The buffers of one
// dtype, up to 2^24 bytes together, are updated at once on one flat buffer (`flat_groups`): one
// sequence of launches instead of one per buffer; a larger buffer is updated alone. The results
// are parts of that buffer. The operations are elementwise, so every result has the bits of its
// own update.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_mean_updates(
    b_lean_obj_arg MeansObj, b_lean_obj_arg SamplesObj, double weight) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_mean_updates, MeansObj, SamplesObj, weight);
  return invoke([&]() {
    const size_t count = lean_array_size(MeansObj);
    require(lean_array_size(SamplesObj) == count, "LibTorch running means: count mismatch");
    std::vector<Tensor> means, samples;
    std::vector<std::optional<Tensor>> results(count);
    for (size_t i = 0; i < count; ++i) {
      means.push_back(flat(lean_array_get_core(MeansObj, i)));
      samples.push_back(flat(lean_array_get_core(SamplesObj, i)));
      same_size(means[i], samples[i], "LibTorch running means: size mismatch");
    }
    // As for one update, the weight is first rounded to the buffers' dtype.
    const auto update = [weight](const Tensor& mean, const Tensor& sample) {
      return mean_update(mean, sample, rounded(weight, mean.scalar_type()));
    };
    for (const auto& group : flat_groups(means, [](size_t, size_t) { return true; })) {
      if (group.members.size() == 1) {
        const auto i = group.members[0];
        results[i] = update(means[i], samples[i]);
        continue;
      }
      const auto updated = update(flat_of(means, group), flat_of(samples, group));
      for (size_t k = 0; k < group.members.size(); ++k) {
        const auto i = group.members[k];
        results[i] = aten<"narrow">(updated, 0, group.offsets[k], means[i].numel());
      }
    }
    lean_object* array = lean_alloc_array(count, count);
    for (size_t i = 0; i < count; ++i) lean_array_set_core(array, i, box(std::move(*results[i])));
    return array;
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_adam_step(
    b_lean_obj_arg ParametersObj,
    b_lean_obj_arg GradientObj,
    b_lean_obj_arg FirstMomentObj,
    b_lean_obj_arg SecondMomentObj,
    double beta1,
    double oneMinusBeta1,
    double beta2,
    double oneMinusBeta2,
    double firstMomentDenominator,
    double secondMomentDenominator,
    double epsilon,
    b_lean_obj_arg DecayObj,
    double updateScale) {
  return invoke([&]() {
    const auto parameters = flat(ParametersObj);
    const auto gradient = flat(GradientObj);
    const auto first_moment = flat(FirstMomentObj);
    const auto second_moment = flat(SecondMomentObj);
    same_size(parameters, gradient, "torchlean_cuda_buffer_adam_step: size mismatch");
    same_size(parameters, first_moment, "torchlean_cuda_buffer_adam_step: size mismatch");
    same_size(parameters, second_moment, "torchlean_cuda_buffer_adam_step: size mismatch");
    auto [updated, m, v] = adam_update_parts(parameters, gradient, first_moment, second_moment,
        beta1, oneMinusBeta1, beta2, oneMinusBeta2, firstMomentDenominator, secondMomentDenominator,
        epsilon, decay_of(DecayObj), updateScale);
    return product(std::move(updated), std::move(m), std::move(v));
  });
}

// `adam_step` of the buffers at every index `i`, with the two denominators at `i`. The buffers of
// one dtype and the same denominators, up to 2^24 bytes together, are updated at once on one flat
// buffer (`flat_groups`), as by `mean_updates`; a larger buffer is updated alone. The moments of
// the results are parts of the flat moments, which the next step reads where they are; each
// updated parameter is copied out to a storage of its own, as a replay region needs of the
// buffers it reads from outside. The operations are elementwise, so every result has the bits of
// its own update.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_adam_steps(
    b_lean_obj_arg ParametersObj, b_lean_obj_arg GradientsObj, b_lean_obj_arg FirstMomentsObj,
    b_lean_obj_arg SecondMomentsObj, double beta1, double oneMinusBeta1, double beta2,
    double oneMinusBeta2, b_lean_obj_arg FirstMomentDenominatorsObj,
    b_lean_obj_arg SecondMomentDenominatorsObj, double epsilon, b_lean_obj_arg DecayObj,
    double updateScale) {
  return invoke([&]() {
    const size_t count = lean_array_size(ParametersObj);
    require(lean_array_size(GradientsObj) == count && lean_array_size(FirstMomentsObj) == count &&
                lean_array_size(SecondMomentsObj) == count &&
                lean_sarray_size(FirstMomentDenominatorsObj) == count &&
                lean_sarray_size(SecondMomentDenominatorsObj) == count,
            "torchlean_cuda_buffer_adam_steps: count mismatch");
    const double* first_denominators = lean_float_array_cptr(FirstMomentDenominatorsObj);
    const double* second_denominators = lean_float_array_cptr(SecondMomentDenominatorsObj);
    std::vector<Tensor> parameters, gradients, first_moments, second_moments;
    for (size_t i = 0; i < count; ++i) {
      parameters.push_back(flat(lean_array_get_core(ParametersObj, i)));
      gradients.push_back(flat(lean_array_get_core(GradientsObj, i)));
      first_moments.push_back(flat(lean_array_get_core(FirstMomentsObj, i)));
      second_moments.push_back(flat(lean_array_get_core(SecondMomentsObj, i)));
      for (const auto* other : {&gradients[i], &first_moments[i], &second_moments[i]})
        same_size(parameters[i], *other, "torchlean_cuda_buffer_adam_steps: size mismatch");
    }
    const auto decay = decay_of(DecayObj);
    const auto update = [&](const Tensor& p, const Tensor& g, const Tensor& m, const Tensor& v,
                            size_t i) {
      return adam_update_parts(p, g, m, v, beta1, oneMinusBeta1, beta2, oneMinusBeta2,
                         first_denominators[i], second_denominators[i], epsilon, decay,
                         updateScale);
    };
    // Buffers join with the same denominators, bit for bit.
    const auto same_denominators = [&](size_t i, size_t j) {
      return std::bit_cast<uint64_t>(first_denominators[i]) ==
                 std::bit_cast<uint64_t>(first_denominators[j]) &&
             std::bit_cast<uint64_t>(second_denominators[i]) ==
                 std::bit_cast<uint64_t>(second_denominators[j]);
    };
    std::vector<std::optional<std::tuple<Tensor, Tensor, Tensor>>> results(count);
    for (const auto& group : flat_groups(parameters, same_denominators)) {
      const auto first = group.members[0];
      if (group.members.size() == 1) {
        results[first] =
            update(parameters[first], gradients[first], first_moments[first],
                   second_moments[first], first);
        continue;
      }
      const auto [updated, m, v] =
          update(flat_of(parameters, group), flat_of(gradients, group),
                 flat_of(first_moments, group), flat_of(second_moments, group), first);
      for (size_t k = 0; k < group.members.size(); ++k) {
        const auto i = group.members[k];
        const auto part = [&](const Tensor& x) {
          return aten<"narrow">(x, 0, group.offsets[k], parameters[i].numel());
        };
        results[i] = std::make_tuple(aten<"clone">(part(updated)), part(m), part(v));
      }
    }
    lean_object* array = lean_alloc_array(count, count);
    for (size_t i = 0; i < count; ++i) {
      auto& [updated, m, v] = *results[i];
      lean_array_set_core(array, i, product(std::move(updated), std::move(m), std::move(v)));
    }
    return array;
  });
}

// The buffers `parts`, of one dtype on one device, as one flat buffer in the layout `flat_groups`
// gives one group: each part at a multiple of 512 bytes, zeros between them. Parts that are already
// the parts of such a buffer in this layout are read where they are (`flat_of`), so a state kept as
// the parts of a flat buffer is not copied again; one part is returned as it is.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_flatten(b_lean_obj_arg PartsObj) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_flatten, PartsObj);
  return invoke([&]() {
    const size_t count = lean_array_size(PartsObj);
    require(count > 0, "torchlean_cuda_buffer_flatten: no parts");
    std::vector<Tensor> parts;
    FlatGroup group;
    for (size_t i = 0; i < count; ++i) {
      parts.push_back(flat(lean_array_get_core(PartsObj, i)));
      require(parts[i].scalar_type() == parts[0].scalar_type(),
              "torchlean_cuda_buffer_flatten: parts of two dtypes");
      require(parts[i].get_device_index() == parts[0].get_device_index(),
              "torchlean_cuda_buffer_flatten: parts on two devices");
      group.members.push_back(i);
      group.offsets.push_back(group.total);
      group.total += padded(parts[i]);
    }
    if (count == 1) return box(std::move(parts[0]));
    return box(flat_of(parts, group));
  });
}

// The parts of `flat` in the layout `torchlean_cuda_buffer_flatten` gives buffers of the sizes of
// `like`: views of `flat`, or each a copy of its own when `copy`.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_unflatten(
    b_lean_obj_arg FlatObj, b_lean_obj_arg LikeObj, uint8_t copy) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_unflatten, FlatObj, LikeObj, copy);
  return invoke([&]() {
    const auto whole = flat(FlatObj);
    const size_t count = lean_array_size(LikeObj);
    std::vector<Tensor> parts;
    int64_t offset = 0;
    for (size_t i = 0; i < count; ++i) {
      const auto like = flat(lean_array_get_core(LikeObj, i));
      require(like.scalar_type() == whole.scalar_type(),
              "torchlean_cuda_buffer_unflatten: a part of another dtype");
      const int64_t n = like.numel();
      require(offset + n <= whole.numel(), "torchlean_cuda_buffer_unflatten: the buffer is short");
      auto part = aten<"narrow">(whole, 0, offset, n);
      parts.push_back(copy ? aten<"clone">(part) : std::move(part));
      offset += padded(like);
    }
    lean_object* array = lean_alloc_array(count, count);
    for (size_t i = 0; i < count; ++i) lean_array_set_core(array, i, box(std::move(parts[i])));
    return array;
  });
}

// The optimizer steps on the host (`Buffer.axpyHost`, `Buffer.adamStepHost`): values held in host
// memory as the little-endian words of a dtype, the layout of `Buffer.toBytesIO`, updated by the
// code of `axpy` and of the CUDA Adam step on host tensors. A malformed operand, or the encoded
// dtype (`scalar_type` rejects it), is an IO error.
extern "C" LEAN_EXPORT lean_obj_res torchlean_host_axpy(
    b_lean_obj_arg A, b_lean_obj_arg B, uint8_t dtype, double c) {
  return io([&] {
    const auto type = scalar_type(dtype);
    const auto a = host_words(A, type, "host axpy: the bytes are not whole words of the dtype");
    const auto b = host_words(B, type, "host axpy: the bytes are not whole words of the dtype");
    TORCHLEAN_CHECK(a.numel() == b.numel(), "host axpy: operands of one size expected");
    return word_bytes(axpy(a, b, c));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_host_adam_step(
    b_lean_obj_arg ParametersObj, b_lean_obj_arg GradientObj, b_lean_obj_arg FirstMomentObj,
    b_lean_obj_arg SecondMomentObj, uint8_t dtype, double beta1, double oneMinusBeta1,
    double beta2, double oneMinusBeta2, double firstMomentDenominator,
    double secondMomentDenominator, double epsilon, b_lean_obj_arg DecayObj,
    double updateScale) {
  return io([&] {
    const auto type = scalar_type(dtype);
    const auto words = [&](b_lean_obj_arg bytes) {
      return host_words(bytes, type, "host Adam step: the bytes are not whole words of the dtype");
    };
    const auto parameters = words(ParametersObj);
    const auto gradient = words(GradientObj);
    const auto first_moment = words(FirstMomentObj);
    const auto second_moment = words(SecondMomentObj);
    TORCHLEAN_CHECK(gradient.numel() == parameters.numel() &&
                        first_moment.numel() == parameters.numel() &&
                        second_moment.numel() == parameters.numel(),
                    "host Adam step: the parameters, gradient and moments differ in length");
    const auto [updated, m, v] = adam_update_parts(parameters, gradient, first_moment,
        second_moment, beta1, oneMinusBeta1, beta2, oneMinusBeta2, firstMomentDenominator,
        secondMomentDenominator, epsilon, decay_of(DecayObj), updateScale);
    // Contiguous before any Lean array is made, so that a failure leaks none.
    const auto u = host_copy(updated), m_host = host_copy(m), v_host = host_copy(v);
    return cons(word_bytes(u), cons(word_bytes(m_host), word_bytes(v_host)));
  });
}

}  // namespace torchlean::elementwise

// Tensor operations

// These functions evaluate TorchLean's buffer operations and selected VJPs. The
// Lean tape owns differentiation; invoke() disables native graph recording.

namespace torchlean::operators {

namespace {

using namespace torchlean;

constexpr double kNegativeInfinity = -std::numeric_limits<double>::infinity();

Tensor device_indices(const std::vector<int64_t>& values, const Tensor& like) {
  // The indices are copied into pinned memory first, so no GPU operation reads the host vector,
  // and the transfer does not block the host; ATen keeps the pinned block until it has run, and a
  // replay's graphs keep the staging the replay gives them.
  auto* staged = torchlean::replay::pinned(kLong, values.size());
  const auto host =
      staged ? *staged : pinned_host(static_cast<int64_t>(values.size()), kLong);
  if (!values.empty())
    std::memcpy(host.mutable_data_ptr(), values.data(), values.size() * sizeof(int64_t));
  profiler::counts.upload_bytes += values.size() * sizeof(int64_t);
  return aten<"to.dtype_layout">(host, options(like).dtype(kLong), true, true);
}

// How a scatter folds its updates into an entry (`ordered_scatter`, `scatter_add_outer`): adds, or
// takes IEEE 754-2019's maximum or minimum of the running value and the update
// (`Context.maximum`/`Context.minimum`: a NaN operand gives that NaN quieted, the running value's
// first, and `+0` is above `-0`).
enum class Fold { sum, maximum, minimum };

// The CUDA source of `combine(acc, x)` of `fold` in `type` ("float" or "double"): IEEE maximum or
// minimum as above, by the bits of the operands (no header is needed).
std::string extremum_source(Fold fold, const std::string& type) {
  const bool single = type == "float";
  const std::string bits = single ? "__float_as_int" : "__double_as_longlong";
  const std::string back = single ? "__int_as_float" : "__longlong_as_double";
  const std::string quiet = single ? "0x00400000" : "0x0008000000000000LL";
  const bool maximum = fold == Fold::maximum;
  return "__device__ " + type + " quiet(" + type + " a) { return " + back + "(" + bits +
         "(a) | " + quiet + "); }\n"
         "__device__ " + type + " combine(" + type + " a, " + type + " b) {\n"
         "  if (a != a) return quiet(a);\n"
         "  if (b != b) return quiet(b);\n"
         "  if (" + (maximum ? "b > a" : "a > b") + ") return b;\n"
         "  if (" + (maximum ? "a > b" : "b > a") + ") return a;\n"
         "  return (" + (maximum ? "" : "!") + "(" + bits + "(a) < 0) && " + (maximum ? "!" : "") +
         "(" + bits + "(b) < 0)) ? b : a;\n"
         "}\n";
}

// The sums of segments of the rows of a rank-two input, each column of a segment folded in order
// from `initial`: a segment of rows r, r + 1, ... gives (((initial + data[r, c]) + data[r + 1, c])
// + ...) in column c, one rounding per row. CUDA segment_reduce computes this "sum" of a rank-two
// input on axis 0 (segment_reduce_forward_kernel in aten/src/ATen/native/cuda/SegmentReduce.cu,
// with a CUB reduction at rank one), but its `str reduce` and `Scalar? initial` cannot
// pass the stable dispatcher, and ATen does not promise the order. A generated kernel therefore
// folds each column of a segment in one thread, in each of the four native dtypes
// (`exact::segments`). TorchLeanTest/CUDA/Numerics.lean checks the order.
// The launch does not wait, so a replay region captures it.
Tensor ordered_segments(const Tensor& data, const std::vector<int64_t>& lengths,
                        double initial = 0.0) {
  require(data.dim() == 2, "LibTorch kernels: ordered segments need rank two");
  const auto dtype = data.scalar_type();
  require(native_real(dtype), "LibTorch kernels: ordered segments need a native real input");
  std::vector<int64_t> offsets{0};
  for (const int64_t length : lengths) {
    require(length >= 0 && length <= data.size(0) - offsets.back(),
            "LibTorch kernels: segment lengths must partition the rows");
    offsets.push_back(offsets.back() + length);
  }
  require(offsets.back() == data.size(0),
          "LibTorch kernels: segment lengths must partition the rows");
  return exact::segments(data, device_indices(offsets, data),
                         static_cast<uint64_t>(lengths.size()), initial);
}

Tensor ordered_columns(const Tensor& matrix) {
  // The fold of a single row is `0 + x`, one launch.
  if (matrix.size(0) == 1) {
    const auto row = torchlean::reshape(matrix, {matrix.size(1)});
    return add(row, scalar_for(row, 0.0));
  }
  return torchlean::reshape(ordered_segments(matrix, {matrix.size(0)}), {matrix.size(1)});
}

Tensor column_sum(const Tensor& matrix, bool ordered) {
  return ordered ? ordered_columns(matrix) : aten<"sum.dim_IntList">(matrix, {0});
}

struct BroadcastShape {
  std::vector<int64_t> input;
  std::vector<int64_t> output;
  std::vector<int64_t> map;
  std::vector<int64_t> input_permutation;
  std::vector<int64_t> expanded_input;
};

BroadcastShape broadcast_shape(b_lean_obj_arg input, b_lean_obj_arg output,
                               b_lean_obj_arg map) {
  BroadcastShape result;
  result.input = shape_array(input);
  result.output = shape_array(output);
  require(lean_is_array(const_cast<lean_object*>(map)),
          "LibTorch kernels: expected Array Nat axis map");
  result.map = dimensions(map, "LibTorch kernels: axis map exceeds UInt32");
  require(result.map.size() == result.output.size(),
          "LibTorch kernels: axis map rank mismatch");
  std::vector<bool> seen(result.input.size(), false);
  for (size_t axis = 0; axis < result.output.size(); ++axis) {
    const int64_t mapped = result.map[axis];
    require(mapped <= static_cast<int64_t>(result.input.size()),
            "LibTorch kernels: broadcast axis out of range");
    if (mapped == 0) {
      result.expanded_input.push_back(1);
      continue;
    }
    const int64_t source = mapped - 1;
    require(!seen[source], "LibTorch kernels: repeated broadcast input axis");
    seen[source] = true;
    const int64_t dim = result.input[source];
    require(dim == 1 || dim == result.output[axis],
            "LibTorch kernels: incompatible broadcast dimension");
    result.input_permutation.push_back(source);
    result.expanded_input.push_back(dim);
  }
  require(std::all_of(seen.begin(), seen.end(), [](bool value) { return value; }),
          "LibTorch kernels: broadcast omits an input axis");
  return result;
}

// The ordered sum of whole rows with the row indices on the host: row `i` of `values` is added
// into row `indices[i]` of `base`, the updates of one row in increasing `i` from its base row, one
// rounding per update (`-0 + x` first, which keeps either zero's sign; a binary16 or bfloat16 sum
// adds with ATen in the dtype, `ordered_segments`); rows at or past the end are ignored.
Tensor scatter_rows(const Tensor& base, const Tensor& values,
                    const std::vector<int64_t>& indices) {
  auto out = aten<"clone">(base);
  if (base.numel() == 0 || indices.empty()) return out;
  std::vector<int64_t> source;
  source.reserve(indices.size());
  for (size_t i = 0; i < indices.size(); ++i) {
    if (indices[i] < base.size(0)) source.push_back(static_cast<int64_t>(i));
  }
  if (source.empty()) return out;

  // The indices already live on the host. A stable sort groups updates while
  // preserving their original order; only touched rows enter the reduction.
  std::stable_sort(source.begin(), source.end(),
                   [&](int64_t a, int64_t b) { return indices[a] < indices[b]; });
  std::vector<int64_t> touched;
  std::vector<int64_t> lengths;
  for (int64_t i : source) {
    if (touched.empty() || touched.back() != indices[i]) {
      touched.push_back(indices[i]);
      lengths.push_back(1);  // Each segment begins with its base value.
    }
    ++lengths.back();
  }
  std::vector<int64_t> order;
  order.reserve(source.size() + touched.size());
  int64_t offset = 0;
  for (size_t group = 0; group < touched.size(); ++group) {
    order.push_back(static_cast<int64_t>(group));
    for (int64_t j = 1; j < lengths[group]; ++j) {
      order.push_back(static_cast<int64_t>(touched.size()) + offset++);
    }
  }
  auto destination = device_indices(touched, base);
  auto grouped = aten<"cat">(
      {aten<"index_select">(base, 0, destination),
       aten<"index_select">(values, 0, device_indices(source, values))}, 0);
  grouped = aten<"index_select">(grouped, 0, device_indices(order, base));
  // -0 + base preserves either sign of zero. Starting from +0 would change a
  // negative-zero base before the first update. Untouched rows remain cloned.
  auto reduced = ordered_segments(grouped, lengths, -0.0);
  aten<"index_copy_">(out, 0, destination, reduced);
  return out;
}

// The positions `base[i] + rest[j]` of an outer sum, in row-major order of `(i, j)`, on the
// operation's device: the host gives the `T` bases and the `R` offsets as arrays, both through the
// device cache of constants (`cached_naturals`), and the device forms the `T * R` sums. An array
// the cache holds is not uploaded again: the bases of index data that do not change (a graph's
// edges, relative-position buckets), which the entries take from `Positions.memo` as the same array
// at every call, and the arrays a pullback reads again; inside a replay region both are re-staged
// at every replay. No index value is read on the host. Each piece is first clamped to 2^62 - 1, so
// the sums stay below 2^63 and do not wrap: a sum with a piece at or past that is a position past
// the end of every buffer (a zero read, a dropped update), as the sum itself would be. The typed
// entries form positions below 2^32, where the clamp changes nothing.
Tensor outer_positions(b_lean_obj_arg base, b_lean_obj_arg rest) {
  const auto piece = [](b_lean_obj_arg array) {
    const auto x = cached_naturals(array, kLong);
    return aten<"minimum">(x, scalar_for(x, (INT64_C(1) << 62) - 1));
  };
  const auto b = piece(base);
  const auto r = piece(rest);
  return torchlean::reshape(add(aten<"unsqueeze">(b, 1), aten<"unsqueeze">(r, 0)),
                         {b.numel() * r.numel()});
}

// The naturals of `array` read on the host, each clamped to 2^62 - 1 as `outer_positions` clamps
// its pieces on the device, so the sum of two is below 2^63 and a clamped sum is past the end of
// every buffer.
std::vector<int64_t> clamped_naturals(b_lean_obj_arg array) {
  constexpr size_t top = (size_t{1} << 62) - 1;
  const size_t n = lean_array_size(array);
  std::vector<int64_t> result;
  result.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    b_lean_obj_arg x = lean_array_get_core(array, i);
    result.push_back(static_cast<int64_t>(lean_is_scalar(x) && lean_unbox(x) < top ? lean_unbox(x)
                                                                                : top));
  }
  return result;
}

// The number of positions of the outer sum of `base` and `rest`, checked against the size limit.
int64_t outer_count(b_lean_obj_arg base, b_lean_obj_arg rest) {
  require(lean_is_array(const_cast<lean_object*>(base)) &&
              lean_is_array(const_cast<lean_object*>(rest)),
          "LibTorch kernels: expected Array Nat positions");
  return static_cast<int64_t>(element_count({static_cast<int64_t>(lean_array_size(base)),
                                             static_cast<int64_t>(lean_array_size(rest))}));
}

// The entries of the flat nonempty `input` at the device positions `positions`; a position at or
// past the end reads zero.
Tensor gather_at(const Tensor& input, const Tensor& positions) {
  const int64_t count = input.numel();
  const auto valid = aten<"lt.Tensor">(positions, scalar_for(positions, count));
  const auto gathered = aten<"index_select">(
      torchlean::reshape(input, {count}), 0,
      aten<"minimum">(positions, scalar_for(positions, count - 1)));
  // Multiplication by zero would leak NaNs from the clamped source entry.
  return aten<"masked_fill.Tensor">(gathered, aten<"logical_not">(valid),
                                    scalar_for(gathered, std::int64_t{0}));
}

// The entries of the flat `input` at the positions `base[i] + rest[j]`, row-major in `(i, j)`; a
// position at or past the end reads zero. Every position is formed and checked on the device, so
// the result is a function of the arrays' sizes and the device values alone.
Tensor gather_outer(const Tensor& input, b_lean_obj_arg base, b_lean_obj_arg rest) {
  const int64_t entries = outer_count(base, rest);
  if (input.numel() == 0 || entries == 0) return aten<"zeros">({entries}, options(input));
  return gather_at(input, outer_positions(base, rest));
}

// The ordered fold on the device: `input` with `values[k]` folded in at `positions[k]` by `fold`,
// each position folded from its entry of `input` through its updates in increasing `k`, one rounding
// per update, as `scatter_rows`'s fold of one-entry rows does (`-0 + x` is `x` for every `x`, and an
// extremum's identity combined with the entry is the entry, a NaN quieted as the first update
// quiets it anyway, so starting from the entry itself gives the same bits). A stable sort of the
// positions groups each position's updates in update order, and one thread folds each group.
// Positions at or past the end are ignored. Binary32 and binary64 only.
// A kernel that reads the updates `values` with the C type of `input` needs both of one dtype on
// one device; a raw call with other buffers is an error, not a misread.
void require_companion(const Tensor& input, const Tensor& values, const char* what) {
  require(values.scalar_type() == input.scalar_type() && values.device() == input.device(),
          what);
}

Tensor ordered_scatter(const Tensor& input, const Tensor& values, const Tensor& positions,
                       Fold fold = Fold::sum) {
  require(native_real(input.scalar_type()) && !sixteen_bit(input.scalar_type()),
          "LibTorch kernels: the ordered scatter needs a binary32 or binary64 input");
  require_companion(input, values,
                    "LibTorch kernels: a scatter's updates need the dtype and device of its input");
  const int64_t count = input.numel();
  const auto x = aten<"contiguous">(torchlean::reshape(input, {count}));
  const auto v = aten<"contiguous">(torchlean::reshape(values, {values.numel()}));
  const auto order = aten<"argsort.stable">(positions, true, 0, false);
  const auto sorted = aten<"contiguous">(aten<"index_select">(positions, 0, order));
  auto out = aten<"clone">(x);
  const std::string type = x.scalar_type() == kFloat ? "float" : "double";
  const std::string step =
      fold == Fold::sum ? "sum + values[order[j]]" : "combine(sum, values[order[j]])";
  const size_t source_key = static_cast<size_t>(fold) * 2 + (x.scalar_type() == kFloat ? 0 : 1);
  const auto& source = kernel_text_of<6>(source_key, [&]() -> std::string {
    return (fold == Fold::sum ? std::string() : extremum_source(fold, type)) +
      "extern \"C\" __global__ void torchlean_kernel(const " + type +
      "* base, const " + type + "* values, const long long* sorted, const long long* order, " +
      type + "* out, unsigned long long count, unsigned long long n) {\n"
      "  unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;\n"
      "  if (k >= n) return;\n"
      "  long long p = sorted[k];\n"
      "  if (p < 0 || (unsigned long long)p >= count || (k > 0 && sorted[k - 1] == p)) return;\n"
      "  " + type + " sum = base[p];\n"
      "  for (unsigned long long j = k; j < n && sorted[j] == p; ++j)\n"
      "    sum = " + step + ";\n"
      "  out[p] = sum;\n"
      "}\n";
  });
  const auto n = static_cast<uint64_t>(positions.numel());
  std::vector<launch> launches{{n, {reinterpret_cast<uint64_t>(x.const_data_ptr()),
                                    reinterpret_cast<uint64_t>(v.const_data_ptr()),
                                    reinterpret_cast<uint64_t>(sorted.const_data_ptr()),
                                    reinterpret_cast<uint64_t>(order.const_data_ptr()),
                                    reinterpret_cast<uint64_t>(out.mutable_data_ptr()),
                                    static_cast<uint64_t>(count), n}}};
  enqueue_rows(source, launches, {x, v, sorted, order, out});
  return out;
}

// The flat `input` with update `values[i * R + j]` folded in at position `base[i] + rest[j]` by
// `fold` (`Fold::sum` adding), in that order; positions at or past the end are ignored. The device
// forms the positions. A sum without deterministic reductions adds with atomics; with them, and for
// every other fold, each position folds its updates in update order (`ordered_scatter`). A binary16
// or bfloat16 ordered sum reads the positions on the host for `scatter_rows`'s sum of one-entry
// rows, each piece clamped as `outer_positions` clamps it (`clamped_naturals`), which no replay can
// capture, so it refuses a replay region; a binary16 or bfloat16 extremum
// never reaches it (`scatter_extremum_outer` runs those in binary32).
Tensor scatter_add_outer(const Tensor& input, const Tensor& values, b_lean_obj_arg base,
                         b_lean_obj_arg rest, Fold fold = Fold::sum) {
  const int64_t count = input.numel();
  const int64_t entries = outer_count(base, rest);
  if (count == 0 || entries == 0) return aten<"clone">(torchlean::reshape(input, {count}));
  if (fold != Fold::sum || unstable::deterministic()) {
    if (!sixteen_bit(input.scalar_type()))
      return ordered_scatter(input, values, outer_positions(base, rest), fold);
    require(fold == Fold::sum, "scatter_add_outer: a binary16 or bfloat16 extremum");
    if (replay::region)
      replay::unreplayable("scatter_add_outer: an ordered binary16 or bfloat16 scatter");
    const auto b = clamped_naturals(base);
    const auto r = clamped_naturals(rest);
    std::vector<int64_t> positions;
    positions.reserve(static_cast<size_t>(entries));
    for (const int64_t i : b)
      for (const int64_t j : r) positions.push_back(i + j);
    return torchlean::reshape(scatter_rows(torchlean::reshape(input, {count, 1}),
                                        torchlean::reshape(values, {entries, 1}), positions),
                           {count});
  }
  // One slot past the end takes the updates of the positions out of range.
  auto out = aten<"cat">({torchlean::reshape(input, {count}), aten<"zeros">({1}, options(input))}, 0);
  const auto positions = outer_positions(base, rest);
  aten<"scatter_add_">(out, 0, aten<"minimum">(positions, scalar_for(positions, count)),
                       torchlean::reshape(values, {entries}));
  return aten<"clone">(aten<"narrow">(out, 0, 0, count));
}

// The flat `input` with each update `values[i * R + j]` folded into the entry at position
// `base[i] + rest[j]` by IEEE maximum (`fold` `Fold::maximum`) or minimum (`Fold::minimum`), as
// `Context.maximum`/`Context.minimum` (`extremum_source`); positions at or past the end are ignored.
// The device forms the positions, so no position is read on the host. With deterministic
// reductions each entry folds its updates in update order from its base entry
// (`scatter_add_outer`'s ordered path), the order of `Tensor.scatter`. Without them each update
// thread folds itself in with a compare-and-swap loop: the extremum of the entry and its updates is
// then the same value in every order, and only the payload of a NaN result can depend on the
// order. A 16-bit input runs in binary32 (exact, since each result is an operand).
Tensor scatter_extremum_outer(const Tensor& input, const Tensor& values, b_lean_obj_arg base,
                              b_lean_obj_arg rest, Fold fold) {
  const int64_t count = input.numel();
  const int64_t entries = outer_count(base, rest);
  const auto dtype = input.scalar_type();
  require(native_real(dtype), "LibTorch kernels: a scatter extremum needs a native real input");
  require_companion(input, values,
                    "LibTorch kernels: a scatter's updates need the dtype and device of its input");
  if (sixteen_bit(dtype))
    return aten<"to.dtype">(scatter_extremum_outer(aten<"to.dtype">(input, kFloat),
                                                   aten<"to.dtype">(values, kFloat), base, rest,
                                                   fold),
                            dtype);
  if (unstable::deterministic()) return scatter_add_outer(input, values, base, rest, fold);
  auto out = aten<"clone">(torchlean::reshape(input, {count}));
  if (count == 0 || entries == 0) return out;
  const auto positions = outer_positions(base, rest);
  const auto x = aten<"contiguous">(torchlean::reshape(values, {entries}));
  const bool single = dtype == kFloat;
  const std::string type = single ? "float" : "double";
  const std::string word = single ? "unsigned int" : "unsigned long long";
  const std::string bits = single ? "__float_as_uint" : "(unsigned long long)__double_as_longlong";
  const std::string back = single ? "__uint_as_float" : "__longlong_as_double";
  const size_t source_key = static_cast<size_t>(fold) * 2 + (single ? 0 : 1);
  const auto& source = kernel_text_of<6>(source_key, [&]() -> std::string {
    return extremum_source(fold, type) +
      "extern \"C\" __global__ void torchlean_kernel(const " + type +
      "* values, const long long* positions, " + type +
      "* out, unsigned long long count, unsigned long long n) {\n"
      "  unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;\n"
      "  if (index >= n) return;\n"
      "  long long p = positions[index];\n"
      "  if (p < 0 || (unsigned long long)p >= count) return;\n"
      "  " + word + "* address = (" + word + "*)(out + p);\n"
      "  " + word + " old = *address, assumed;\n"
      "  do {\n"
      "    assumed = old;\n"
      "    " + word + " next = " + bits + "(combine(" + back + "(assumed), values[index]));\n"
      "    if (next == assumed) return;\n"
      "    old = atomicCAS(address, assumed, next);\n"
      "  } while (assumed != old);\n"
      "}\n";
  });
  const auto n = static_cast<uint64_t>(entries);
  std::vector<launch> launches{{n, {reinterpret_cast<uint64_t>(x.const_data_ptr()),
                                    reinterpret_cast<uint64_t>(positions.const_data_ptr()),
                                    reinterpret_cast<uint64_t>(out.mutable_data_ptr()),
                                    static_cast<uint64_t>(count), n}}};
  enqueue_rows(source, launches, {x, positions, out});
  return out;
}

// Whether `a` ties `b` entrywise: equal, or both NaN (`Tensor.isExtremumTie`).
Tensor extremum_tie(const Tensor& a, const Tensor& b) {
  return aten<"logical_or">(aten<"eq.Tensor">(a, b),
                            aten<"logical_and">(aten<"isnan">(a), aten<"isnan">(b)));
}

// The pullback of `scatter_extremum_outer(input, values, base, rest)` with output `output` at the
// cotangent `gradient`, `Tensor.scatterExtremumBackward` with the base included: the participants
// of an output entry that tie it (`extremum_tie`), its base entry and the updates landing there,
// share its cotangent evenly, the cotangent divided once by their exact integer count
// (`divide_by_counts`); the others receive +0, and so do updates past the end.
// The counts are integer atomic additions, so the result does not depend on their order.
std::tuple<Tensor, Tensor> scatter_extremum_outer_backward(
    const Tensor& input, const Tensor& values, const Tensor& output, const Tensor& gradient,
    b_lean_obj_arg base, b_lean_obj_arg rest) {
  const int64_t count = input.numel();
  const int64_t entries = outer_count(base, rest);
  const auto x = torchlean::reshape(input, {count});
  const auto y = torchlean::reshape(output, {count});
  const auto g = torchlean::reshape(gradient, {count});
  const auto updates = torchlean::reshape(values, {entries});
  const auto base_tie = extremum_tie(x, y);
  if (count == 0 || entries == 0) {
    const auto share = aten<"div.Tensor">(g, aten<"to.dtype">(base_tie, x.scalar_type()));
    return {aten<"where.self">(base_tie, share, aten<"zeros_like">(share)),
            aten<"zeros">({entries}, options(x))};
  }
  const auto positions = outer_positions(base, rest);
  const auto update_tie =
      aten<"logical_and">(extremum_tie(updates, gather_at(y, positions)),
                          aten<"lt.Tensor">(positions, scalar_for(positions, count)));
  auto counts = aten<"zeros">({count + 1}, options(x).dtype(kLong));
  aten<"scatter_add_">(counts, 0, aten<"minimum">(positions, scalar_for(positions, count)),
                       aten<"to.dtype">(update_tie, kLong));
  const auto total =
      add(aten<"narrow">(counts, 0, 0, count), aten<"to.dtype">(base_tie, kLong));
  // A count is at most `entries + 1` (`count_bound` reads the largest from `2^29` entries on).
  const auto share = divide_by_counts(
      g, total, count_bound(total, static_cast<uint64_t>(entries) + 1, x.scalar_type(),
                            "scatter extremum pullback: a count bound read"));
  const auto shared = gather_at(share, positions);
  return {aten<"where.self">(base_tie, share, aten<"zeros_like">(share)),
          aten<"where.self">(update_tie, shared, aten<"zeros_like">(shared))};
}

// Mutate only freshly allocated spectra, never a borrowed Lean buffer.
void real_endpoints(Tensor& spectrum, int64_t length, int64_t axis) {
  const auto imaginary = aten<"imag">(spectrum);
  aten<"zero_">(aten<"select.int">(imaginary, axis, 0));
  if (length % 2 == 0) aten<"zero_">(aten<"select.int">(imaginary, axis, length / 2));
}

Tensor inverse_real_fft(b_lean_obj_arg input, uint32_t batch, uint32_t n, bool normalized) {
  require(n > 0, "irfft1dPacked: length must be positive");
  auto packed = checked(input, {batch, n / 2 + 1, 2});
  element_count({batch, n});
  if (batch == 0) return aten<"empty.memory_format">({0}, options(packed));
  auto spectrum = aten<"clone">(aten<"view_as_complex">(aten<"contiguous">(packed)));
  real_endpoints(spectrum, n, 1);
  // Explicit n distinguishes odd/even lengths with the same half-spectrum shape.
  // The unnormalized transform avoids scaling large spectra up or tiny outputs down.
  // fft_irfft(spectrum, n, 1, norm) with norm "backward" or "forward", whose `str? norm` the
  // stable dispatcher cannot pass: on a spectrum of n / 2 + 1 entries it is _fft_c2r with
  // normalization 2 (divide by n) or 0 (none).
  return aten<"_fft_c2r">(spectrum, {1}, normalized ? 2 : 0, n);
}

// Evaluate h[t] = a[t] h[t-1] + b[t] left to right with one rounded product and one rounded sum
// per step, the order of TorchLean.StateSpace.scanStates and of its adjoint recurrence.
Tensor affine_scan(const Tensor& a, const Tensor& b, const Tensor& initial) {
  const int64_t steps = b.size(0);
  if (steps == 0 || b.size(1) == 0) return aten<"empty_like">(b);
  auto result = aten<"empty_like">(b);
  auto state = initial;
  for (int64_t t = 0; t < steps; ++t) {
    state = add(aten<"mul.Tensor">(aten<"select.int">(a, 0, t), state),
                aten<"select.int">(b, 0, t));
    aten<"copy_">(aten<"select.int">(result, 0, t), state);
  }
  return result;
}

// The layout of a scan coefficient, the constructor index of `LibTorch.Buffer.ScanCoefficients`:
// one per channel, used at every step, or one row per step.
enum class ScanCoefficients : uint8_t { shared = 0, per_step = 1 };

ScanCoefficients scan_coefficients(uint8_t layout) {
  TORCHLEAN_CHECK(layout <= 1, "selectiveScan: unknown coefficient layout");
  return static_cast<ScanCoefficients>(layout);
}

struct ScanInputs {
  Tensor a;
  Tensor b;
  Tensor x;
  Tensor initial;
  ScanCoefficients layout_a;
  ScanCoefficients layout_b;
};

// A coefficient in `layout`, as a `steps × state` matrix: a shared one expanded over the steps.
Tensor scan_coefficient(b_lean_obj_arg object, uint32_t steps, uint32_t state,
                        ScanCoefficients layout) {
  if (layout == ScanCoefficients::per_step) return checked(object, {steps, state});
  return aten<"expand">(aten<"unsqueeze">(checked(object, {state}), 0), {steps, state});
}

ScanInputs scan_inputs(b_lean_obj_arg a, b_lean_obj_arg b, b_lean_obj_arg x,
                       b_lean_obj_arg initial, uint32_t steps, uint32_t state, uint8_t layout_a,
                       uint8_t layout_b) {
  const auto shape_a = scan_coefficients(layout_a);
  const auto shape_b = scan_coefficients(layout_b);
  return {scan_coefficient(a, steps, state, shape_a), scan_coefficient(b, steps, state, shape_b),
          checked(x, {steps, state}), checked(initial, {state}), shape_a, shape_b};
}

// The gradient of a coefficient in `layout` from its `steps × state` contributions: a shared
// coefficient adds them from +0 in increasing t, the order of
// TorchLean.Tensor.scanCoefficientBackward.
Tensor scan_coefficient_gradient(const Tensor& contributions, ScanCoefficients layout) {
  return layout == ScanCoefficients::shared ? ordered_columns(contributions) : contributions;
}

// The gradients of `a` (bit 0 of `need`), `b` (bit 1), `x` (bit 2) and the initial state (bit 3);
// an unrequested one is an empty buffer.
lean_obj_res scan_backward(const ScanInputs& inputs, const Tensor& output,
                           const Tensor& dy, uint32_t need) {
  const int64_t steps = inputs.x.size(0);
  const int64_t state = inputs.x.size(1);
  const auto wanted = [&](uint32_t bit, auto&& make) {
    return (need & bit) ? make() : no_entries(inputs.x);
  };
  if (steps == 0 || state == 0) {
    auto zeros = [&](ScanCoefficients layout) {
      return layout == ScanCoefficients::shared
                 ? aten<"zeros">({state}, options(inputs.x))
                 : aten<"zeros">({steps, state}, options(inputs.x));
    };
    return product(wanted(1u, [&] { return zeros(inputs.layout_a); }),
                   wanted(2u, [&] { return zeros(inputs.layout_b); }),
                   wanted(4u, [&] { return aten<"zeros_like">(inputs.x); }),
                   wanted(8u, [&] { return aten<"zeros_like">(inputs.initial); }));
  }
  // Reverse recurrence: g[t] = dy[t] + a[t+1] * g[t+1].
  // The final step adds (+0) * (-0) = -0, the identity of rounded addition, so g[T-1] = dy[T-1]
  // exactly as in StateSpace.scanAdjoints, without reading a coefficient beyond the sequence.
  auto shifted = aten<"cat">(
      {aten<"narrow">(inputs.a, 0, 1, steps - 1),
       aten<"zeros">({1, state}, options(inputs.a))}, 0);
  auto g = aten<"flip">(affine_scan(aten<"flip">(shifted, {0}), aten<"flip">(dy, {0}),
                                    full_like(inputs.initial, -0.0)), {0});
  return product(
      wanted(1u, [&] {
        auto previous = aten<"cat">(
            {aten<"unsqueeze">(inputs.initial, 0), aten<"narrow">(output, 0, 0, steps - 1)}, 0);
        return scan_coefficient_gradient(aten<"mul.Tensor">(g, previous), inputs.layout_a);
      }),
      wanted(2u, [&] {
        return scan_coefficient_gradient(aten<"mul.Tensor">(g, inputs.x), inputs.layout_b);
      }),
      wanted(4u, [&] { return aten<"mul.Tensor">(g, inputs.b); }),
      wanted(8u, [&] {
        return aten<"mul.Tensor">(aten<"select.int">(g, 0, 0), aten<"select.int">(inputs.a, 0, 0));
      }));
}

}  // namespace

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_reduce_max_by_row(
    b_lean_obj_arg input, uint32_t rows, uint32_t cols) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_reduce_max_by_row, input, rows, cols);
  return invoke([&] {
    auto x = checked(input, {rows, cols});
    return box(rows == 0 || cols == 0 ? aten<"zeros">({rows}, options(x))
                                     : exact::extremum(x, rows, cols, 1, true,
                                                       exact::Nans::ignore));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_argmax_mask_by_row(
    b_lean_obj_arg input, uint32_t rows, uint32_t cols) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_argmax_mask_by_row, input, rows, cols);
  return invoke([&] {
    const auto x = checked(input, {rows, cols});
    auto mask = aten<"zeros_like">(x);
    if (rows != 0 && cols != 0) {
      // scatter_.src with ones, as scatter_.value with 1 (see log_normalizer).
      const auto pivot = aten<"argmax">(x, 1, true);
      aten<"scatter_.src">(mask, 1, pivot, aten<"ones">(pivot.sizes(), options(x)));
    }
    return box(std::move(mask));
  });
}

// One for the entries of each row that fewer than k entries of the row beat, zero elsewhere
// (`MoE.isKept`): x_j ranks above x_i when x_j > x_i, or when x_i is NaN and x_j is not
// (`MoE.above`), and entry j beats entry i when x_j ranks above x_i, or when neither ranks above
// the other and j < i. That keeps min(k, cols) entries, NaN last. The order of "beats" is the
// stable ascending sort of -x: -x_j < -x_i exactly when x_j > x_i, a NaN sorts after every number,
// equal keys (`0` and `-0` among them) and NaNs keep their index order, so the entries the mask
// keeps are the first k of that sort. One sort per row, O(cols log cols), in place of the cols^2
// comparisons of each entry with every other. Replayable: device operations only, as
// `argmax_mask_by_row`.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_top_k_mask_by_row(
    b_lean_obj_arg input, uint32_t rows, uint32_t cols, uint32_t k) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_top_k_mask_by_row, input, rows, cols, k);
  return invoke([&] {
    auto x = checked(input, {rows, cols});
    auto mask = aten<"zeros_like">(x);
    const int64_t kept = std::min<int64_t>(k, cols);
    if (rows == 0 || kept == 0) return box(std::move(mask));
    const auto order = aten<"argsort.stable">(aten<"neg">(x), true, 1, false);
    const auto first = aten<"slice.Tensor">(order, 1, 0, kept, 1);
    // scatter_.src with ones, as scatter_.value with 1 (see log_normalizer).
    aten<"scatter_.src">(mask, 1, first, aten<"ones">(first.sizes(), options(x)));
    return box(std::move(mask));
  });
}

// The maximum (`largest`) or minimum of a `(outer, extent, inner)` view of the input along its
// middle axis, `Tensor.reduce .max` / `.min` in every order: the IEEE 754-2019 `maximum` and
// `minimum` are associative and commutative, so the fold is any order's. A NaN propagates; at a
// zero result the maximum is `0` when the fiber holds a `0`, the minimum `-0` when it holds a
// `-0` (`exact::extremum`, one launch for each level of parts). As an `[outer, inner]` tensor.
static Tensor extremum_along(const Tensor& x, bool largest) {
  return torchlean::reshape(
      exact::extremum(x, static_cast<uint64_t>(x.size(0)), static_cast<uint64_t>(x.size(1)),
                      static_cast<uint64_t>(x.size(2)), largest, exact::Nans::propagate),
      {x.size(0), x.size(2)});
}

static Tensor extremum_view(b_lean_obj_arg input, uint32_t outer, uint32_t extent,
                            uint32_t inner) {
  const auto x = checked(input, {outer, extent, inner});
  require(extent != 0, "extremumAxis: the reduced axis must be nonempty");
  return x;
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_extremum_axis(
    b_lean_obj_arg input, uint32_t outer, uint32_t extent, uint32_t inner, uint8_t largest) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_extremum_axis, input, outer, extent, inner,
                       largest);
  return invoke([&] {
    return box(torchlean::reshape(extremum_along(extremum_view(input, outer, extent, inner),
                                              largest != 0),
                               {static_cast<int64_t>(outer) * inner}));
  });
}

// The pullback of `extremum_axis`, `Tensor.reduceBackward` at `.max` / `.min`: each output's
// cotangent divided once by the number of entries of its fiber equal to the extremum
// (`isExtremumTie`: `==`, or both NaN) goes to each of them, and zero to the others.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_extremum_axis_bwd(
    b_lean_obj_arg input, b_lean_obj_arg gradient, uint32_t outer, uint32_t extent,
    uint32_t inner, uint8_t largest) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_extremum_axis_bwd, input, gradient, outer, extent,
                       inner, largest);
  return invoke([&] {
    const auto x = extremum_view(input, outer, extent, inner);
    const auto g = aten<"unsqueeze">(checked(gradient, {outer, inner}), 1);
    const auto y = aten<"unsqueeze">(extremum_along(x, largest != 0), 1);
    const auto tie = aten<"logical_or">(
        aten<"eq.Tensor">(x, y), aten<"logical_and">(aten<"isnan">(x), aten<"isnan">(y)));
    const auto count = aten<"sum.dim_IntList">(aten<"to.dtype">(tie, kLong), {1}, true);
    // A count is at most `extent` (`count_bound` reads the largest from `2^29` on).
    const auto share = divide_by_counts(
        g, count,
        count_bound(count, extent, x.scalar_type(), "extremum pullback: a count bound read"));
    return box(torchlean::reshape(where(tie, share, scalar_for(x, 0.0)),
                               {static_cast<int64_t>(outer) * extent * inner}));
  });
}

// The hard-masked softmax of each row of the `[rows, cols]` scores, where the mask holds
// `period * cols` entries for a `period` dividing `rows` and row `r` reads mask row `r % period`:
// `period = rows` for a mask of every row, the rows of one matrix for a mask that every matrix of a
// batch shares. The steps are a `-inf` at every blocked score, `+0` on a row the mask allows
// nowhere, ATen's softmax, and `+0` at every blocked entry and on every such row. Only the mask
// determines whether a row is empty; allowed nonfinite scores keep their softmax arithmetic. A mask
// of the scores' dtype takes its word steps in two kernels around ATen's softmax
// (`exact::masked_rows`), which select what the `masked_fill` steps select, so the results are
// theirs.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_hard_masked_softmax_by_row(
    b_lean_obj_arg scores, b_lean_obj_arg mask, uint32_t rows, uint32_t cols) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_hard_masked_softmax_by_row, scores, mask, rows, cols);
  return invoke([&] {
    const auto x = checked(scores, {rows, cols});
    const auto entries = static_cast<uint64_t>(tensor(mask).numel());
    const uint64_t period = cols == 0 ? rows : entries / cols;
    require(period != 0 ? uint64_t{rows} % period == 0 && period * cols == entries : rows == 0,
            "maskedSoftmaxByRow: the mask must hold a number of rows that divides the rows");
    const auto m = checked(mask, {static_cast<uint32_t>(period), cols});
    if (rows == 0 || cols == 0) return box(aten<"empty_like">(x));
    const auto dtype = x.scalar_type();
    if (m.scalar_type() == dtype &&
        (dtype == kFloat || dtype == kDouble || dtype == kHalf || dtype == kBFloat16)) {
      auto probabilities =
          aten<"softmax.int">(exact::masked_rows(x, m, nullptr, rows, cols, period), 1);
      return box(exact::masked_rows(x, m, &probabilities, rows, cols, period));
    }
    // The rows as `[rows / period, period, cols]` matrices, over which the mask broadcasts.
    const auto view = torchlean::reshape(
        x, {static_cast<int64_t>(rows / period), static_cast<int64_t>(period), cols});
    const auto allowed = aten<"ne.Tensor">(m, scalar_for(m, std::int64_t{0}));
    const auto masked = aten<"masked_fill.Tensor">(view, aten<"logical_not">(allowed),
                                                   scalar_for(view, kNegativeInfinity));
    const auto empty = aten<"logical_not">(aten<"any.dim">(allowed, 1, true));
    const auto probabilities = aten<"softmax.int">(
        aten<"masked_fill.Tensor">(masked, empty, scalar_for(masked, std::int64_t{0})), 2);
    return box(torchlean::reshape(
        aten<"masked_fill.Tensor">(probabilities,
                                   aten<"logical_or">(aten<"logical_not">(allowed), empty),
                                   scalar_for(probabilities, std::int64_t{0})),
        {rows, cols}));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_concat1d(
    b_lean_obj_arg first, b_lean_obj_arg second, uint32_t n, uint32_t m) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_concat1d, first, second, n, m);
  return invoke([&] {
    auto* a = torchlean_cuda_buffer_unbox(first);
    auto* b = torchlean_cuda_buffer_unbox(second);
    if (a->format || b->format) {
      require(same_format(a->format, b->format) && a->width == b->width && a->tensor &&
                b->tensor && a->size == n && b->size == m,
              "concat: incompatible encoded buffers");
      on(*a->tensor);
      on(*b->tensor);
      return encoded(aten<"cat">({*a->tensor, *b->tensor}), a->format, a->width);
    }
    return box(aten<"cat">({checked(first, {n}), checked(second, {m})}));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_slice1d(
    b_lean_obj_arg input, uint32_t n, uint32_t start, uint32_t length) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_slice1d, input, n, start, length);
  return invoke([&] {
    auto* buffer = torchlean_cuda_buffer_unbox(input);
    if (buffer->format) {
      require(buffer->tensor && buffer->size == n && start <= n && length <= n - start,
                "slice: invalid encoded buffer or extent");
      return encoded(aten<"clone">(aten<"narrow">(*buffer->tensor, 0,
                                                  static_cast<int64_t>(start * buffer->width),
                                                  static_cast<int64_t>(length * buffer->width))),
                     buffer->format, buffer->width);
    }
    auto x = checked(input, {n});
    require(start <= n && length <= n - start, "slice1d: slice out of bounds");
    return box(aten<"clone">(aten<"narrow">(x, 0, start, length)));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_div_count(
    b_lean_obj_arg input, uint64_t count) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_div_count, input, count);
  return invoke([&] { return box(divide_by_count(tensor(input), count)); });
}

// The normalization row kernels: one generated kernel normalizes every row of a batch, group,
// instance or layer normalization, one block of `thread_lanes` threads a row. A thread folds the
// row's entries `threadIdx.x, threadIdx.x + thread_lanes, ...` in that order and the block adds
// the threads' partial results in a fixed tree, so a row's sums have one order on every run and
// every device: the kernels are deterministic and a replay captures them. Their order is not
// ATen's, which is implementation-defined too; every other operation is the IEEE operation of
// ATen's composite of the same normalization, in the same dtype, without contraction
// (`--fmad=false`).

// The device scalars of `dtype`: its storage type `S`, the type `C` ATen computes it in (binary32
// for binary16 and bfloat16, its opmath type), `load` and `store` between them, `R`, which rounds a
// `C` result to the dtype as ATen rounds the result of each operation, `of_double`, the rounding of
// a host binary64 constant (`Buffer.full`, through binary32 for a 16-bit dtype as `c10::Half` and
// `c10::BFloat16` convert), `count_quotient`, `divide_by_count`'s exact quotient rounded once, and
// `A`, the type a kernel's row sums accumulate in before each is rounded to the dtype: binary64 for
// binary32 and binary64, binary32 (`C`) for the 16-bit dtypes.
static std::string normalization_scalars(ScalarType dtype) {
  // Binary64 and binary32 compute in their own type; the quotient of binary32 is the binary64
  // quotient rounded once, and of binary64 the binary64 quotient itself.
  if (dtype == kDouble || dtype == kFloat) {
    return std::string("typedef ") + (dtype == kDouble ? "double" : "float") + R"CUDA( S;
typedef S C;
typedef double A;
__device__ __forceinline__ C load(S x) { return x; }
__device__ __forceinline__ S store(C x) { return x; }
__device__ __forceinline__ C R(C x) { return x; }
__device__ __forceinline__ C of_double(double x) { return (C)x; }
__device__ __forceinline__ C count_quotient(C s, double n) { return (C)((double)s / n); }
)CUDA";
  }
  // Round to nearest, ties to even, from binary32; a NaN stays a quiet NaN with its sign.
  const std::string conversions = dtype == kHalf ? R"CUDA(
__device__ __forceinline__ unsigned short to16(float f) {
  const unsigned int x = __float_as_uint(f), sign = (x >> 16) & 0x8000u, a = x & 0x7fffffffu;
  if (a > 0x7f800000u) return (unsigned short)(sign | 0x7e00u | ((a >> 13) & 0x3ffu));
  if (a >= 0x477ff000u) return (unsigned short)(sign | 0x7c00u);
  if (a < 0x38800000u)
    return (unsigned short)(sign | (unsigned int)rintf(__uint_as_float(a) * 16777216.0f));
  const unsigned int r = a + 0xfffu + ((a >> 13) & 1u) - 0x38000000u;
  return (unsigned short)(sign | (r >> 13));
}
__device__ __forceinline__ float from16(unsigned short h) {
  const unsigned int sign = ((unsigned int)h & 0x8000u) << 16, e = (h >> 10) & 0x1fu,
                     m = h & 0x3ffu;
  if (e == 0) {
    const float v = (float)m * 5.9604644775390625e-8f;
    return sign ? -v : v;
  }
  if (e == 31) return __uint_as_float(sign | 0x7f800000u | (m << 13));
  return __uint_as_float(sign | ((e + 112u) << 23) | (m << 13));
}
)CUDA"
                                                   : R"CUDA(
__device__ __forceinline__ unsigned short to16(float f) {
  const unsigned int x = __float_as_uint(f);
  if ((x & 0x7fffffffu) > 0x7f800000u) return (unsigned short)((x >> 16) | 0x40u);
  return (unsigned short)((x + 0x7fffu + ((x >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float from16(unsigned short h) {
  return __uint_as_float((unsigned int)h << 16);
}
)CUDA";
  return conversions + R"CUDA(
typedef unsigned short S;
typedef float C;
typedef float A;
__device__ __forceinline__ C load(S x) { return from16(x); }
__device__ __forceinline__ S store(C x) { return to16(x); }
__device__ __forceinline__ C R(C x) { return from16(to16(x)); }
__device__ __forceinline__ C of_double(double x) { return R((float)x); }
__device__ __forceinline__ C count_quotient(C s, double n) {
  const double wide = (double)s;
  float r = (float)(wide / n);
  const double residual = wide - (double)r * n;
  if (isfinite(residual) && residual != 0.0 && (__float_as_uint(r) & 1u) == 0u)
    r = nextafterf(r, residual > 0.0 ? __int_as_float(0x7f800000) : __int_as_float(0xff800000));
  return R(r);
}
)CUDA";
}

// The block reductions of the row kernels, for blocks of a power-of-two width, in one fixed tree
// (`block_reduce`, with the combiner `f`): the sum of the threads' values and their largest
// (`larger`, which the kernels also call per thread), with a NaN skipped (`skip`) or kept. Every
// thread of the block calls them.
static constexpr char normalization_reductions[] = R"CUDA(
template <typename T, typename F> __device__ T block_reduce(T v, T* shared, F f) {
  shared[threadIdx.x] = v;
  __syncthreads();
  for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) shared[threadIdx.x] = f(shared[threadIdx.x], shared[threadIdx.x + s]);
    __syncthreads();
  }
  const T result = shared[0];
  __syncthreads();
  return result;
}
template <typename T> __device__ T larger(T a, T b, bool skip) {
  if (skip) return b > a ? b : a;
  return a != a ? a : (b != b || b > a ? b : a);
}
struct Sum {
  template <typename T> __device__ T operator()(T a, T b) const { return a + b; }
};
struct Larger {
  bool skip;
  template <typename T> __device__ T operator()(T a, T b) const { return larger(a, b, skip); }
};
template <typename T> __device__ T block_sum(T v, T* shared) {
  return block_reduce(v, shared, Sum{});
}
template <typename T> __device__ T block_max(T v, T* shared, bool skip) {
  return block_reduce(v, shared, Larger{skip});
}
)CUDA";

// The bits of a binary64 kernel argument.
static uint64_t double_bits(double value) {
  uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof bits);
  return bits;
}

// The pass of `batchNormNode` (`TorchLean.NN.LibTorch.Kernel`) on every channel `c` of an
// `(outer, channels, inner)` view of `input`, whose row is its `outer * inner` entries at `c`, in
// `input`'s dtype: the mean `m` of the row (its sum divided once by the count), the centered row
// `x - m`, its scale `maximum(largest magnitude, root[c])` with NaNs skipped in the magnitudes,
// the scaled row `(x - m) / scale`, the mean `q` of its squares, the standard deviation
// `std = sqrt(q + epsilon / scale / scale)` for `epsilon` rounded to the dtype and the normalized
// row `scaled / std`. Returns the flag of each row (NaN where a centered entry is not finite, else
// zero), the normalized input in `input`'s layout, `1 / std` and the scale. The rescaled steps of
// a flagged row are `exact::rescaled`'s. The two row sums accumulate in `A` and are rounded to the
// dtype once, as the pullback's do.
static std::tuple<Tensor, Tensor, Tensor, Tensor> batch_norm_rows(
    const Tensor& input, const Tensor& root, uint32_t outer, uint32_t channels, uint32_t inner,
    double epsilon) {
  const auto x = aten<"contiguous">(input);
  const auto r = aten<"contiguous">(root);
  const auto xhat = aten<"empty_like">(x);
  const auto flag = aten<"empty_like">(r);
  const auto inverse = aten<"empty_like">(r);
  const auto scale = aten<"empty_like">(r);
  const size_t source_key = static_cast<size_t>(x.scalar_type());
  const auto& source = kernel_text_of<32>(source_key, [&]() -> std::string {
    return normalization_scalars(x.scalar_type()) + normalization_reductions +
      R"CUDA(
extern "C" __global__ void torchlean_kernel(const S* x, const S* root, S* xhat, S* flag,
    S* inverse, S* scale_out, unsigned long long epsilon_bits, unsigned long long outer, unsigned long long channels, unsigned long long inner) {
  __shared__ C shared[256];
  __shared__ A sums[256];
  const unsigned long long c = blockIdx.x, n = outer * inner, lanes = blockDim.x;
  const auto at = [&](unsigned long long j) {
    return (j / inner * channels + c) * inner + j % inner;
  };
  A sum = 0;
  for (unsigned long long j = threadIdx.x; j < n; j += lanes) sum = sum + (A)load(x[at(j)]);
  const C mean = count_quotient(R((C)block_sum(sum, sums)), (double)n);
  C largest = -__int_as_float(0x7f800000);
  bool infinite = false;
  for (unsigned long long j = threadIdx.x; j < n; j += lanes) {
    const C centered = R(load(x[at(j)]) - mean);
    infinite = infinite || !isfinite(centered);
    const C magnitude = fabs(centered);
    if (magnitude > largest) largest = magnitude;
  }
  largest = block_max(largest, shared, true);
  const bool flagged = __syncthreads_or(infinite);
  const C r = load(root[c]);
  const C scale = r != r ? r : (largest > r ? largest : r);
  A squares = 0;
  for (unsigned long long j = threadIdx.x; j < n; j += lanes) {
    const C scaled = R(R(load(x[at(j)]) - mean) / scale);
    squares = squares + (A)R(scaled * scaled);
  }
  const C mean_square = count_quotient(R((C)block_sum(squares, sums)), (double)n);
  const C epsilon = of_double(__longlong_as_double((long long)epsilon_bits));
  const C stabilizer = R(R(epsilon / scale) / scale);
  const C deviation = R(sqrt(R(mean_square + stabilizer)));
  for (unsigned long long j = threadIdx.x; j < n; j += lanes) {
    const C scaled = R(R(load(x[at(j)]) - mean) / scale);
    xhat[at(j)] = store(R(scaled / deviation));
  }
  if (threadIdx.x == 0) {
    flag[c] = store(flagged ? (C)__int_as_float(0x7fc00000) : (C)0);
    inverse[c] = store(R((C)1 / deviation));
    scale_out[c] = store(scale);
  }
}
)CUDA";
  });
  std::vector<launch> launches{
      {static_cast<uint64_t>(channels) * thread_lanes,
       {address(x), address(r), address(xhat), address(flag), address(inverse), address(scale),
        double_bits(epsilon), outer, channels, inner}}};
  enqueue_rows(source, launches, {x, r, xhat, flag, inverse, scale});
  return {flag, xhat, inverse, scale};
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_batch_norm_rows(
    b_lean_obj_arg input, b_lean_obj_arg root, uint32_t outer, uint32_t channels, uint32_t inner,
    double epsilon) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_batch_norm_rows, input, root, outer, channels, inner,
                       epsilon);
  return invoke([&] {
    require(channels > 0 && outer > 0 && inner > 0,
            "batchNormRows: every extent must be positive");
    require(channels < (uint32_t{1} << 31), "batchNormRows: too many channels for one launch");
    const auto x = checked(input, {outer, channels, inner});
    const auto r = checked(root, {channels});
    require(native_real(x.scalar_type()) && r.scalar_type() == x.scalar_type(),
            "batchNormRows: the input and the root must share a native dtype");
    auto [flag, xhat, inverse, scale] = batch_norm_rows(x, r, outer, channels, inner, epsilon);
    return product(std::move(flag), torchlean::reshape(xhat, {static_cast<int64_t>(outer) *
                                                           channels * inner}),
                   std::move(inverse), std::move(scale));
  });
}

// The pullback of `batch_norm_rows`'s normalization, `BatchNorm.normalizedBackward` with the scale
// and the bias: for each channel `c` with cotangent `dy` on its row and the row's normalized input
// `xhat`, `dbeta = sum dy`, `dgamma = sum (dy * xhat)`, and with `d = dy * gamma[c]` and the row
// means `m1` of `d` and `m2` of `d * xhat` (sums divided once by the count),
// `dx = invstd[c] * ((d - m1) - xhat * m2)`, in the dtype, in one kernel. The four sums accumulate
// in `A`, each addition rounded to `A` in the kernel's fixed order (strided partial sums, then the
// tree), and are rounded to the dtype once, so in binary32 a long row's partial sums keep 29 more
// bits than binary32 sums before `d - m1` and `xhat * m2` cancel; they are not exact sums.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_batch_norm_rows_bwd(
    b_lean_obj_arg dout, b_lean_obj_arg normalized, b_lean_obj_arg gamma, b_lean_obj_arg invstd,
    uint32_t outer, uint32_t channels, uint32_t inner) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_batch_norm_rows_bwd, dout, normalized, gamma,
                       invstd, outer, channels, inner);
  return invoke([&] {
    require(channels > 0 && outer > 0 && inner > 0,
            "batchNormRowsBwd: every extent must be positive");
    require(channels < (uint32_t{1} << 31), "batchNormRowsBwd: too many channels for one launch");
    const auto dy = aten<"contiguous">(checked(dout, {outer, channels, inner}));
    const auto xhat = aten<"contiguous">(checked(normalized, {outer, channels, inner}));
    const auto weight = aten<"contiguous">(checked(gamma, {channels}));
    const auto inverse = aten<"contiguous">(checked(invstd, {channels}));
    const auto dtype = dy.scalar_type();
    require(native_real(dtype) && xhat.scalar_type() == dtype && weight.scalar_type() == dtype &&
                inverse.scalar_type() == dtype,
            "batchNormRowsBwd: the buffers must share a native dtype");
    const auto dx = aten<"empty_like">(dy);
    const auto dgamma = aten<"empty_like">(weight);
    const auto dbeta = aten<"empty_like">(weight);
    const auto& source = kernel_text_of<32>(static_cast<size_t>(dtype), [&]() -> std::string {
      return normalization_scalars(dtype) + normalization_reductions + R"CUDA(
extern "C" __global__ void torchlean_kernel(const S* dy, const S* xhat, const S* gamma,
    const S* invstd, S* dx, S* dgamma, S* dbeta, unsigned long long outer,
    unsigned long long channels, unsigned long long inner) {
  __shared__ A shared[256];
  const unsigned long long c = blockIdx.x, n = outer * inner, lanes = blockDim.x;
  const auto at = [&](unsigned long long j) {
    return (j / inner * channels + c) * inner + j % inner;
  };
  const C g = load(gamma[c]);
  A bias = 0, scale = 0, first = 0, second = 0;
  for (unsigned long long j = threadIdx.x; j < n; j += lanes) {
    const C d = load(dy[at(j)]), h = load(xhat[at(j)]);
    const C weighted = R(d * g);
    bias = bias + (A)d;
    scale = scale + (A)R(d * h);
    first = first + (A)weighted;
    second = second + (A)R(weighted * h);
  }
  const C sum_dy = R((C)block_sum(bias, shared));
  const C sum_dyh = R((C)block_sum(scale, shared));
  const C m1 = count_quotient(R((C)block_sum(first, shared)), (double)n);
  const C m2 = count_quotient(R((C)block_sum(second, shared)), (double)n);
  const C inverse = load(invstd[c]);
  for (unsigned long long j = threadIdx.x; j < n; j += lanes) {
    const C h = load(xhat[at(j)]);
    const C weighted = R(load(dy[at(j)]) * g);
    dx[at(j)] = store(R(inverse * R(R(weighted - m1) - R(h * m2))));
  }
  if (threadIdx.x == 0) {
    dgamma[c] = store(sum_dyh);
    dbeta[c] = store(sum_dy);
  }
}
)CUDA";
    });
    std::vector<launch> launches{
        {static_cast<uint64_t>(channels) * thread_lanes,
         {address(dy), address(xhat), address(weight), address(inverse), address(dx),
          address(dgamma), address(dbeta), outer, channels, inner}}};
    enqueue_rows(source, launches, {dy, xhat, weight, inverse, dx, dgamma, dbeta});
    return product(torchlean::reshape(dx, {static_cast<int64_t>(outer) * channels * inner}),
                   dgamma, dbeta);
  });
}

// The first or the rescaled pass of the layer normalization (`layer_norm_fwd`) on every row of
// the `(rows, cols)` matrix `x`, in binary64, in one kernel: with `input = x / p` (`p = 1` in the
// first pass), the centered row `input - sum / cols`, its scale `maximum(amax |centered|, root)`
// for `root = sqrt |epsilon| / p` (NaNs kept), `scaled = centered / scale`, the deviation
// `scaled - sum scaled / cols`, the variance `sum deviation^2 / cols + stabilizer`, with the
// stabilizer `epsilon / scale / scale`, or with `rescaled` `copysign((root / scale)^2, epsilon)`,
// and `std = sqrt variance`. Returns the scale, `scaled / std` in `out` (binary32 or binary64)
// and `1 / std`, the first and last as `(rows, 1)` binary64 columns.
static std::tuple<Tensor, Tensor, Tensor> layer_norm_rows(const Tensor& input, ScalarType out,
                                                          uint32_t rows, uint32_t cols,
                                                          double epsilon, double p,
                                                          bool rescaled) {
  require(rows < (uint32_t{1} << 31), "layerNormFwd: too many rows for one launch");
  const auto x = aten<"contiguous">(input);
  const auto in = x.scalar_type();
  require(in == kFloat || in == kDouble, "layerNormFwd: binary32 or binary64 rows expected");
  const auto column = options(x).dtype(kDouble);
  const auto scale = aten<"empty.memory_format">({rows, 1}, column);
  const auto reciprocal = aten<"empty.memory_format">({rows, 1}, column);
  const auto normalized = aten<"empty.memory_format">({rows, cols}, options(x).dtype(out));
  const size_t source_key = (in == kFloat ? 0 : 2) + (out == kFloat ? 0 : 1);
  const auto& source = kernel_text_of<4>(source_key, [&]() -> std::string {
    return std::string("typedef ") + (in == kFloat ? "float" : "double") +
      " IN;\ntypedef " + (out == kFloat ? "float" : "double") + " OUT;\n" +
      normalization_reductions + R"CUDA(
extern "C" __global__ void torchlean_kernel(const IN* x, OUT* normalized, double* scale_out,
    double* reciprocal_out, unsigned long long epsilon_bits, unsigned long long p_bits,
    unsigned long long rescaled, unsigned long long cols) {
  __shared__ double shared[256];
  const unsigned long long row = blockIdx.x, lanes = blockDim.x;
  const IN* xs = x + row * cols;
  OUT* ys = normalized + row * cols;
  const double epsilon = __longlong_as_double((long long)epsilon_bits);
  const double p = __longlong_as_double((long long)p_bits), count = (double)cols;
  const auto value = [&](unsigned long long j) {
    return rescaled ? (double)xs[j] / p : (double)xs[j];
  };
  double sum = 0;
  for (unsigned long long j = threadIdx.x; j < cols; j += lanes) sum = sum + value(j);
  const double mean = block_sum(sum, shared) / count;
  double largest = -__longlong_as_double(0x7ff0000000000000LL);
  for (unsigned long long j = threadIdx.x; j < cols; j += lanes)
    largest = larger(largest, fabs(value(j) - mean), false);
  largest = block_max(largest, shared, false);
  const double root = rescaled ? sqrt(fabs(epsilon)) / p : sqrt(fabs(epsilon));
  const double scale = largest != largest ? largest
      : (root != root ? root : (largest > root ? largest : root));
  double shifted = 0;
  for (unsigned long long j = threadIdx.x; j < cols; j += lanes)
    shifted = shifted + (value(j) - mean) / scale;
  const double center = block_sum(shifted, shared) / count;
  double squares = 0;
  for (unsigned long long j = threadIdx.x; j < cols; j += lanes) {
    const double deviation = (value(j) - mean) / scale - center;
    squares = squares + deviation * deviation;
  }
  double stabilizer;
  if (rescaled) {
    const double ratio = root / scale;
    stabilizer = copysign(ratio * ratio, epsilon);
  } else {
    stabilizer = epsilon / scale / scale;
  }
  const double deviation = sqrt(block_sum(squares, shared) / count + stabilizer);
  for (unsigned long long j = threadIdx.x; j < cols; j += lanes)
    ys[j] = (OUT)(((value(j) - mean) / scale) / deviation);
  if (threadIdx.x == 0) {
    scale_out[row] = scale;
    reciprocal_out[row] = 1.0 / deviation;
  }
}
)CUDA";
  });
  std::vector<launch> launches{
      {static_cast<uint64_t>(rows) * thread_lanes,
       {address(x), address(normalized), address(scale), address(reciprocal),
        double_bits(epsilon), double_bits(p), rescaled ? 1u : 0u, cols}}};
  enqueue_rows(source, launches, {x, normalized, scale, reciprocal});
  return {scale, normalized, reciprocal};
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_layer_norm_fwd(
    b_lean_obj_arg input, b_lean_obj_arg gamma, b_lean_obj_arg beta,
    uint32_t rows, uint32_t cols, double epsilon) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_layer_norm_fwd, input, gamma, beta, rows, cols,
                       epsilon);
  return invoke([&] {
    require(rows > 0 && cols > 0, "layerNormFwd: dimensions must be positive");
    const auto matrix = checked(input, {rows, cols});
    auto weight = checked(gamma, {cols});
    auto bias = checked(beta, {cols});
    const auto dtype = weight.scalar_type();
    // Normalization.normalizedRows on the rows of the input, in binary64, one kernel a pass
    // (`layer_norm_rows`): the scale of each row, its normalized entries and the reciprocal of its
    // standard deviation. Each centered row is divided by its scale, the IEEE maximum of its
    // largest magnitude and the root, before it is squared, and the stabilizer of the scale takes
    // the place of epsilon in the variance. The variance of the scaled row centers it again, and
    // its root is taken as it stands. The binary64 row keeps the double-centered intermediate that
    // TorchLean's large-common-offset regression needs, which binary32 `native_layer_norm` loses.
    // A 16-bit row is widened first and its normalized entries are rounded from binary64 by ATen.
    const auto x = sixteen_bit(matrix.scalar_type()) ? aten<"to.dtype">(matrix, kDouble) : matrix;
    const auto written = dtype == kFloat ? kFloat : kDouble;
    const auto pass = [&](double p, bool rescaled) {
      auto [scale, normalized, reciprocal] =
          layer_norm_rows(x, written, rows, cols, epsilon, p, rescaled);
      if (written != dtype) normalized = aten<"to.dtype">(normalized, dtype);
      return std::tuple{std::move(scale), std::move(normalized), std::move(reciprocal)};
    };
    auto [scale, normalized, reciprocal] = pass(1.0, false);
    auto inverse = aten<"to.dtype">(aten<"div.Tensor">(reciprocal, scale), dtype);
    // A row's scale is not finite where a centered entry or epsilon is not finite, as where the
    // row's sum overflows binary64. In such a row, a normalized entry or inverse standard
    // deviation that is not finite is that of the rescaled steps of normalizedRows, where that is
    // finite (Tensor.orFiniteWhere): on the row divided by p = 2 ^ (floor(log2 cols) + 2), with
    // r = sqrt |epsilon| / p in place of sqrt |epsilon| and (r / scale) ^ 2 with the sign of
    // epsilon in place of epsilon / scale / scale, so that the scale is positive wherever r is,
    // also where epsilon / p ^ 2 underflows. These steps run in binary64, where r is at least
    // 2 ^ -570 at a nonzero epsilon for every cols below 2 ^ 32. The inverse standard deviation
    // 1 / std / scale / p falls back to 1 / std / p / scale where it is not finite in the dtype.
    // r is the first pass's device root divided by p, so a host that flushes subnormal operands
    // does not make it zero at a subnormal epsilon.
    //
    // The rescaled steps can replace a value only for binary64 buffers at a finite epsilon, so
    // only those compute them, on every call, and the replacement is selected on the device:
    // no flag is read on the host. A row of a narrower dtype (binary32, binary16, bfloat16) has
    // entries below 2^128 in magnitude, so with finite entries its binary64 sum, mean and centered
    // entries are finite and, at a finite epsilon, so is its scale; a row whose scale is not
    // finite has an infinite or NaN entry, the same entry of the rescaled row is infinite or NaN,
    // its rescaled scale is infinite or NaN (ATen's amax and maximum propagate NaN), and every
    // rescaled normalized entry and inverse standard deviation is NaN, never taken. At an infinite
    // or NaN epsilon the rescaled stabilizer (r / scale) ^ 2 is NaN in every row (r and the
    // rescaled scale are infinite or NaN), so neither is taken in any dtype.
    if (dtype == kDouble && std::isfinite(epsilon)) {
      const auto overflowed = aten<"logical_not">(finite(scale));
      const double p = std::ldexp(1.0, 33 - __builtin_clz(cols));
      const auto power = full({1, 1}, p, options(scale));
      const auto [rescaled_scale, rescaled_normalized, rescaled_reciprocal] = pass(p, true);
      const auto replace = [&](const Tensor& value, const Tensor& fallback) {
        const auto taken = aten<"logical_and">(
            aten<"logical_and">(overflowed, aten<"logical_not">(finite(value))), finite(fallback));
        return aten<"where.self">(taken, fallback, value);
      };
      normalized = replace(normalized, rescaled_normalized);
      const auto quotient = [](const Tensor& a, const Tensor& b, const Tensor& c) {
        return aten<"div.Tensor">(aten<"div.Tensor">(a, b), c);
      };
      const auto first =
          aten<"to.dtype">(quotient(rescaled_reciprocal, rescaled_scale, power), dtype);
      const auto second =
          aten<"to.dtype">(quotient(rescaled_reciprocal, power, rescaled_scale), dtype);
      inverse = replace(inverse, aten<"where.self">(finite(first), first, second));
    }
    return product(add(aten<"mul.Tensor">(normalized, weight), bias), normalized, inverse);
  });
}

// The gradients of the input (bit 0 of `need`), the scale (bit 1) and the bias (bit 2); an
// unrequested one is an empty buffer.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_layer_norm_bwd(
    b_lean_obj_arg dout, b_lean_obj_arg normalized, b_lean_obj_arg invstd,
    b_lean_obj_arg gamma, uint32_t rows, uint32_t cols, uint32_t need) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_layer_norm_bwd, dout, normalized, invstd, gamma, rows,
                       cols, need);
  return invoke([&] {
    require(rows > 0 && cols > 0, "layerNormBwd: dimensions must be positive");
    auto dy = checked(dout, {rows, cols});
    auto xhat = checked(normalized, {rows, cols});
    auto inverse = checked(invstd, {rows, 1});
    auto weight = checked(gamma, {cols});
    const auto input_gradient = [&] {
      auto dxhat = aten<"mul.Tensor">(dy, weight);
      // LayerNorm.backward on the saved xhat and rstd (reconstructing native_layer_norm inputs
      // would change this VJP): rstd * ((dxhat - mean dxhat) - xhat * mean (dxhat * xhat)), each
      // mean a row sum divided once by the column count.
      auto mean = divide_by_count(aten<"sum.dim_IntList">(dxhat, {1}, true), cols);
      auto mean_xhat = divide_by_count(
          aten<"sum.dim_IntList">(aten<"mul.Tensor">(dxhat, xhat), {1}, true), cols);
      return aten<"mul.Tensor">(
          inverse, sub(sub(dxhat, mean), aten<"mul.Tensor">(xhat, mean_xhat)));
    };
    return product((need & 1u) ? input_gradient() : no_entries(dy),
                   (need & 2u) ? aten<"sum.dim_IntList">(aten<"mul.Tensor">(dy, xhat), {0})
                               : no_entries(dy),
                   (need & 4u) ? aten<"sum.dim_IntList">(dy, {0}) : no_entries(dy));
  });
}

namespace {

// PyTorch's CUDA build keeps its linear-algebra kernels (`geqrf`, `linalg_householder_product`
// and the rest) in libtorch_cuda_linalg, which it loads on the process's first call of one of
// them; two threads making that first call at once fail ("lazy wrapper should be called at most
// once"). So the first call of this function in the process factors a 1 × 1 matrix on `like`'s
// device while every other caller waits, and the library is loaded before any of them goes on.
// Every export that calls an ATen linear-algebra operator calls this first.
void load_linear_algebra(const Tensor& like) {
  static std::once_flag loaded;
  std::call_once(loaded, [&] { aten<"geqrf">(aten<"ones">({1, 1}, options(like))); });
}

}  // namespace

// The orthogonal factor of a Householder QR factorization of an `n × n` matrix, each column
// multiplied by the sign of the triangular factor's diagonal entry
// (`TorchLean.Tensor.householderQ`). `linalg_qr`'s `str mode` cannot pass the stable dispatcher,
// so this calls the two steps of its reduced mode: `geqrf`, whose result holds the triangular
// factor on and above its diagonal, and the product of its Householder reflectors.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_householder_q(
    b_lean_obj_arg object, uint32_t n) {
  return invoke([&] {
    auto a = checked(object, {n, n});
    TORCHLEAN_CHECK(!sixteen_bit(a.scalar_type()),
                    "householderQ: QR factorization supports binary32 and binary64 only, so SOAP "
                    "cannot train in binary16 or bfloat16");
    load_linear_algebra(a);
    const auto factors = aten<"geqrf">(a);
    const auto q = aten<"linalg_householder_product">(factors[0], factors[1]);
    const auto diagonal = aten<"diagonal">(factors[0]);
    const auto ones = aten<"ones_like">(diagonal);
    const auto sign = where(
        aten<"lt.Tensor">(diagonal, scalar_for(diagonal, std::int64_t{0})), aten<"neg">(ones), ones);
    return box(torchlean::reshape(
        aten<"contiguous">(aten<"mul.Tensor">(q, aten<"unsqueeze">(sign, 0))), {-1}));
  });
}

// The `m × n` matrix `object` with its rows and columns reindexed, `y[i, j] = x[rows[i], cols[j]]`.
// Entries are copied, not computed, so every value keeps its bits.
// The row-major `m × n` matrix `x` with its rows and columns reindexed by device index buffers,
// `y[i, j] = x[rows[i], cols[j]]`: `rows` holds `m` and `cols` `n` integers, each below its extent,
// in any floating-point dtype (exact up to 2^24 in binary32). Entries are copied, so every value
// keeps its bits, and nothing is read on the host.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_reindex(
    b_lean_obj_arg object, uint32_t m, uint32_t n, b_lean_obj_arg rows, b_lean_obj_arg cols) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_reindex, object, m, n, rows, cols);
  return invoke([&] {
    auto x = checked(object, {m, n});
    const auto r = aten<"to.dtype">(checked(rows, {m}), kLong);
    const auto c = aten<"to.dtype">(checked(cols, {n}), kLong);
    const auto selected = aten<"index_select">(aten<"index_select">(x, 0, r), 1, c);
    return box(torchlean::reshape(aten<"contiguous">(selected), {-1}));
  });
}

// `TorchLean.optim.SOAP.refreshBasis`'s order on the device, in one generated kernel of one block:
// for the `k × k` matrices `basis` and `product = statistic · basis` (binary32 or binary64), the
// estimate of column `j` is the left fold `((0 + t[0, j]) + t[1, j]) + ...` of the terms
// `t = basis * product`, each the product in the buffers' dtype converted to the scalar `A`
// (binary64 when `wide`, else binary32), in `A`; then thread 0 sorts the indices `0, ..., k - 1`
// as `List.mergeSort` does with `le i j = !(e[j] > e[i])`: split at `(k + 1) / 2`, sort both
// halves, merge taking the left one's head when `le` holds. That is the specification's order
// for every estimate, NaN included. Returns the order as binary64 integers and `product` with
// its columns in that order.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_eigen_order(
    b_lean_obj_arg basis_object, b_lean_obj_arg product_object, uint32_t k, uint8_t wide) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_eigen_order, basis_object, product_object, k, wide);
  return invoke([&] {
    const auto basis = aten<"contiguous">(checked(basis_object, {k, k}));
    const auto image = aten<"contiguous">(checked(product_object, {k, k}));
    const auto dtype = basis.scalar_type();
    require((dtype == kFloat || dtype == kDouble) && image.scalar_type() == dtype,
            "eigenOrder: binary32 or binary64 matrices of one dtype expected");
    require(k < (uint32_t{1} << 30), "eigenOrder: the matrices are too large");
    const auto order = aten<"empty.memory_format">({k}, options(basis).dtype(kDouble));
    if (k == 0) return product(order, torchlean::reshape(image, {-1}));
    const auto scratch = aten<"empty.memory_format">(
        {3 * static_cast<int64_t>(k)}, options(basis).dtype(kLong));
    const size_t source_key = (dtype == kFloat ? 0 : 2) + (wide ? 1 : 0);
    const auto& source = kernel_text_of<4>(source_key, [&]() -> std::string {
      return std::string("typedef ") + (dtype == kFloat ? "float" : "double") +
        " D;\ntypedef " + (wide ? "double" : "float") + R"CUDA( A;
// List.mergeSort's tree without recursion: each frame is a range, sorted by its first half
// ((n + 1) / 2 entries), then its second half, then their merge.
__device__ void merge_sort(long long* a, long long* tmp, long long n, const A* e) {
  long long start[64], length[64];
  int stage[64], top = 0;
  start[0] = 0;
  length[0] = n;
  stage[0] = 0;
  top = 1;
  while (top > 0) {
    const int f = top - 1;
    const long long len = length[f], h = (len + 1) / 2, base = start[f];
    if (len < 2) { --top; continue; }
    if (stage[f] < 2) {
      const long long child = stage[f] == 0 ? base : base + h;
      const long long size = stage[f] == 0 ? h : len - h;
      ++stage[f];
      start[top] = child;
      length[top] = size;
      stage[top] = 0;
      ++top;
      continue;
    }
    long long* x = a + base;
    long long i = 0, j = h, o = 0;
    while (i < h && j < len) {
      if (!(e[x[j]] > e[x[i]])) tmp[o++] = x[i++];
      else tmp[o++] = x[j++];
    }
    while (i < h) tmp[o++] = x[i++];
    while (j < len) tmp[o++] = x[j++];
    for (o = 0; o < len; ++o) x[o] = tmp[o];
    --top;
  }
}
extern "C" __global__ void torchlean_kernel(const D* basis, const D* product, double* order,
    long long* scratch, unsigned long long k) {
  A* estimates = (A*)scratch;
  long long* index = scratch + k;
  long long* tmp = scratch + 2 * k;
  for (unsigned long long j = threadIdx.x; j < k; j += blockDim.x) {
    A sum = 0;
    for (unsigned long long i = 0; i < k; ++i) {
      const D term = basis[i * k + j] * product[i * k + j];
      sum = sum + (A)term;
    }
    estimates[j] = sum;
    index[j] = (long long)j;
  }
  __syncthreads();
  if (threadIdx.x != 0) return;
  merge_sort(index, tmp, (long long)k, estimates);
  for (unsigned long long j = 0; j < k; ++j) order[j] = (double)index[j];
}
)CUDA";
    });
    std::vector<launch> launches{
        {thread_lanes,
         {address(basis), address(image), address(order), address(scratch), k}}};
    enqueue_rows(source, launches, {basis, image, order, scratch});
    const auto columns = aten<"index_select">(image, 1, aten<"to.dtype">(order, kLong));
    return product(order, torchlean::reshape(aten<"contiguous">(columns), {-1}));
  });
}

// Whether the largest magnitude of the buffer's entries, NaN entries ignored, is not finite: an
// infinite entry, or every entry NaN. One guard reads the answer.
extern "C" LEAN_EXPORT uint8_t torchlean_cuda_buffer_largest_nonfinite(b_lean_obj_arg object) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_largest_nonfinite, object);
  return invoke([&]() -> uint8_t {
    const auto x = tensor(object);
    if (x.numel() == 0) return 0;
    const auto largest =
        exact::extremum(aten<"abs">(x), 1, static_cast<uint64_t>(x.numel()), 1, true,
                        exact::Nans::ignore);
    return torchlean::replay::guard(
               aten<"logical_not">(aten<"all">(aten<"isfinite">(largest)))) ? 1 : 0;
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_rfft1d_packed(
    b_lean_obj_arg input, uint32_t batch, uint32_t n) {
  return invoke([&] {
    require(n > 0, "rfft1dPacked: length must be positive");
    auto x = checked(input, {batch, n});
    element_count({batch, n / 2 + 1, 2});
    if (batch == 0) return box(aten<"empty.memory_format">({0}, options(x)));
    // norm "backward" is fft_rfft's default None, the `str? norm` the stable dispatcher passes.
    return box(aten<"view_as_real">(aten<"fft_rfft">(x, n, 1)));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_irfft1d_packed(
    b_lean_obj_arg input, uint32_t batch, uint32_t n, uint8_t normalized) {
  return invoke([&] { return box(inverse_real_fft(input, batch, n, normalized != 0)); });
}

// `LibTorch.Buffer.selectiveScan`: the states of the diagonal scan, each coefficient in its
// layout `layout_a` or `layout_b`.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_selective_scan_diag_fwd(
    b_lean_obj_arg a, b_lean_obj_arg b, b_lean_obj_arg x, b_lean_obj_arg initial,
    uint32_t steps, uint32_t state, uint8_t layout_a, uint8_t layout_b) {
  return invoke([&] {
    auto inputs = scan_inputs(a, b, x, initial, steps, state, layout_a, layout_b);
    return box(affine_scan(inputs.a, aten<"mul.Tensor">(inputs.b, inputs.x), inputs.initial));
  });
}

// `LibTorch.Buffer.selectiveScanBackward`: the gradients of the four inputs, each coefficient's
// in its layout.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_selective_scan_diag_bwd(
    b_lean_obj_arg a, b_lean_obj_arg b, b_lean_obj_arg x, b_lean_obj_arg initial,
    b_lean_obj_arg output, b_lean_obj_arg dout, uint32_t steps, uint32_t state, uint8_t layout_a,
    uint8_t layout_b, uint32_t need) {
  return invoke([&] {
    auto inputs = scan_inputs(a, b, x, initial, steps, state, layout_a, layout_b);
    return scan_backward(inputs, checked(output, {steps, state}), checked(dout, {steps, state}),
                         need);
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_broadcast_to(
    b_lean_obj_arg input, b_lean_obj_arg input_dims,
    b_lean_obj_arg output_dims, b_lean_obj_arg axis_map) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_broadcast_to,
                       input, input_dims, output_dims, axis_map);
  return invoke([&] {
    auto shape = broadcast_shape(input_dims, output_dims, axis_map);
    const auto value = tensor(input);
    require_size(value, shape.input);
    // An input with a zero extent broadcasts to an output with that extent.
    if (element_count(shape.output) == 0) return box(no_entries(value));
    // Where nothing expands and the input's axes keep their order, the output's words are the
    // input's in order, and it shares them as a copy does (`share`).
    if (element_count(shape.output) == element_count(shape.input) &&
        std::is_sorted(shape.input_permutation.begin(), shape.input_permutation.end())) {
      return box(torchlean::share(value));
    }
    auto x = torchlean::reshape(value, shape.input);
    return box(aten<"clone">(aten<"expand">(
        torchlean::reshape(aten<"permute">(x, shape.input_permutation), shape.expanded_input),
        shape.output)));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_reduce_from_broadcast(
    b_lean_obj_arg dout, b_lean_obj_arg input_dims,
    b_lean_obj_arg output_dims, b_lean_obj_arg axis_map) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_reduce_from_broadcast,
                       dout, input_dims, output_dims, axis_map);
  return invoke([&] {
    auto shape = broadcast_shape(input_dims, output_dims, axis_map);
    const auto value = tensor(dout);
    require_size(value, shape.output);
    const int64_t input_size = element_count(shape.input);
    if (input_size == 0 || element_count(shape.output) == 0) {
      return box(aten<"zeros">({input_size}, options(value)));
    }
    auto dy = torchlean::reshape(value, shape.output);
    std::vector<int64_t> permutation;
    std::vector<int64_t> kept(shape.input.size(), -1);
    for (size_t axis = 0; axis < shape.map.size(); ++axis) {
      const int64_t mapped = shape.map[axis];
      if (mapped == 0 || shape.input[mapped - 1] == 1) {
        permutation.push_back(static_cast<int64_t>(axis));
      } else {
        kept[mapped - 1] = static_cast<int64_t>(axis);
      }
    }
    for (int64_t axis : kept) {
      if (axis >= 0) permutation.push_back(axis);
    }
    // Reduced coordinates come first in their original row-major order;
    // surviving axes are then arranged in input order.
    auto matrix = torchlean::reshape(aten<"permute">(dy, permutation),
                                  {dy.numel() / input_size, input_size});
    return box(column_sum(matrix, unstable::deterministic()));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_swap_adjacent_at_depth(
    b_lean_obj_arg input, b_lean_obj_arg dims, uint32_t depth) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_swap_adjacent_at_depth,
                       input, dims, depth);
  return invoke([&] {
    auto shape = shape_array(dims);
    require(static_cast<uint64_t>(depth) + 1 < shape.size(),
            "swapAdjacentAtDepth: invalid depth");
    const auto value = tensor(input);
    require_size(value, shape);
    if (element_count(shape) == 0) return box(no_entries(value));
    return box(aten<"clone">(
        aten<"transpose.int">(torchlean::reshape(value, shape), depth,
                              static_cast<int64_t>(depth) + 1)));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_reduce_sum_axis(
    b_lean_obj_arg input, b_lean_obj_arg dims, uint32_t axis) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_reduce_sum_axis,
                       input, dims, axis);
  return invoke([&] {
    auto shape = shape_array(dims);
    const auto value = tensor(input);
    require_size(value, shape);
    if (shape.empty()) return box(aten<"clone">(torchlean::reshape(value, shape)));
    require(axis < shape.size(), "reduceSumAxis: invalid axis");
    // The sums of an empty input are empty sums, `+0`; their number is checked, since the other
    // extents of an empty shape are not bounded by its size.
    if (element_count(shape) == 0) {
      std::vector<int64_t> output_shape;
      for (size_t i = 0; i < shape.size(); ++i)
        if (i != axis) output_shape.push_back(shape[i]);
      return box(aten<"zeros">({element_count(output_shape)}, options(value)));
    }
    // A nonempty input holds `outer * extent * inner` entries, so neither product overflows.
    int64_t outer = 1, inner = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
      if (i < axis) outer *= shape[i];
      if (i > axis) inner *= shape[i];
    }
    if (!unstable::deterministic()) {
      return box(aten<"sum.dim_IntList">(torchlean::reshape(value, shape), {axis}));
    }
    // The fold in order along the axis of the `[outer, extent, inner]` view, read in place; a
    // native buffer holds one of the four dtypes `exact::ordered` folds.
    return box(exact::ordered(value, outer, shape[axis], inner));
  });
}

// Replayable: the positions are uploaded through `upload_naturals` and formed on the device, so a
// replay re-stages the index vectors of every call.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_gather_outer(
    b_lean_obj_arg input, uint32_t count, b_lean_obj_arg base, b_lean_obj_arg rest) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_gather_outer, input, count, base, rest);
  return invoke([&] { return box(gather_outer(checked(input, {count}), base, rest)); });
}

// Replayable as `gather_outer`, except a binary16 or bfloat16 scatter with deterministic
// reductions, which refuses the region (`scatter_add_outer`).
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_scatter_add_outer(
    b_lean_obj_arg input, b_lean_obj_arg values, uint32_t count, b_lean_obj_arg base,
    b_lean_obj_arg rest) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_scatter_add_outer, input, values, count, base, rest);
  return invoke([&] {
    const auto entries = outer_count(base, rest);
    return box(scatter_add_outer(checked(input, {count}), checked(values, {entries}), base, rest));
  });
}

// `input` (`count` entries) with the updates folded in at the outer-sum positions by IEEE maximum
// (`maximum` true) or minimum (`scatter_extremum_outer`). Replayable as `gather_outer`.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_scatter_extremum_outer(
    b_lean_obj_arg input, b_lean_obj_arg values, uint32_t count, b_lean_obj_arg base,
    b_lean_obj_arg rest, uint8_t maximum) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_scatter_extremum_outer, input, values, count, base,
                       rest, maximum);
  return invoke([&] {
    const auto entries = outer_count(base, rest);
    return box(scatter_extremum_outer(checked(input, {count}), checked(values, {entries}), base,
                                      rest, maximum ? Fold::maximum : Fold::minimum));
  });
}

// The base and update pullbacks of `torchlean_cuda_buffer_scatter_extremum_outer` at its output and
// a cotangent, in that order (`scatter_extremum_outer_backward`). Replayable as `gather_outer`.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_scatter_extremum_outer_bwd(
    b_lean_obj_arg input, b_lean_obj_arg values, b_lean_obj_arg output, b_lean_obj_arg gradient,
    uint32_t count, b_lean_obj_arg base, b_lean_obj_arg rest) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_scatter_extremum_outer_bwd, input, values, output,
                       gradient, count, base, rest);
  return invoke([&] {
    const auto entries = outer_count(base, rest);
    auto [dx, dv] = scatter_extremum_outer_backward(
        checked(input, {count}), checked(values, {entries}), checked(output, {count}),
        checked(gradient, {count}), base, rest);
    return product(std::move(dx), std::move(dv));
  });
}

// The buffer of shape `dims` reversed along each axis of `axes`, which are distinct and below the
// rank. Entries are copied, so every value keeps its bits.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_flip(
    b_lean_obj_arg input, b_lean_obj_arg dims, b_lean_obj_arg axes) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_flip, input, dims, axes);
  return invoke([&] {
    const auto shape = shape_array(dims);
    const auto value = tensor(input);
    require_size(value, shape);
    const auto reversed = dimensions(axes, "flip: axis exceeds UInt32");
    std::vector<bool> seen(shape.size(), false);
    for (const int64_t axis : reversed) {
      require(axis < static_cast<int64_t>(shape.size()), "flip: axis out of range");
      require(!seen[axis], "flip: repeated axis");
      seen[axis] = true;
    }
    if (element_count(shape) == 0) return box(no_entries(value));
    if (reversed.empty()) return box(aten<"clone">(torchlean::reshape(value, {-1})));
    return box(torchlean::reshape(aten<"flip">(torchlean::reshape(value, shape), reversed), {-1}));
  });
}

// The view of `x` of shape `shape` at `starts[a] + steps[a] * i` for `i < counts[a]` along every
// axis `a` (ATen's `slice` along each axis), checked against the shape.
Tensor strided_view(const Tensor& x, ints shape, ints starts, ints steps, ints counts,
                    const char* name) {
  require(starts.size() == shape.size() && steps.size() == shape.size() &&
              counts.size() == shape.size(), name);
  auto view = torchlean::reshape(x, shape);
  for (size_t a = 0; a < shape.size(); ++a) {
    require(steps[a] > 0, name);
    if (counts[a] == 0) continue;
    const int64_t last = starts[a] + steps[a] * (counts[a] - 1);
    require(last < shape[a], name);
    view = aten<"slice.Tensor">(view, static_cast<int64_t>(a), starts[a], last + 1, steps[a]);
  }
  return view;
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_strided_slice(
    b_lean_obj_arg input, b_lean_obj_arg dims, b_lean_obj_arg starts, b_lean_obj_arg steps,
    b_lean_obj_arg counts) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_strided_slice, input, dims, starts, steps, counts);
  return invoke([&] {
    const auto shape = shape_array(dims);
    const auto out = shape_array(counts);
    const auto value = tensor(input);
    require_size(value, shape);
    if (element_count(out) == 0) return box(no_entries(value));
    const auto view = strided_view(value, shape, shape_array(starts), shape_array(steps), out,
                                   "strided slice: positions outside the shape");
    return box(aten<"clone">(torchlean::reshape(aten<"contiguous">(view), {-1})));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_strided_embed(
    b_lean_obj_arg base, b_lean_obj_arg input, b_lean_obj_arg dims, b_lean_obj_arg starts,
    b_lean_obj_arg steps, b_lean_obj_arg counts) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_strided_embed, base, input, dims, starts, steps,
                       counts);
  return invoke([&] {
    const auto shape = shape_array(dims);
    const auto out = shape_array(counts);
    const auto whole = tensor(base);
    const auto value = tensor(input);
    require_size(whole, shape);
    require_size(value, out);
    require(whole.scalar_type() == value.scalar_type(), "strided embed: two dtypes");
    if (element_count(shape) == 0) return box(no_entries(whole));
    auto result = aten<"clone">(torchlean::reshape(whole, shape));
    if (element_count(out) != 0) {
      auto view = strided_view(result, shape, shape_array(starts), shape_array(steps), out,
                               "strided embed: positions outside the shape");
      aten<"copy_">(view, torchlean::reshape(value, out));
    }
    return box(torchlean::reshape(result, {-1}));
  });
}

}  // namespace torchlean::operators
