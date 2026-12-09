// Lean-LibTorch interface: elementwise operations and tensor operators, with their explicit
// backward calls. Buffers are in `buffer.cpp`, the runtime controls in `controls.cpp`, generated
// kernels in `kernels.cpp`, matrix products in `matmul.cpp` and the class-axis losses in
// `losses.cpp`.
#include "torchlean_libtorch.h"
#include "replay.h"
#include "unstable.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace torchlean {

// Algebraic.divNat on the device: each entry divided once by the exact count, through a device
// tensor divisor. ATen turns a CPU scalar divisor into a product with its rounded reciprocal, which
// changes bits: binary32 147 * 2^-149 / 98 rounds to 2^-148, the product to 2^-149. Below 2^53 a
// binary64 count is exact and the quotient is one IEEE division. binary32 divides in binary64 and
// then rounds to binary32; for finite s and 1 <= n < 2^29, RN32(RN64(s / n)) = RN32(s / n). Since
// |s| >= |s / n|, s is a multiple of the binary32 spacing D at s / n and n * M of D / 2 for a
// binary32 midpoint M, so a quotient other than M lies at least D / (2n) > D * 2^-30 from M, more
// than binary64's half spacing there: the binary64 rounding cannot reach or cross M, and a midpoint
// quotient is exact in binary64 and takes binary32's tie rule. Subnormal quotients have
// D = 2^-149, and a nonzero quotient exceeds 2^-178, a normal binary64 number. Zeros keep their
// sign; infinities and NaNs pass both roundings; the count zero is the IEEE division by zero.
Tensor divide_by_count(const Tensor& x, uint64_t count) {
  const auto dtype = x.scalar_type();
  if (dtype == kDouble) {
    require(count < (uint64_t{1} << 53), "divCount: a binary64 count must be below 2^53");
    return aten<"div.Tensor">(x, scalar_tensor(static_cast<double>(count), torchlean::options(x)));
  }
  if (dtype == kHalf || dtype == kBFloat16) {
    // Algebraic.divNat of binary16 and bfloat16: the exact quotient rounded once to the format. The
    // binary32 quotient r = RN32(s / n) is made round-to-odd: where the binary64 residual s - r n
    // is finite and nonzero and r has an even last bit, r moves one binary32 unit toward s / n.
    // The residual is exact: r n has at most 53 bits and is within a factor 2 of s (Sterbenz), or
    // both are multiples of 2^-149. With 24 >= p + 2 bits, rounding a round-to-odd value to the
    // format is the single rounding of s / n (Boldo and Melquiond), at every count below 2^29;
    // RN16(RN32(s / n)) alone rounds twice from 2^13 + 3 (binary16) and 65791 (bfloat16).
    require(count < (uint64_t{1} << 29), "divCount: a 16-bit count must be below 2^29");
    const auto wide = aten<"to.dtype">(x, kDouble);
    const auto n = scalar_tensor(static_cast<double>(count), torchlean::options(wide));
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
  require(count < (uint64_t{1} << 29), "divCount: a binary32 count must be below 2^29");
  const auto wide = aten<"to.dtype">(x, kDouble);
  return aten<"to.dtype">(
      aten<"div.Tensor">(wide, scalar_tensor(static_cast<double>(count), torchlean::options(wide))),
      kFloat);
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
  return aten<"reshape">(tensor(object), {-1});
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
  const std::string source =
      "extern \"C\" __global__ void torchlean_kernel(const " + type + "* a, const " + type +
      "* b, " + type + "* out, double c, unsigned long long n) {\n"
      "  unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;\n"
      "  if (index < n) out[index] = " + (dtype == kFloat ? "fmaf" : "fma") + "(b[index], (" +
      type + ")c, a[index]);\n"
      "}\n";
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

Tensor stable_sigmoid(const Tensor& x) {
  const auto z = aten<"exp">(aten<"neg">(aten<"abs">(x)));
  const auto denominator = add(z, scalar_for(z, 1.0));
  return where(aten<"gt.Tensor">(x, scalar_for(x, 0.0)),
                            aten<"reciprocal">(denominator), aten<"div.Tensor">(z, denominator));
}

Tensor activation_backward(const Tensor& x, const Tensor& g, bool is_tanh) {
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
    // The replay of TorchLean.Numeric.applySlope, q^2 g / (1 + q^2)^2 or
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

// The limits that the Lean definitions of GELU, SiLU and their slopes return at the infinities
// before their formulas, which compute `inf * 0` there: `at_positive` at `+inf`, `-0` at `-inf`.
Tensor infinity_limits(const Tensor& x, const Tensor& at_positive, const Tensor& formula) {
  const auto limit = where(aten<"gt.Tensor">(x, scalar_for(x, 0.0)), at_positive,
                                        aten<"neg">(aten<"zeros_like">(x)));
  return where(aten<"isinf">(x), limit, formula);
}

Tensor staged_silu(const Tensor& x) {
  // Bound the inactive exponential before evaluating either ATen branch.
  const auto negative = aten<"minimum">(x, aten<"zeros_like">(x));
  const auto r = aten<"exp">(aten<"mul.Tensor">(negative, scalar_for(negative, 0.5)));
  const auto denominator = add(aten<"mul.Tensor">(r, r), scalar_for(r, 1.0));
  const auto tail =
      aten<"div.Tensor">(aten<"mul.Tensor">(aten<"mul.Tensor">(x, r), r), denominator);
  return infinity_limits(x, x, where(aten<"gt.Tensor">(x, scalar_for(x, 0.0)),
                                                  aten<"mul.Tensor">(x, stable_sigmoid(x)), tail));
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
  return aten<"mul.Tensor">(
      infinity_limits(x, aten<"ones_like">(x),
                      where(aten<"gt.Tensor">(x, scalar_for(x, 0.0)), positive, tail)),
      g);
}

Tensor gelu_inner(const Tensor& x) {
  // Each ATen call materializes one rounded stage in the input dtype: beta (x + kappa x^3).
  const auto cube = aten<"mul.Tensor">(aten<"mul.Tensor">(x, x), x);
  const auto inner =
      add(x, aten<"mul.Tensor">(cube, scalar_for(cube, rounded(kGeluKappa, x.scalar_type()))));
  return aten<"mul.Tensor">(inner, scalar_for(inner, gelu_beta(x.scalar_type())));
}

// `Activation.geluTanh` in its order, `(0.5 x) (1 + tanh (beta (x + kappa x^3)))`, one rounded
// ATen stage per operation, with its limits at the infinities; the device's `tanh` is its own
// approximation.
Tensor staged_gelu(const Tensor& x) {
  const auto gate = aten<"tanh">(gelu_inner(x));
  return infinity_limits(x, x, aten<"mul.Tensor">(aten<"mul.Tensor">(x, scalar_for(x, 0.5)),
                                                  add(gate, scalar_for(gate, 1.0))));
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
  return aten<"mul.Tensor">(
      infinity_limits(x, aten<"ones_like">(x),
                      aten<"mul.Tensor">(numerator, scalar_for(numerator, 0.5))),
      g);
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

lean_obj_res minmax_backward(const Tensor& a, const Tensor& b, const Tensor& g, bool maximum) {
  const auto a_wins = maximum ? aten<"gt.Tensor">(a, b) : aten<"gt.Tensor">(b, a);
  const auto b_wins = maximum ? aten<"gt.Tensor">(b, a) : aten<"gt.Tensor">(a, b);
  // The CPU rule, by selection: the strict winner receives g bit for bit, the strict loser +0 at
  // every g, and a tie or an unordered pair (a NaN operand) half of g each.
  const auto zero = aten<"zeros_like">(g);
  const auto half = aten<"mul.Tensor">(full_like(g, 0.5), g);
  auto da = where(a_wins, g, where(b_wins, zero, half));
  auto db = where(b_wins, g, where(a_wins, zero, half));
  return product(std::move(da), std::move(db));
}

Tensor deterministic_sum(const Tensor& input) {
  // Preserve the specified 256-lane tree and capped grid-stride accumulation
  // order using upstream tensor operations. A different reduction tree can
  // change finite results even when it is itself deterministic.
  constexpr int64_t block_size = 256;
  constexpr int64_t max_blocks = 65535;
  if (input.numel() == 0) {
    return aten<"zeros">({1}, options(input));
  }
  auto current = input;
  do {
    const int64_t n = current.numel();
    const int64_t blocks = std::min((n + block_size - 1) / block_size, max_blocks);
    const int64_t stride = blocks * block_size;
    const auto lanes = aten<"zeros">({stride}, options(input));
    for (int64_t offset = 0; offset < n; offset += stride) {
      const int64_t count = std::min(stride, n - offset);
      // Only participating lanes add an input; inactive lanes keep their bits.
      // Each lane's first addition starts at +0.
      add_(aten<"narrow">(lanes, 0, 0, count), aten<"narrow">(current, 0, offset, count));
    }
    auto tree = aten<"reshape">(lanes, {blocks, block_size});
    for (int64_t width = block_size / 2; width != 0; width /= 2) {
      tree = add(aten<"narrow">(tree, 1, 0, width), aten<"narrow">(tree, 1, width, width));
    }
    current = aten<"reshape">(tree, {blocks});
  } while (current.numel() > 1);
  return current;
}

Tensor reduce_sum(const Tensor& x) {
  if (unstable::deterministic()) {
    return deterministic_sum(x);
  }
  return aten<"reshape">(aten<"sum">(x), {1});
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

// `mul_div` of three buffers of one size and dtype: its value, its flags as one or zero in that
// dtype, and whether any flag is set, read through a replay guard.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_mul_div(
    b_lean_obj_arg AObj, b_lean_obj_arg BObj, b_lean_obj_arg CObj) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_mul_div, AObj, BObj, CObj);
  return invoke([&]() {
    const auto a = flat(AObj);
    const auto b = flat(BObj);
    const auto c = flat(CObj);
    same_size(a, b, "torchlean_cuda_buffer_mul_div: size mismatch");
    same_size(a, c, "torchlean_cuda_buffer_mul_div: size mismatch");
    auto [value, flags] = mul_div(a, b, c);
    const bool replay = torchlean::replay::guard(aten<"any">(flags));
    const auto dtype = value.scalar_type();
    return cons(box(std::move(value)),
                cons(box(aten<"to.dtype">(flags, dtype)), lean_box(replay)));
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
    b_lean_obj_arg AObj, b_lean_obj_arg BObj, b_lean_obj_arg GObj) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_max_bwd, AObj, BObj, GObj);
  return invoke([&]() {
    const auto a = flat(AObj);
    const auto b = flat(BObj);
    const auto g = flat(GObj);
    same_size(a, b, "torchlean_cuda_buffer_max_bwd: size mismatch");
    same_size(a, g, "torchlean_cuda_buffer_max_bwd: size mismatch");
    return minmax_backward(a, b, g, true);
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_min_bwd(
    b_lean_obj_arg AObj, b_lean_obj_arg BObj, b_lean_obj_arg GObj) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_min_bwd, AObj, BObj, GObj);
  return invoke([&]() {
    const auto a = flat(AObj);
    const auto b = flat(BObj);
    const auto g = flat(GObj);
    same_size(a, b, "torchlean_cuda_buffer_min_bwd: size mismatch");
    same_size(a, g, "torchlean_cuda_buffer_min_bwd: size mismatch");
    return minmax_backward(a, b, g, false);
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

  const auto m_scaled = aten<"mul.Tensor">(first_moment, scalar_for(first_moment, beta1_f));
  auto m = axpy(m_scaled, gradient, one_minus_beta1_f);
  const auto g2 = aten<"mul.Tensor">(gradient, gradient);
  const auto v_scaled = aten<"mul.Tensor">(second_moment, scalar_for(second_moment, beta2_f));
  const auto weighted_square = aten<"mul.Tensor">(
      aten<"mul.Tensor">(gradient, scalar_for(gradient, one_minus_beta2_f)), gradient);
  auto v = where(
      aten<"lt.Tensor">(g2, scalar_for(g2, std::numeric_limits<double>::infinity())),
      axpy(v_scaled, g2, one_minus_beta2_f), add(v_scaled, weighted_square));
  // Retain the ordinary host-computed reciprocal, but do not require it to fit the dtype.
  const auto correct_moment = [&](const Tensor& moment, double inverse, double divisor) {
    if (std::isfinite(inverse)) return aten<"mul.Tensor">(moment, scalar_for(moment, inverse));
    return aten<"div.Tensor">(moment, full_like(moment, rounded(divisor, dtype)));
  };
  const auto m_hat = correct_moment(m, first_correction, firstMomentDenominator);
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
  const auto denominator = add(corrected_root, scalar_for(corrected_root, epsilon_f));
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
    const auto quotient_magnitude = aten<"abs">(normalized_update);
    const auto quotient_finite = aten<"lt.Tensor">(
        quotient_magnitude,
        scalar_for(quotient_magnitude, std::numeric_limits<double>::infinity()));
    const auto nonzero = [](const Tensor& t) {
      return aten<"ne.Tensor">(t, scalar_for(t, std::int64_t{0}));
    };
    const auto range_loss = aten<"logical_or">(aten<"logical_not">(quotient_finite),
        aten<"logical_and">(
            aten<"lt.Tensor">(quotient_magnitude, scalar_for(quotient_magnitude, least)),
            nonzero(m_hat)));
    const auto largest_input = aten<"maximum">(aten<"maximum">(aten<"abs">(decayed_parameters),
        aten<"abs">(m_hat)), aten<"abs">(denominator));
    const auto finite_inputs = aten<"logical_and">(
        aten<"lt.Tensor">(largest_input,
                          scalar_for(largest_input, std::numeric_limits<double>::infinity())),
        nonzero(denominator));
    const auto repair = aten<"logical_and">(range_loss, finite_inputs);
    if (update_scale == 0) {
      // Multiplying finite inputs first also preserves the sign of a zero update.
      const auto zero_update = aten<"div.Tensor">(
          aten<"mul.Tensor">(m_hat, scalar_for(m_hat, update_scale)), denominator);
      updated = where(repair, add(decayed_parameters, zero_update), updated);
    } else {
      const auto [m_fraction, m_exponent] = aten<"frexp.Tensor">(m_hat);
      const auto [d_fraction, d_exponent] = aten<"frexp.Tensor">(denominator);
      int scale_exponent = 0;
      const double scale_fraction = std::frexp(update_scale, &scale_exponent);
      const auto quotient = aten<"div.Tensor">(m_fraction, d_fraction);
      const auto fraction = aten<"mul.Tensor">(quotient, scalar_for(quotient, scale_fraction));
      const auto difference = sub(m_exponent, d_exponent);
      const auto exponent =
          add(difference, scalar_for(difference, std::int64_t{scale_exponent}));
      const auto scaled_parameters =
          aten<"ldexp.Tensor">(decayed_parameters, aten<"neg">(exponent));
      const auto rescaled = aten<"ldexp.Tensor">(add(scaled_parameters, fraction), exponent);
      // If this scaling overflows, the parameter dwarfs the update at its own precision.
      const auto recovered = where(finite(scaled_parameters),
          rescaled, decayed_parameters);
      updated = where(repair, recovered, updated);
    }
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
    auto [updated, m, v] = adam_update(parameters, gradient, first_moment, second_moment, beta1,
        oneMinusBeta1, beta2, oneMinusBeta2, firstMomentDenominator, secondMomentDenominator,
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
      return adam_update(p, g, m, v, beta1, oneMinusBeta1, beta2, oneMinusBeta2,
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
    const auto [updated, m, v] = adam_update(parameters, gradient, first_moment, second_moment,
        beta1, oneMinusBeta1, beta2, oneMinusBeta2, firstMomentDenominator,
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

std::vector<int64_t> index_array(b_lean_obj_arg object, uint32_t count) {
  require(lean_is_array(const_cast<lean_object*>(object)),
          "LibTorch kernels: expected Array Nat indices");
  require(lean_array_size(object) == count,
          "LibTorch kernels: indices.size mismatch");
  return dimensions(object, "LibTorch kernels: index exceeds UInt32");
}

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

// The sums of segments of the rows of a rank-two input, each column of a segment folded in order
// from `initial`: a segment of rows r, r + 1, ... gives (((initial + data[r, c]) + data[r + 1, c])
// + ...) in column c, one rounding per row. CUDA segment_reduce computes this "sum" of a rank-two
// input on axis 0 (segment_reduce_forward_kernel in aten/src/ATen/native/cuda/SegmentReduce.cu,
// with a CUB reduction at rank one), but its `str reduce` and `Scalar? initial` cannot
// pass the stable dispatcher, and ATen does not promise the order. A generated kernel therefore
// folds each column of a segment in one thread. TorchLeanTest/CUDA/Numerics.lean checks the order.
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
  const int64_t columns = data.size(1);
  // The generated kernel adds in binary32 or binary64. A binary16 or bfloat16 segment is folded
  // by ATen's addition instead, one row after another from the initial value, each sum rounded
  // as ATen rounds a sum in the dtype: one launch per row.
  if (sixteen_bit(dtype)) {
    if (lengths.empty()) return aten<"empty.memory_format">({0, columns}, options(data));
    std::vector<Tensor> sums;
    sums.reserve(lengths.size());
    for (size_t segment = 0; segment < lengths.size(); ++segment) {
      auto sum = full({columns}, initial, options(data));
      for (int64_t row = offsets[segment]; row < offsets[segment + 1]; ++row)
        sum = add(sum, aten<"select.int">(data, 0, row));
      sums.push_back(sum);
    }
    return aten<"stack">(sums, 0);
  }
  const auto x = aten<"contiguous">(data);
  const auto starts = device_indices(offsets, data);
  const auto result = aten<"empty.memory_format">(
      {static_cast<int64_t>(lengths.size()), columns}, options(data));
  const std::string type = dtype == kFloat ? "float" : "double";
  const std::string source =
      "extern \"C\" __global__ void torchlean_kernel(const " + type +
      "* data, const long long* offsets, " + type +
      "* out, double initial, unsigned long long columns, unsigned long long n) {\n"
      "  unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;\n"
      "  if (index >= n) return;\n"
      "  unsigned long long segment = index / columns, column = index % columns;\n"
      "  " + type + " sum = (" + type + ")initial;\n"
      "  for (long long row = offsets[segment]; row < offsets[segment + 1]; ++row)\n"
      "    sum = sum + data[row * columns + column];\n"
      "  out[index] = sum;\n"
      "}\n";
  // The initial value travels as the bits of a binary64 argument.
  uint64_t bits = 0;
  std::memcpy(&bits, &initial, sizeof bits);
  const auto n = static_cast<uint64_t>(result.numel());
  std::vector<launch> launches{{n, {reinterpret_cast<uint64_t>(x.const_data_ptr()),
                                    reinterpret_cast<uint64_t>(starts.const_data_ptr()),
                                    reinterpret_cast<uint64_t>(result.mutable_data_ptr()),
                                    bits, static_cast<uint64_t>(columns), n}}};
  enqueue_rows(source, launches, {x, starts, result});
  return result;
}

Tensor ordered_columns(const Tensor& matrix) {
  // The fold of a single row is `0 + x`, one launch.
  if (matrix.size(0) == 1) {
    const auto row = aten<"reshape">(matrix, {matrix.size(1)});
    return add(row, scalar_for(row, 0.0));
  }
  return aten<"reshape">(ordered_segments(matrix, {matrix.size(0)}), {matrix.size(1)});
}

Tensor column_sum(const Tensor& matrix, bool ordered) {
  return ordered ? ordered_columns(matrix) : aten<"sum.dim_IntList">(matrix, {0});
}

Tensor max_ignoring_nan(const Tensor& input, int64_t axis, bool keepdim = false) {
  return aten<"amax">(aten<"masked_fill.Tensor">(input, aten<"isnan">(input),
                                                 scalar_for(input, kNegativeInfinity)),
                      {axis}, keepdim);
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

Tensor gather_rows(const Tensor& input, const std::vector<int64_t>& indices) {
  const int64_t count = static_cast<int64_t>(indices.size());
  if (input.size(0) == 0 || input.size(1) == 0 || count == 0) {
    return aten<"zeros">({count, input.size(1)}, options(input));
  }
  const auto index = device_indices(indices, input);
  const auto valid = aten<"lt.Tensor">(index, scalar_for(index, input.size(0)));
  const auto gathered = aten<"index_select">(
      input, 0, aten<"minimum">(index, scalar_for(index, input.size(0) - 1)));
  // Multiplication by zero would leak NaNs from the clamped source row.
  return aten<"masked_fill.Tensor">(gathered, aten<"unsqueeze">(aten<"logical_not">(valid), 1),
                                    scalar_for(gathered, std::int64_t{0}));
}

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

  if (!unstable::deterministic()) {
    std::vector<int64_t> destination;
    destination.reserve(source.size());
    for (int64_t i : source) destination.push_back(indices[i]);
    // index_add_ with alpha 1, whose Scalar the stable dispatcher cannot pass, as scatter_add_ of
    // whole rows: both add each update into its row with atomic additions.
    const auto updates = aten<"index_select">(values, 0, device_indices(source, values));
    aten<"scatter_add_">(
        out, 0, aten<"expand_as">(aten<"unsqueeze">(device_indices(destination, base), 1), updates),
        updates);
    return out;
  }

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

lean_obj_res scan_backward(const ScanInputs& inputs, const Tensor& output,
                           const Tensor& dy) {
  const int64_t steps = inputs.x.size(0);
  const int64_t state = inputs.x.size(1);
  if (steps == 0 || state == 0) {
    auto zeros = [&](ScanCoefficients layout) {
      return layout == ScanCoefficients::shared
                 ? aten<"zeros">({state}, options(inputs.x))
                 : aten<"zeros">({steps, state}, options(inputs.x));
    };
    return product(zeros(inputs.layout_a), zeros(inputs.layout_b),
                   aten<"zeros_like">(inputs.x), aten<"zeros_like">(inputs.initial));
  }
  // Reverse recurrence: g[t] = dy[t] + a[t+1] * g[t+1].
  // The final step adds (+0) * (-0) = -0, the identity of rounded addition, so g[T-1] = dy[T-1]
  // exactly as in StateSpace.scanAdjoints, without reading a coefficient beyond the sequence.
  auto shifted = aten<"cat">(
      {aten<"narrow">(inputs.a, 0, 1, steps - 1),
       aten<"zeros">({1, state}, options(inputs.a))}, 0);
  auto g = aten<"flip">(affine_scan(aten<"flip">(shifted, {0}), aten<"flip">(dy, {0}),
                                    full_like(inputs.initial, -0.0)), {0});
  auto previous = aten<"cat">(
      {aten<"unsqueeze">(inputs.initial, 0), aten<"narrow">(output, 0, 0, steps - 1)}, 0);
  return product(
      scan_coefficient_gradient(aten<"mul.Tensor">(g, previous), inputs.layout_a),
      scan_coefficient_gradient(aten<"mul.Tensor">(g, inputs.x), inputs.layout_b),
      aten<"mul.Tensor">(g, inputs.b),
      aten<"mul.Tensor">(aten<"select.int">(g, 0, 0), aten<"select.int">(inputs.a, 0, 0)));
}

}  // namespace

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_reduce_max_by_row(
    b_lean_obj_arg input, uint32_t rows, uint32_t cols) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_reduce_max_by_row, input, rows, cols);
  return invoke([&] {
    auto x = checked(input, {rows, cols});
    return box(rows == 0 || cols == 0 ? aten<"zeros">({rows}, options(x))
                                     : max_ignoring_nan(x, 1));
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
// the other and j < i. That keeps min(k, cols) entries, NaN last. Comparisons, NaN tests and
// integer counts only, so every device and run gives the same mask.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_top_k_mask_by_row(
    b_lean_obj_arg input, uint32_t rows, uint32_t cols, uint32_t k) {
  return invoke([&] {
    auto x = checked(input, {rows, cols});
    if (rows == 0 || cols == 0) return box(aten<"zeros_like">(x));
    // Entry [r, i, j] compares entry j of row r with entry i.
    const auto xi = aten<"unsqueeze">(x, 2);
    const auto xj = aten<"unsqueeze">(x, 1);
    const auto index = arange(static_cast<int64_t>(cols), options(x).dtype(kLong));
    const auto earlier =
        aten<"lt.Tensor">(aten<"unsqueeze">(index, 0), aten<"unsqueeze">(index, 1));
    const auto above = [](const Tensor& a, const Tensor& b) {
      return aten<"logical_or">(
          aten<"gt.Tensor">(a, b),
          aten<"logical_and">(aten<"isnan">(b), aten<"logical_not">(aten<"isnan">(a))));
    };
    const auto beats = aten<"logical_or">(
        above(xj, xi), aten<"logical_and">(earlier, aten<"logical_not">(above(xi, xj))));
    const auto rank = aten<"sum.dim_IntList">(beats, {2});
    return box(aten<"to.dtype">(
        aten<"lt.Tensor">(rank, scalar_for(rank, static_cast<int64_t>(k))), x.scalar_type()));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_hard_masked_softmax_by_row(
    b_lean_obj_arg scores, b_lean_obj_arg mask, uint32_t rows, uint32_t cols) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_hard_masked_softmax_by_row, scores, mask, rows, cols);
  return invoke([&] {
    const auto x = checked(scores, {rows, cols});
    const auto m = checked(mask, {rows, cols});
    const auto allowed = aten<"ne.Tensor">(m, scalar_for(m, std::int64_t{0}));
    if (rows == 0 || cols == 0) return box(aten<"empty_like">(x));
    const auto masked = aten<"masked_fill.Tensor">(x, aten<"logical_not">(allowed),
                                                   scalar_for(x, kNegativeInfinity));
    // Only the mask determines whether a row is empty; allowed nonfinite scores
    // must retain their softmax arithmetic rather than being silently zeroed.
    const auto empty = aten<"logical_not">(aten<"any.dim">(allowed, 1, true));
    const auto probabilities = aten<"softmax.int">(
        aten<"masked_fill.Tensor">(masked, empty, scalar_for(masked, std::int64_t{0})), 1);
    return box(aten<"masked_fill.Tensor">(
        probabilities, aten<"logical_or">(aten<"logical_not">(allowed), empty),
        scalar_for(probabilities, std::int64_t{0})));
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

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_layer_norm_fwd(
    b_lean_obj_arg input, b_lean_obj_arg gamma, b_lean_obj_arg beta,
    uint32_t rows, uint32_t cols, double epsilon) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_layer_norm_fwd, input, gamma, beta, rows, cols,
                       epsilon);
  return invoke([&] {
    require(rows > 0 && cols > 0, "layerNormFwd: dimensions must be positive");
    auto x = aten<"to.dtype">(checked(input, {rows, cols}), kDouble);
    auto weight = checked(gamma, {cols});
    auto bias = checked(beta, {cols});
    const auto dtype = weight.scalar_type();
    // Normalization.normalizedRows on the rows of `x`, in binary64: the scale of each row, its
    // normalized entries and the reciprocal of its standard deviation. Each centered row is
    // divided by its scale, the IEEE maximum of its largest magnitude and `root`, before it is
    // squared, and `stabilizer` of the scale takes the place of epsilon in the variance. The
    // variance of the scaled row centers it again, and its root is taken as it stands.
    const auto pass = [&](const Tensor& x, const Tensor& root, const auto& stabilizer) {
      // Ordinary float32 native_layer_norm loses the double-centered intermediate
      // required by TorchLean's large-common-offset regression.
      // A device tensor divisor also avoids ATen's CPU-scalar division shortcut,
      // which multiplies by a rounded reciprocal instead of dividing the sum.
      auto divisor = full({1, 1}, static_cast<double>(cols), options(x));
      auto centered = sub(x, aten<"div.Tensor">(aten<"sum.dim_IntList">(x, {1}, true), divisor));
      auto scale = aten<"maximum">(aten<"amax">(aten<"abs">(centered), {1}, true), root);
      auto scaled = aten<"div.Tensor">(centered, scale);
      auto deviation =
          sub(scaled, aten<"div.Tensor">(aten<"sum.dim_IntList">(scaled, {1}, true), divisor));
      auto variance = add(
          aten<"div.Tensor">(aten<"sum.dim_IntList">(aten<"square">(deviation), {1}, true),
                             divisor),
          stabilizer(scale));
      auto standard_deviation = aten<"sqrt">(variance);
      auto normalized = aten<"to.dtype">(aten<"div.Tensor">(scaled, standard_deviation), dtype);
      return std::tuple{std::move(scale), std::move(normalized),
                        aten<"reciprocal">(standard_deviation)};
    };
    const auto regularizer = full({1, 1}, epsilon, options(x));
    const auto epsilon_root = aten<"sqrt">(aten<"abs">(regularizer));
    auto [scale, normalized, reciprocal] = pass(x, epsilon_root, [&](const Tensor& scale) {
      return aten<"div.Tensor">(aten<"div.Tensor">(regularizer, scale), scale);
    });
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
    // does not make it zero at a subnormal epsilon. One guard reads whether any row's scale is not
    // finite.
    const auto overflowed = aten<"logical_not">(finite(scale));
    if (torchlean::replay::guard(aten<"any">(overflowed))) {
      const double p = std::ldexp(1.0, 33 - __builtin_clz(cols));
      const auto power = full({1, 1}, p, options(x));
      const auto root = aten<"div.Tensor">(epsilon_root, power);
      const auto [rescaled_scale, rescaled_normalized, rescaled_reciprocal] =
          pass(aten<"div.Tensor">(x, power), root, [&](const Tensor& scale) {
            return aten<"copysign.Tensor">(aten<"square">(aten<"div.Tensor">(root, scale)),
                                           regularizer);
          });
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

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_layer_norm_bwd(
    b_lean_obj_arg dout, b_lean_obj_arg normalized, b_lean_obj_arg invstd,
    b_lean_obj_arg gamma, uint32_t rows, uint32_t cols) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_layer_norm_bwd, dout, normalized, invstd, gamma, rows,
                       cols);
  return invoke([&] {
    require(rows > 0 && cols > 0, "layerNormBwd: dimensions must be positive");
    auto dy = checked(dout, {rows, cols});
    auto xhat = checked(normalized, {rows, cols});
    auto inverse = checked(invstd, {rows, 1});
    auto weight = checked(gamma, {cols});
    auto dxhat = aten<"mul.Tensor">(dy, weight);
    // LayerNorm.backward on the saved xhat and rstd (reconstructing native_layer_norm inputs
    // would change this VJP): rstd * ((dxhat - mean dxhat) - xhat * mean (dxhat * xhat)), each
    // mean a row sum divided once by the column count.
    auto mean = divide_by_count(aten<"sum.dim_IntList">(dxhat, {1}, true), cols);
    auto mean_xhat = divide_by_count(
        aten<"sum.dim_IntList">(aten<"mul.Tensor">(dxhat, xhat), {1}, true), cols);
    auto dx = aten<"mul.Tensor">(
        inverse, sub(sub(dxhat, mean), aten<"mul.Tensor">(xhat, mean_xhat)));
    return product(std::move(dx), aten<"sum.dim_IntList">(aten<"mul.Tensor">(dy, xhat), {0}),
                   aten<"sum.dim_IntList">(dy, {0}));
  });
}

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
    const auto factors = aten<"geqrf">(a);
    const auto q = aten<"linalg_householder_product">(factors[0], factors[1]);
    const auto diagonal = aten<"diagonal">(factors[0]);
    const auto ones = aten<"ones_like">(diagonal);
    const auto sign = where(
        aten<"lt.Tensor">(diagonal, scalar_for(diagonal, std::int64_t{0})), aten<"neg">(ones), ones);
    return box(aten<"reshape">(
        aten<"contiguous">(aten<"mul.Tensor">(q, aten<"unsqueeze">(sign, 0))), {-1}));
  });
}

// The `m × n` matrix `object` with its rows and columns reindexed, `y[i, j] = x[rows[i], cols[j]]`.
// Entries are copied, not computed, so every value keeps its bits.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_reindex(
    b_lean_obj_arg object, uint32_t m, uint32_t n, b_lean_obj_arg rows, b_lean_obj_arg cols) {
  return invoke([&] {
    auto x = checked(object, {m, n});
    const auto r = index_array(rows, m);
    const auto c = index_array(cols, n);
    for (const auto i : r) require(i < m, "reindex: row index out of range");
    for (const auto j : c) require(j < n, "reindex: column index out of range");
    const auto selected = aten<"index_select">(
        aten<"index_select">(x, 0, device_indices(r, x)), 1, device_indices(c, x));
    return box(aten<"reshape">(aten<"contiguous">(selected), {-1}));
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
        max_ignoring_nan(aten<"reshape">(aten<"abs">(x), {1, x.numel()}), 1);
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
    uint8_t layout_b) {
  return invoke([&] {
    auto inputs = scan_inputs(a, b, x, initial, steps, state, layout_a, layout_b);
    return scan_backward(inputs, checked(output, {steps, state}), checked(dout, {steps, state}));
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
    auto x = aten<"reshape">(value, shape.input);
    return box(aten<"clone">(aten<"expand">(
        aten<"reshape">(aten<"permute">(x, shape.input_permutation), shape.expanded_input),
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
    auto dy = aten<"reshape">(value, shape.output);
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
    auto matrix = aten<"reshape">(aten<"permute">(dy, permutation),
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
        aten<"transpose.int">(aten<"reshape">(value, shape), depth, static_cast<int64_t>(depth) + 1)));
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
    if (shape.empty()) return box(aten<"clone">(aten<"reshape">(value, shape)));
    require(axis < shape.size(), "reduceSumAxis: invalid axis");
    std::vector<int64_t> permutation{axis};
    std::vector<int64_t> output_shape;
    for (size_t i = 0; i < shape.size(); ++i) {
      if (i != axis) {
        permutation.push_back(static_cast<int64_t>(i));
        output_shape.push_back(shape[i]);
      }
    }
    const int64_t output_size = element_count(output_shape);
    // The sums of an empty input are empty sums, `+0`.
    if (element_count(shape) == 0) {
      return box(aten<"zeros">({output_size}, options(value)));
    }
    auto x = aten<"reshape">(value, shape);
    if (!unstable::deterministic()) return box(aten<"sum.dim_IntList">(x, {axis}));
    auto matrix = aten<"reshape">(aten<"permute">(x, permutation), {shape[axis], output_size});
    return box(ordered_columns(matrix));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_gather_rows(
    b_lean_obj_arg input, uint32_t rows, uint32_t cols,
    b_lean_obj_arg indices, uint32_t k) {
  return invoke([&] {
    element_count({k, cols});
    return box(gather_rows(checked(input, {rows, cols}), index_array(indices, k)));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_scatter_add_rows(
    b_lean_obj_arg input, b_lean_obj_arg values, uint32_t rows, uint32_t cols,
    b_lean_obj_arg indices, uint32_t k) {
  return invoke([&] {
    return box(scatter_rows(checked(input, {rows, cols}), checked(values, {k, cols}),
                            index_array(indices, k)));
  });
}

}  // namespace torchlean::operators
