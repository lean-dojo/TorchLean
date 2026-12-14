// Losses over a class axis: softmax cross-entropy with its logits and target pullbacks, and
// distillation, with its loss and its student gradient.
#include "torchlean_libtorch.h"
#include "replay.h"

#include <cmath>
#include <limits>

namespace torchlean::operators {

namespace {

using namespace torchlean;

constexpr double kNegativeInfinity = -std::numeric_limits<double>::infinity();

// `log1p(x)`, and `x` itself where |x| < 2^-p for the dtype's p-bit significand: there `log1p x`
// is `x (1 - x/2 + ...)`, whose correction is below half an ulp of `x`, so `x` is the correctly
// rounded value. ATen's `log1p` need not return it: on CPU tensors that of torch 2.13 returns zero
// at the least subnormal of binary32 and binary64, which loses the combined tail of the two-level
// normalizer.
Tensor guarded_log1p(const Tensor& x) {
  const auto dtype = x.scalar_type();
  const int digits = dtype == kDouble ? 53 : dtype == kFloat ? 24 : dtype == kHalf ? 11 : 8;
  return where(aten<"lt.Tensor">(aten<"abs">(x), scalar_for(x, std::ldexp(1.0, -digits))), x,
               aten<"log1p">(x));
}

Tensor log_normalizer(const Tensor& shifted, const Tensor& pivot, int64_t axis) {
  // scatter.src with zeros writes what scatter.value with 0 writes, whose Scalar the stable
  // dispatcher cannot pass. Each row has one pivot.
  const auto others = aten<"scatter.src">(aten<"exp">(shifted), axis, pivot,
                                          aten<"zeros">(pivot.sizes(), options(shifted)));
  return guarded_log1p(aten<"sum.dim_IntList">(others, {axis}, true));
}

Tensor cross_entropy_normalizer(const Tensor& x, const Tensor& shifted,
                                const Tensor& pivot, int64_t axis) {
  const auto zeros = aten<"zeros">(pivot.sizes(), options(x));
  const auto tail = aten<"sum.dim_IntList">(
      aten<"scatter.src">(aten<"exp">(shifted), axis, pivot, zeros), {axis}, true);
  const auto normalizer = guarded_log1p(tail);
  if (x.size(axis) <= 1) return normalizer;

  // Individual tail exponentials may round to zero even when their combined mass is
  // representable. This uses the formula and the branch tests of CrossEntropy.twoLevelAt, not
  // its bits: ATen sums in its own order, half and bfloat16 in float32, and its exp and log1p are
  // not correctly rounded. Unlike CrossEntropy.log1pSum it does not rescale the inner sum, so a
  // row where log1p of that sum is not finite takes the one-level normalizer.
  const auto without_pivot = aten<"scatter.src">(
      x, axis, pivot, add(zeros, scalar_for(x, kNegativeInfinity)));
  const auto runner_up = aten<"argmax">(without_pivot, axis, true);
  const auto runner_value = aten<"gather">(x, axis, runner_up);
  const auto largest = aten<"gather">(x, axis, pivot);
  const auto inner = aten<"scatter.src">(
      aten<"scatter.src">(aten<"exp">(sub(x, runner_value)), axis, pivot, zeros),
      axis, runner_up, zeros);
  const auto others = aten<"exp">(add(sub(runner_value, largest),
      guarded_log1p(aten<"sum.dim_IntList">(inner, {axis}, true))));
  const auto two_level = guarded_log1p(others);
  const auto finite_result = aten<"logical_not">(aten<"any.dim">(
      aten<"logical_not">(aten<"isfinite">(sub(shifted, two_level))), axis, true));
  const auto use_two_level = aten<"logical_and">(
      aten<"ne.Tensor">(runner_up, pivot), aten<"logical_and">(
      aten<"logical_not">(aten<"isinf">(largest)), aten<"logical_and">(
      aten<"logical_not">(aten<"isinf">(runner_value)), aten<"logical_and">(
      aten<"eq.Tensor">(tail, zeros), aten<"logical_and">(
      aten<"isfinite">(others), finite_result)))));
  return where(use_two_level, two_level, normalizer);
}

Tensor weighted_log_softmax(const Tensor& x, const Tensor& weights, int64_t axis,
                            bool two_level = true) {
  const auto pivot = aten<"argmax">(x, axis, true);
  const auto largest = aten<"gather">(x, axis, pivot);
  const auto shifted = sub(x, largest);
  const auto normalizer = two_level ? cross_entropy_normalizer(x, shifted, pivot, axis)
                                    : log_normalizer(shifted, pivot, axis);
  const auto logp = sub(shifted, normalizer);
  const auto finite_logp = finite(logp);
  const auto direct = aten<"mul.Tensor">(
      weights, where(finite_logp, logp, aten<"zeros_like">(logp)));
  const auto difference = sub(largest, x);
  const auto finite_difference = finite(difference);
  // Weight opposite-sign finite operands before an overflowing subtraction. This also avoids
  // halving a small derivative contribution. Nonfinite original inputs still propagate NaN.
  const auto gap = where(finite_difference,
      aten<"mul.Tensor">(weights, where(finite_difference, difference,
                                                     aten<"zeros_like">(difference))),
      sub(aten<"mul.Tensor">(weights, largest), aten<"mul.Tensor">(weights, x)));
  return where(finite_logp, direct,
                            aten<"neg">(add(aten<"mul.Tensor">(weights, normalizer), gap)));
}

}  // namespace

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_distill(
    b_lean_obj_arg student, b_lean_obj_arg teacher, b_lean_obj_arg dimensions,
    uint32_t axis, uint8_t mean, uint8_t gradient) {
  return invoke([&] {
    const auto shape = shape_array(dimensions);
    require(axis < shape.size(), "distill: class axis out of range");
    const auto student_value = tensor(student);
    const auto teacher_value = tensor(teacher);
    require_size(student_value, shape);
    require_size(teacher_value, shape);
    require(student_value.scalar_type() == teacher_value.scalar_type(),
            "distill: student/teacher dtype mismatch");
    // The empty loss is the negated empty sum, `-0`, and the empty gradient is empty.
    if (element_count(shape) == 0) {
      return box(gradient ? no_entries(student_value)
                          : aten<"neg">(aten<"zeros">({}, options(student_value))));
    }
    const auto x = torchlean::reshape(student_value, shape);
    const auto t = torchlean::reshape(teacher_value, shape);
    const auto samples = x.numel() / shape[axis];
    const auto p = aten<"softmax.int">(t, axis, t.scalar_type());
    if (!gradient) {
      // A zero teacher weight must not multiply an infinite student log-probability.
      const auto terms = where(aten<"eq.Tensor">(p, scalar_for(p, std::int64_t{0})),
                               aten<"zeros_like">(x), weighted_log_softmax(x, p, axis, false));
      const auto total = aten<"neg">(aten<"sum">(terms));
      return box(mean ? divide_by_count(total, samples) : total);
    }
    const auto q = aten<"softmax.int">(x, axis, x.scalar_type());
    const auto delta = sub(x, t);
    const auto centered =
        sub(delta, aten<"sum.dim_IntList">(aten<"mul.Tensor">(p, delta), {axis}, true));
    const auto ratio = sub(centered, guarded_log1p(aten<"sum.dim_IntList">(
        aten<"mul.Tensor">(p, aten<"expm1">(centered)), {axis}, true)));
    const auto close = aten<"lt.Tensor">(aten<"abs">(ratio), scalar_for(ratio, std::int64_t{1}));
    // Mask before expm1 as well: the inactive near-field branch must not overflow.
    const auto safe = where(close, ratio, aten<"zeros_like">(ratio));
    const auto difference = where(
        close, aten<"mul.Tensor">(p, aten<"expm1">(safe)), sub(q, p));
    const auto grad = sub(difference,
        aten<"mul.Tensor">(q, aten<"sum.dim_IntList">(difference, {axis}, true)));
    return box(mean ? divide_by_count(grad, samples) : grad);
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_cross_entropy(
    b_lean_obj_arg logits, b_lean_obj_arg target, b_lean_obj_arg dimensions,
    uint32_t axis, uint8_t mean) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_cross_entropy, logits, target, dimensions, axis,
                       mean);
  return invoke([&] {
    const auto shape = shape_array(dimensions);
    require(axis < shape.size(), "cross_entropy: class axis out of range");
    const auto logits_value = tensor(logits);
    const auto target_value = tensor(target);
    require_size(logits_value, shape);
    require_size(target_value, shape);
    require(logits_value.scalar_type() == target_value.scalar_type(),
            "cross_entropy: dtype mismatch");
    // The empty loss is the negated empty sum, `-0`.
    if (element_count(shape) == 0) {
      return box(aten<"neg">(aten<"zeros">({}, options(logits_value))));
    }
    const auto x = torchlean::reshape(logits_value, shape);
    const auto weights = torchlean::reshape(target_value, shape);
    const auto total = aten<"neg">(aten<"sum">(weighted_log_softmax(x, weights, axis)));
    return box(mean ? divide_by_count(total, x.numel() / shape[axis]) : total);
  });
}

// The logits pullback (bit 0 of `need`) and the target pullback (bit 1); an unrequested one is an
// empty buffer.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_cross_entropy_bwd(
    b_lean_obj_arg logits, b_lean_obj_arg target, b_lean_obj_arg seed,
    b_lean_obj_arg dimensions, uint32_t axis, uint8_t mean, uint32_t need) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_cross_entropy_bwd, logits, target, seed, dimensions,
                       axis, mean, need);
  return invoke([&] {
    const auto shape = shape_array(dimensions);
    require(axis < shape.size(), "cross_entropy: class axis out of range");
    const auto logits_value = tensor(logits);
    const auto target_value = tensor(target);
    require_size(logits_value, shape);
    require_size(target_value, shape);
    const auto g = checked(seed, {});
    require(logits_value.scalar_type() == target_value.scalar_type() &&
                logits_value.scalar_type() == g.scalar_type(),
            "cross_entropy: dtype mismatch");
    if (element_count(shape) == 0) {
      return product(no_entries(logits_value), no_entries(target_value));
    }
    const auto x = torchlean::reshape(logits_value, shape);
    const auto weights = torchlean::reshape(target_value, shape);
    const auto samples = x.numel() / shape[axis];
    const auto logits_gradient = [&] {
      const auto pivot = aten<"argmax">(x, axis, true);
      const auto shifted = sub(x, aten<"gather">(x, axis, pivot));
      const auto logp = sub(shifted, cross_entropy_normalizer(x, shifted, pivot, axis));
      const auto probabilities = aten<"exp">(logp);
      const auto upstream = aten<"neg">(weights);
      // scatter.src with zeros, as scatter.value with 0 (see log_normalizer).
      const auto others = aten<"scatter.src">(upstream, axis, pivot,
                                              aten<"zeros">(pivot.sizes(), options(upstream)));
      const auto regular = sub(upstream, aten<"mul.Tensor">(
          probabilities, aten<"sum.dim_IntList">(upstream, {axis}, true)));
      const auto diagonal = sub(
          aten<"mul.Tensor">(aten<"neg">(aten<"expm1">(aten<"gather">(logp, axis, pivot))),
                             aten<"gather">(upstream, axis, pivot)),
          aten<"mul.Tensor">(aten<"gather">(probabilities, axis, pivot),
                             aten<"sum.dim_IntList">(others, {axis}, true)));
      // Each entry divided once by the number of samples when `mean`, as the spec's pullbacks.
      const auto scattered = aten<"scatter.src">(regular, axis, pivot, diagonal);
      return aten<"mul.Tensor">(mean ? divide_by_count(scattered, samples) : scattered, g);
    };
    const auto target_gradient = [&] {
      const auto targets = aten<"neg">(weighted_log_softmax(x, aten<"expand_as">(g, x), axis));
      return mean ? divide_by_count(targets, samples) : targets;
    };
    return product((need & 1u) ? logits_gradient() : no_entries(logits_value),
                   (need & 2u) ? target_gradient() : no_entries(target_value));
  });
}

}  // namespace torchlean::operators
