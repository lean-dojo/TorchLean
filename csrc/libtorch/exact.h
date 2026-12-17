// Exact recovery of guarded operations on the device (`exact.cpp`).
//
// A guarded native operation (the scaled batched product, the pullback of attention's normalized
// product, `mul_div`, the tangent of `mul_div` and its pullback to the divisor) flags the results
// whose ordinary floating-point value may have lost range. For a flagged result TorchLean's
// reference semantics takes the exact value of the operation over the rationals, rounded once to
// the nearest value of the buffer's format, ties to even (`Numeric.QuotientArithmetic.recover`,
// `Numeric.HostFloat.ofRat`). These functions compute that value on the operation's device and
// select it there, so neither a flag nor an operand is read on the host: each queues one kernel,
// without waiting, that writes every entry of a new result, the ordinary entry where its flag is
// clear and the recovered one where it is set. They take binary32, binary64, binary16 and bfloat16
// tensors, contiguous, on the operation's device. Batch normalization's fallback steps for rows or
// entries that are not finite (`rescaled`, `halved`) are computed the same way, decided per row or
// entry on the device, so they need no flag read on the host either.
#pragma once

#include "torchlean_libtorch.h"

#include <cstdint>
#include <optional>
#include <utility>

namespace torchlean __attribute__((visibility("hidden"))) {

// The device address of `t`'s data, a launch argument of the kernels of `exact.cpp` and of the
// normalization kernels of `torchlean.cpp`.
inline uint64_t address(const Tensor& t) { return reinterpret_cast<uint64_t>(t.const_data_ptr()); }

namespace exact {

// A contraction operand read at `(g, i, k)` from entry `g * batch + i * row + k * inner` of its
// storage, a contiguous tensor.
struct Strided {
  const Tensor* storage;
  uint64_t batch, row, inner;
};

// For each `(g, i, j)` of a `[batch, rows, columns]` result: where `flags[g]` (a Boolean tensor of
// `batch` entries) is set, the exact value of `c * Σ_k left(g, i, k) * extra(g, i, k) *
// right(g, k, j)` rounded once, where `extra` (when given) is read with `left`'s strides, `right` is
// read at `(g, k, j)` as `right.storage[g * batch + k * row + j * inner]`, and `c` is
// `factor(g, i, j)` when a factor is given and the binary64 `scale` otherwise; and the entry of
// `ordinary` elsewhere. An entry keeps its ordinary value where an operand it reads, or `c`, is not
// finite. Where the exact value is zero, the entry is the ordinary one if that is a zero (either
// sign) and `+0` otherwise, as `QuotientArithmetic.recover` gives the sign of an ordinary zero.
// With `in_place`, for a contiguous `ordinary` that no one else holds, the result is `ordinary`
// itself, written only at the flagged matrices, and the blocks of the other matrices end at once.
Tensor contraction(const Tensor& ordinary, const Tensor& flags, const Strided& left,
                   const Tensor* extra, const Strided& right, const Strided* factor, double scale,
                   uint64_t batch, uint64_t rows, uint64_t inner, uint64_t columns,
                   bool in_place = false);

// The centered softmax pullback of each row of attention's normalized product, recovered exactly
// for the matrices whose `flags[g]` is set, in place: `ordinary`, contiguous and held by no one
// else, is the result. With `p = weights[g, i, :]`, `c_l = multiplier[g, i, l] * Σ_k
// gradient[g, i, k] * value[g, l, k]`, the pivot `q` the first index of the largest `p`, and
// `T = Σ_l p_l (c_l - c_q)`, entry `j` is `p_j ((c_j - c_q) - T)` rounded once
// (`Attention.replayVecBackwardCoefficientsRow?`). A row keeps its ordinary entries where an entry
// of its weights, multiplier or gradient, or of the matrix's value, is not finite; the zero rule
// is `contraction`'s. Shapes: weights, multiplier and ordinary `[batch, rows, keys]`, gradient
// `[batch, rows, width]`, value `[batch, keys, width]`. Without `multiplier` every factor is one.
Tensor softmax(const Tensor& ordinary, const Tensor& flags, const Tensor& weights,
               const Tensor& gradient, const Tensor& value, const Tensor* multiplier,
               uint64_t batch, uint64_t rows, uint64_t keys, uint64_t width);

// `Numeric.mulDiv a b c` at each entry of three binary32 or binary64 tensors of one size and dtype
// in one kernel: the product of the two factors that keep the quotient in range, in ATen's
// arithmetic, and the exact `a b / c` rounded once where an operation of it raised a range flag
// and `a`, `b`, `c` are finite and `c` is nonzero; the entries equal those of `quotient` applied
// to the ordinary product and the flags of the composite in `torchlean.cpp`.
Tensor mul_div(const Tensor& a, const Tensor& b, const Tensor& c);

// For each entry where `flags` (a Boolean tensor of the entries) is set, the exact `a b / c`
// rounded once, and the entry of `ordinary` elsewhere; an entry keeps its ordinary value where an
// operand is not finite or `c` is zero, and the zero rule is `contraction`'s.
Tensor quotient(const Tensor& ordinary, const Tensor& flags, const Tensor& a, const Tensor& b,
                const Tensor& c);

// `Context.mulDivTangent a b c da db dc` at each entry, from its terms `t1 = mulDiv da b c`,
// `t2 = mulDiv a db c` and `t3 = mulDivSquare dc a b c`: the sum `(t1 + t2) - t3` in ATen's
// arithmetic of the format, and where a term, the sum or the difference raises
// `QuotientArithmetic.native`'s range flag, or a term is zero while none of its factors is, the
// exact `((da b + a db) c - a b dc) / c^2` rounded once; an entry keeps the sum where an input is
// not finite or `c` is zero, and the zero rule is `contraction`'s.
Tensor tangent(const Tensor& a, const Tensor& b, const Tensor& c, const Tensor& da,
               const Tensor& db, const Tensor& dc, const Tensor& t1, const Tensor& t2,
               const Tensor& t3);

// `Context.mulDivTangentBackwardDivisor g a b c da db dc` at each entry: the checked
// `g ((dc + dc) (a b) / c - (da b + a db)) / c / c` in ATen's arithmetic of the format, and where a
// step raises `QuotientArithmetic.native`'s range flag, the exact
// `(2 g dc a b - (da b + a db) g c) / c^3` rounded once (`QuotientArithmetic.rational`); an entry
// keeps the checked value where an input is not finite or `c` is zero, and the zero rule is
// `contraction`'s.
Tensor divisor(const Tensor& g, const Tensor& a, const Tensor& b, const Tensor& c,
               const Tensor& da, const Tensor& db, const Tensor& dc);

// Flags, one per matrix of a batch: as a Boolean tensor and as zeros and ones of the format.
struct Flags {
  Tensor bytes;
  Tensor words;
};

// The range flags of the scaled batched product of `scaled_product` (`matmul.cpp`), one per product
// of the batch, computed in three kernels over every product at once (`range_operands_kernel` in
// `exact.cpp`) from the operands read in place (`left` at `(g, i, k)`, `right` at `(g, k, j)` as in
// `contraction`, each stored as contiguous matrices or their transposes), the unscaled product
// `whole` and the product `value` (`[batch, rows, columns]`, contiguous): with `split`, the scale was
// split between the operands, `a * leftScale` and `b * rightScale` in ATen's arithmetic of the
// format, and `whole` is not read; `whole` is read once when it is `value` itself.
Flags flags(const Strided& left, const Strided& right, const Tensor& whole, const Tensor& value,
            bool split, double leftScale, double rightScale, uint64_t batch, uint64_t rows,
            uint64_t inner, uint64_t columns);

// The zeroed workspace of one product's range kernels: its slots (six words a matrix of the
// batch), then a byte for each row of its left operand and each column of its right one
// (`range_operands_kernel` in `exact.cpp`), and their addresses.
struct RangeWork {
  Tensor work;
  uint64_t slots, rows, columns;
};

// The range checks of the operands of two scaled products that share their left operand, made
// before the products: `shared` (`[batch, m, n]`, contiguous) times `firstRight` (`[batch, n, p]`)
// and the transposed `shared` times `secondRight` (`[batch, m, q]`), the shared operand read once
// for both. With `split` the pass also writes `scaled`, `shared` times `leftScale` in ATen's
// arithmetic of the format, the left operand of both split products; without, `scaled` is
// `shared`.
struct PairRange {
  RangeWork first, second;
  Tensor scaled;
  bool split;
  uint64_t batch, m, n, p, q;
};

PairRange pair_operands(const Tensor& shared, const Tensor& firstRight, const Tensor& secondRight,
                        bool split, double leftScale, double rightScale, uint64_t batch,
                        uint64_t m, uint64_t n, uint64_t p, uint64_t q);

// The range flags of the two products of `range` (`flags` of each) from their unscaled products
// and results (`[batch, m, p]` and `[batch, n, q]`).
std::pair<Flags, Flags> pair_flags(const PairRange& range, const Tensor& firstWhole,
                                   const Tensor& firstValue, const Tensor& secondWhole,
                                   const Tensor& secondValue);

// The masked gradient and the row sums of attention's weights (`active_kernel` in `exact.cpp`):
// each of the `count` rows of the `[count, keys]` weights folded in order from `+0` in the format,
// and the `[count, width]` gradient's row where that sum is nonzero (a NaN included) and `+0`
// elsewhere. Returns `(masked gradient, sums)`.
std::pair<Tensor, Tensor> active(const Tensor& weights, const Tensor& gradient, uint64_t count,
                                 uint64_t keys, uint64_t width);

// The steps of attention's values pullback before its recovery (`values_kernel` in `exact.cpp`,
// which states them), written to `ds` and, when given, `dm`, with the ask and unusable marks of
// each matrix in `slots` (two words each, zero at the start): `mode` 0 with the dot of each row
// folded in order, `mode` 1 writing the dot's terms to `dy` and each row's anchor to `anchors`,
// `mode` 2 reading those anchors and ATen's sums `dots` of the terms. Contiguous operands of one
// dtype: weights, `dp`, multiplier, `ds` and `dm` `[batch, rows, keys]`, `active` `[batch * rows]`,
// gradient `[batch, rows, width]`, value and `dv` `[batch, keys, width]`.
void values(uint64_t mode, const Tensor& weights, const Tensor& dp, const Tensor* multiplier,
            const Tensor& active, const Tensor& gradient, const Tensor& value, const Tensor& dv,
            const Tensor& ds, const Tensor* dm, const Tensor* dy, const Tensor* anchors,
            const Tensor* dots, const Tensor& slots, uint64_t batch, uint64_t rows, uint64_t keys,
            uint64_t width);

// Whether each matrix of attention's values pullback asks for its exact recovery, as a Boolean
// tensor of `batch` entries, from the marks of `values` and the range flags `range` of its product
// `dp` (`torchlean_cuda_buffer_attention_values_finish` states the rule).
Tensor asks(const Tensor& slots, const Tensor& range, uint64_t batch);

// The sums of the contiguous `x` viewed as `[outer, extent, inner]` along its middle axis, each the
// fold in order from `+0` in the format, every step ATen's sum of two values of the format (the
// sums of `torchlean_cuda_buffer_reduce_sum_axis` with deterministic algorithms), as a new tensor
// of `outer * inner` entries.
Tensor ordered(const Tensor& x, uint64_t outer, uint64_t extent, uint64_t inner);

// One pass of the deterministic flat sum (`deterministic_sum`, `LibTorch.reduceSumTree`) over the
// contiguous `x` of `n` entries: `min(ceil(n / 256), 65535)` blocks of 256 lanes, lane `j` of block
// `b` folding from `+0` the entries at `256 b + j` plus each multiple of the pass's lane count, in
// increasing order, then each block adding its lanes `i` and `i + w` into lane `i` for `w` = 128,
// 64, ..., 1, every step ATen's sum of two values of the format. Returns the blocks' sums, a new
// tensor of one entry per block.
Tensor tree_pass(const Tensor& x);

// The sums of `count` segments of the rows of the rank-two `data`: column `c` of segment `s` folds
// the rows `offsets[s]` to `offsets[s + 1] - 1` of column `c` in increasing order from `initial`,
// rounded to the format as `Buffer.full` rounds a constant, every step ATen's sum of two values of
// the format. `offsets` holds `count + 1` Long entries on the operation's device, increasing from
// `0` to the number of rows. Returns a new `[count, columns]` tensor.
Tensor segments(const Tensor& data, const Tensor& offsets, uint64_t count, double initial);

// What an extremum does with a NaN entry: skips it, so a fiber of NaNs gives the identity, `-inf`
// for the largest and `+inf` for the smallest, or returns a NaN, of the fiber's NaN words the one
// whose bits are the largest.
enum class Nans { ignore, propagate };

// The largest (`largest`) or smallest entry of each fiber of the contiguous `x` viewed as
// `[outer, extent, inner]` along its middle axis, `extent > 0`, in the order of the format's values
// with `-0` below `+0` (the IEEE 754-2019 `maximum` and `minimum` at a zero), NaNs as `nans` says:
// one word whatever the order of the comparisons. One launch takes the extrema of parts of 1024
// entries of every fiber, and the parts' extrema are taken again while a fiber has more than one
// part. Returns a new tensor of `outer * inner` entries.
Tensor extremum(const Tensor& x, uint64_t outer, uint64_t extent, uint64_t inner, bool largest,
                Nans nans);

// The word steps of the hard-masked softmax of the `[rows, cols]` scores, row `r` allowed where row
// `r % period` of the `[period, cols]` mask of the same dtype is nonzero (a NaN included). Without
// `out`, the input of ATen's softmax as a new tensor: the score where allowed, `-inf` elsewhere, and
// `+0` on a row the mask allows nowhere; with `out`, a contiguous `[rows, cols]` tensor, `+0` written
// in place at every entry the mask blocks and on every such row, and `out` returned.
Tensor masked_rows(const Tensor& scores, const Tensor& mask, Tensor* out, uint64_t rows,
                   uint64_t cols, uint64_t period);

// Batch normalization's rescaled rows, for the channel rows of the `(outer, rows, inner)` view of
// `x`, row `r` being its `cols = outer * inner` entries at `r`: a row whose `flag` is NaN (its
// ordinary centered input has an entry that is not finite) takes, for each entry of `xHat` and for
// its `invStd` that is not finite, the value of the steps of `Normalization.normalizedRows` on
// `x / p`, `p = 2 ^ (Nat.log2 cols + 2)`, where that is finite (`Tensor.orFiniteWhere`): the scale
// the IEEE maximum of the largest centered magnitude (a NaN skipped) and `r = root / p`, the
// stabilizer `(r / scale) ^ 2` negated when `negative`, the inverse standard deviation
// `1 / std / scale / p`, or `1 / std / p / scale` where that is not finite, each quotient by a count
// the exact quotient rounded once, every other step one operation of the format, every row sum a
// left fold in the order of `(outer, inner)`. Every other entry, and every other row, is copied.
// `root` holds each row's `sqrt |epsilon|` in the format. Returns `(xHat, invStd)`, new tensors.
std::pair<Tensor, Tensor> rescaled(const Tensor& x, const Tensor& flag, const Tensor& xHat,
                                   const Tensor& invStd, const Tensor& root, uint64_t outer,
                                   uint64_t rows, uint64_t inner, bool negative);

// Batch normalization with running statistics: each entry of `xHat` that is not finite becomes
// `(x / 2 - mean / 2) / (denominator / 2)` (`BatchNorm.runningNormalized`), each halving the exact
// quotient rounded once, where that is finite; every other entry is copied. Operands of one size.
Tensor halved(const Tensor& xHat, const Tensor& x, const Tensor& mean, const Tensor& denominator);

// The rescaled retry of the statistics of the rows of the row-major `[rows, cols]` tensor `x`, from
// their plain means `mean` and two-pass population variances `variance` (`[rows]` each): a plain
// value that is not finite, in a row whose largest magnitude `c` is finite (a NaN entry
// propagates), becomes its value from `y = x / c`, the mean `mean y * c` or the variance
// `mean ((y - mean y) ^ 2) * c * c`, each mean a left fold from `+0` divided once by `cols` and
// every other step one operation of the format. Every other value is copied. Returns
// `(mean, variance)`, new tensors.
std::pair<Tensor, Tensor> moments(const Tensor& x, const Tensor& mean, const Tensor& variance,
                                  uint64_t rows, uint64_t cols);

}  // namespace exact
}  // namespace torchlean
