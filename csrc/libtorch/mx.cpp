// OCP MX tensors (`TorchLean.CUDA.LibTorch.MX`): decoding to binary32 and conversion from it.
//
// A tensor is two buffers of bytes, the element codes and the E8M0 scales. A block is 32
// consecutive elements, and with `packed` two codes share a byte, the first in the low four bits.
// The element rules come from Lean as tables computed by FloatLib: the value of each code, the
// power of two of each scale code, and the conversion to an element as a step function. This code
// looks values up in them, and implements the byte layout, the scale selection of section 6.3 of
// the OCP MX 1.0 specification and the NaN block. `TorchLeanTest/CUDA/MX.lean` compares the
// results with FloatLib.
#include "torchlean_libtorch.h"
#include "replay.h"

#include <tuple>

namespace torchlean::operators {

namespace {

using namespace torchlean;

constexpr int64_t kBlock = 32;
constexpr int64_t kScaleCodes = 256;
constexpr int64_t kScaleBias = 127;
constexpr int64_t kNaNScale = 255;

// The byte tensor of a buffer of `count` bytes. `tensor` reads native scalars alone, so this makes
// its checks for a buffer of bytes, and the running export then runs on the buffer's device.
Tensor bytes_of(b_lean_obj_arg object, int64_t count) {
  TORCHLEAN_CHECK(is_buffer(object), "mx: expected a buffer");
  const auto* buffer = torchlean_cuda_buffer_unbox(object);
  TORCHLEAN_CHECK(buffer->tensor.has_value(), "mx: buffer has been released");
  TORCHLEAN_CHECK(buffer->format && buffer->width == 1, "mx: expected a buffer of bytes");
  TORCHLEAN_CHECK(buffer->tensor->numel() == count,
                  "mx: the number of bytes does not match the shape");
  on(*buffer->tensor);
  return *buffer->tensor;
}

Tensor converted(const Tensor& x, ScalarType dtype) {
  return aten<"to.dtype">(x, dtype, false, false);
}

// The entry of the vector `table` at each of the 32-bit indices `index`, in the shape of `index`.
Tensor lookup(const Tensor& table, const Tensor& index) {
  return reshape(aten<"index_select">(table, 0, reshape(index, {index.numel()})), index.sizes());
}

// The powers of two of the scale codes, a table of `dtype`.
Tensor scale_powers(b_lean_obj_arg powers, ScalarType dtype) {
  auto table = tensor(powers);
  TORCHLEAN_CHECK(table.scalar_type() == dtype && table.numel() == kScaleCodes,
                  "mx: the scale table does not match");
  return table;
}

int64_t block_count(uint32_t elements) {
  TORCHLEAN_CHECK(elements % kBlock == 0, "mx: the elements must be whole blocks of 32");
  return elements / kBlock;
}

}  // namespace

// Each element's value times its block's power of two, one binary32 multiplication. It is exact
// where the product is a finite binary32 value and overflows to an infinity beyond.
extern "C" LEAN_EXPORT lean_obj_res torchlean_mx_decode_io(
    b_lean_obj_arg codes, b_lean_obj_arg scales, b_lean_obj_arg values, b_lean_obj_arg powers,
    uint32_t elements, uint8_t packed) {
  TORCHLEAN_REPLAYABLE_IO(torchlean_mx_decode_io, codes, scales, values, powers, elements, packed);
  return io([&] {
    const int64_t blocks = block_count(elements);
    auto code = bytes_of(codes, packed ? elements / 2 : elements);
    const auto scale = converted(bytes_of(scales, blocks), kInt);
    const auto table = tensor(values);
    // A six-bit code is checked at its upload, so every code of the buffer is in its table.
    TORCHLEAN_CHECK(table.scalar_type() == kFloat &&
                        (packed ? table.numel() == 16
                                : table.numel() == 64 || table.numel() == 256),
                    "mx: the element table does not match");
    if (packed)
      code = aten<"stack">({aten<"bitwise_and.Tensor">(code, scalar_for(code, int64_t{15})),
                            aten<"bitwise_right_shift.Tensor">(code, scalar_for(code, int64_t{4}))},
                           1);
    const auto value = lookup(table, converted(reshape(code, {blocks, kBlock}), kInt));
    const auto power = lookup(scale_powers(powers, kFloat), reshape(scale, {blocks, 1}));
    return box(reshape(aten<"mul.Tensor">(value, power), {static_cast<int64_t>(elements)}));
  });
}

// The codes and scales of binary32 values. Everything before the lookups is exact: the arithmetic
// is binary64, where every finite binary32 value but zero is normal and its quotient by a power of
// two from 2^-127 to 2^127 is a value. `breakpoints` has n entries, and `positive` and `negative`
// the 2n + 1 words for an input with a clear and with a set sign bit: entry 2i for an input
// between breakpoints i - 1 and i, entry 2i + 1 for one equal to breakpoint i. `given` is an
// `Option` of the scale codes. Without it a block takes the exponent floor(log2 m) - max_power for
// its largest magnitude m, at least -127, and 0 when m is 0.
extern "C" LEAN_EXPORT lean_obj_res torchlean_mx_quantize_io(
    b_lean_obj_arg input, b_lean_obj_arg breakpoints, b_lean_obj_arg positive,
    b_lean_obj_arg negative, b_lean_obj_arg powers, b_lean_obj_arg given, b_lean_obj_arg format,
    uint32_t elements, uint8_t max_power, uint8_t packed) {
  TORCHLEAN_REPLAYABLE_IO(torchlean_mx_quantize_io, input, breakpoints, positive, negative, powers,
                          given, format, elements, max_power, packed);
  return io([&] {
    const int64_t blocks = block_count(elements);
    const auto x = tensor(input);
    TORCHLEAN_CHECK(x.scalar_type() == kFloat, "mx: conversion takes a binary32 buffer");
    TORCHLEAN_CHECK(x.numel() == static_cast<int64_t>(elements),
                    "mx: the input's size does not match the shape");
    const auto points = tensor(breakpoints);
    const auto clear = tensor(positive);
    const auto set = tensor(negative);
    const int64_t words = 2 * points.numel() + 1;
    TORCHLEAN_CHECK(points.scalar_type() == kDouble && clear.scalar_type() == kDouble &&
                        set.scalar_type() == kDouble && clear.numel() == words &&
                        set.numel() == words,
                    "mx: the conversion table does not match");

    const auto lanes = converted(reshape(x, {blocks, kBlock}), kDouble);
    // `amax` propagates a NaN, so the largest magnitude is finite exactly when every element is.
    const auto largest = aten<"amax">(aten<"abs">(lanes), {1}, true);
    const auto selected = [&] {
      // `frexp` writes m as f * 2^k with 1/2 <= f < 1, so floor(log2 m) = k - 1.
      const auto binade = converted(std::get<1>(aten<"frexp.Tensor">(largest)), kInt);
      const auto biased = add(binade, scalar_for(binade, kScaleBias - 1 - max_power));
      const auto clamped = aten<"maximum">(biased, aten<"zeros_like">(biased));
      return where(aten<"eq.Tensor">(largest, scalar_for(largest, 0.0)),
                   scalar_for(clamped, kScaleBias), clamped);
    };
    const auto requested =
        lean_is_scalar(given)
            ? selected()
            : converted(reshape(bytes_of(lean_ctor_get(given, 0), blocks), {blocks, 1}), kInt);
    const auto nan_block = aten<"logical_or">(
        aten<"logical_not">(finite(largest)),
        aten<"ge.Tensor">(requested, scalar_for(requested, kNaNScale)));
    const auto scale = where(nan_block, scalar_for(requested, kNaNScale), requested);

    // In a NaN block the quotients are NaN, whose index is that of a value above every breakpoint.
    const auto scaled =
        aten<"div.Tensor">(lanes, lookup(scale_powers(powers, kDouble), scale));
    const auto index = add(aten<"searchsorted.Tensor">(points, scaled, true, false),
                           aten<"searchsorted.Tensor">(points, scaled, true, true));
    const auto word = where(aten<"signbit">(scaled), lookup(set, index), lookup(clear, index));
    auto code = converted(where(nan_block, scalar_for(word, 0.0), word), kInt);
    if (packed) {
      const auto pairs = reshape(code, {static_cast<int64_t>(elements) / 2, 2});
      const auto high = aten<"select.int">(pairs, 1, 1);
      code = add(aten<"select.int">(pairs, 1, 0),
                 aten<"mul.Tensor">(high, scalar_for(high, int64_t{16})));
    }
    const auto code_bytes = converted(reshape(code, {code.numel()}), kByte);
    const auto scale_bytes = converted(reshape(scale, {blocks}), kByte);
    return cons(encoded(code_bytes, format, 1), encoded(scale_bytes, format, 1));
  });
}

}  // namespace torchlean::operators
