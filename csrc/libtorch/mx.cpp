// OCP MX tensors (`TorchLean.CUDA.LibTorch.MX`): decoding to binary32.
//
// A tensor is two buffers of bytes, the element codes and the E8M0 scales. A block is 32
// consecutive elements, and with `packed` two codes share a byte, the first in the low four bits.
// The value of each code and the power of two of each scale code come from Lean as tables computed
// by FloatLib. `TorchLeanTest/CUDA/MX.lean` compares the results with FloatLib.
#include "torchlean_libtorch.h"
#include "replay.h"

namespace torchlean::operators {

namespace {

using namespace torchlean;

constexpr int64_t kBlock = 32;
constexpr int64_t kScaleCodes = 256;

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

// The powers of two of the scale codes.
Tensor scale_powers(b_lean_obj_arg powers) {
  auto table = tensor(powers);
  TORCHLEAN_CHECK(table.scalar_type() == kFloat && table.numel() == kScaleCodes,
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
    const auto power = lookup(scale_powers(powers), reshape(scale, {blocks, 1}));
    return box(reshape(aten<"mul.Tensor">(value, power), {static_cast<int64_t>(elements)}));
  });
}

}  // namespace torchlean::operators
