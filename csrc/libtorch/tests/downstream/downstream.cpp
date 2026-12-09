// The native exports of a downstream package, written as such a package writes them: with the
// bridge's public header alone, compiled against the Stable ABI and linked against the production
// backend (README.md).
#include "torchlean_libtorch.h"

using namespace torchlean;

namespace {

// `scale x w + tanh x` of two buffers of one size and dtype.
Tensor gate(b_lean_obj_arg x, b_lean_obj_arg w, double scale) {
  const auto a = tensor(x);
  const auto b = tensor(w);
  TORCHLEAN_CHECK(a.numel() == b.numel() && a.scalar_type() == b.scalar_type(),
                  "downstream gate: the buffers differ in size or dtype");
  return add(aten<"mul.Tensor">(aten<"mul.Tensor">(a, b), scalar_for(a, scale)),
             aten<"tanh">(a));
}

// The function `offset` calls first, if the check has set one.
void (*offset_hook)() = nullptr;

// `x + k` of a binary32 buffer by a generated kernel whose source holds `k`, so that each `k` is
// a kernel of its own in the bridge's module cache.
Tensor offset(b_lean_obj_arg x, uint32_t k) {
  if (offset_hook) offset_hook();
  const auto a = tensor(x);
  TORCHLEAN_CHECK(a.scalar_type() == kFloat, "downstream offset: a binary32 buffer expected");
  const std::string source =
      "extern \"C\" __global__ void torchlean_kernel(const float* x, unsigned long long size,\n"
      "    float* out, long long* error, unsigned long long count) {\n"
      "  unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;\n"
      "  if (index < count) out[index] = x[index] + " + std::to_string(k) + ".0f;\n"
      "}\n";
  // It reads only `x[index]` below `x`'s size and waits for nothing, as a captured launch must.
  return run_kernel(source, {a}, kFloat, static_cast<uint64_t>(a.numel()), 1, false);
}

}  // namespace

// `gate`, marked replayable.
extern "C" LEAN_EXPORT lean_obj_res torchlean_downstream_gate(b_lean_obj_arg x, b_lean_obj_arg w,
                                                              double scale) {
  TORCHLEAN_REPLAYABLE(torchlean_downstream_gate, x, w, scale);
  return invoke([&] { return box(gate(x, w, scale)); });
}

// `gate`, not marked replayable: a region that reaches it goes on eagerly.
extern "C" LEAN_EXPORT lean_obj_res torchlean_downstream_gate_unmarked(b_lean_obj_arg x,
                                                                       b_lean_obj_arg w,
                                                                       double scale) {
  return invoke([&] { return box(gate(x, w, scale)); });
}

// `offset`, marked replayable.
extern "C" LEAN_EXPORT lean_obj_res torchlean_downstream_offset(b_lean_obj_arg x, uint32_t k) {
  TORCHLEAN_REPLAYABLE(torchlean_downstream_offset, x, k);
  return invoke([&] { return box(offset(x, k)); });
}

// Sets the function `torchlean_downstream_offset` calls first each time it runs, eagerly or as a
// replay records, captures, checks or recomputes it, or none: the check's way to act while a
// replay captures. It does not change the export's result.
extern "C" LEAN_EXPORT void torchlean_downstream_set_offset_hook(void (*hook)()) {
  offset_hook = hook;
}

// The text of the reproducible product's kernel that the bridge's cache keeps for `key` under
// this library's owner, `downstream`, from `generate` (a Lean
// `Unit → TorchLean.Kernel.Matmul.Launch`) when it keeps none.
extern "C" LEAN_EXPORT lean_obj_res torchlean_downstream_source(b_lean_obj_arg key,
                                                                b_lean_obj_arg generate) {
  const auto launch = matmul_source("downstream", string_of(key), generate);
  const auto& text = *launch.kernel.text;
  return lean_mk_string_from_bytes(text.data(), text.size());
}

// Whether an entry of the buffer is not finite, read by one guard; marked replayable.
extern "C" LEAN_EXPORT uint8_t torchlean_downstream_nonfinite(b_lean_obj_arg x) {
  TORCHLEAN_REPLAYABLE(torchlean_downstream_nonfinite, x);
  return invoke([&]() -> uint8_t {
    return replay::guard(aten<"logical_not">(aten<"all">(finite(tensor(x))))) ? 1 : 0;
  });
}
