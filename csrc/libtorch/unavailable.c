#include <lean/lean.h>
#include <lean/mimalloc.h>

#include <stdint.h>

// Backend linked without LibTorch (the default `scripts/lake.sh build`).
//
// Every Lean extern of the GPU buffer ABI resolves here so the default build links, but no buffer
// can ever be created: `torchlean_cuda_runtime_status` reports 0, CUDA sessions are rejected
// before they start, IO constructors return an error, readings are zero and the pure operations
// panic. The definitions are generated from the ABI list `abi.h`, against which the LibTorch
// backend is compiled too. Build with `-K cuda=true` to link `csrc/libtorch` instead.

#define TORCHLEAN_UNAVAILABLE_MESSAGE \
  "TorchLean was built without LibTorch; rebuild with `scripts/lake.sh -R -K cuda=true build`"

static lean_obj_res unavailable_io(void) {
  return lean_io_result_mk_error(
      lean_mk_io_user_error(lean_mk_string(TORCHLEAN_UNAVAILABLE_MESSAGE)));
}

#define TORCHLEAN_ABI_IO(NAME, ...) \
  LEAN_EXPORT lean_obj_res NAME(__VA_ARGS__) { return unavailable_io(); }
#define TORCHLEAN_ABI_ZERO(BOX, NAME, ...) \
  LEAN_EXPORT lean_obj_res NAME(__VA_ARGS__) { return lean_io_result_mk_ok(BOX(0u)); }
#define TORCHLEAN_ABI_PURE(TYPE, NAME, ...) \
  LEAN_EXPORT TYPE NAME(__VA_ARGS__) { lean_internal_panic(TORCHLEAN_UNAVAILABLE_MESSAGE); }
// Declared from the list, so that the definitions below are compiled against it.
#define TORCHLEAN_ABI_OWN(TYPE, NAME, ...) LEAN_EXPORT TYPE NAME(__VA_ARGS__);

#include "abi.h"

#undef TORCHLEAN_ABI_OWN
#undef TORCHLEAN_ABI_PURE
#undef TORCHLEAN_ABI_ZERO
#undef TORCHLEAN_ABI_IO

LEAN_EXPORT lean_obj_res torchlean_libtorch_version(void) {
  return lean_io_result_mk_ok(lean_mk_string("unavailable"));
}

LEAN_EXPORT lean_obj_res torchlean_libtorch_platform(void) {
  return lean_io_result_mk_ok(lean_mk_string("unavailable"));
}

// Returning unused Lean heap pages to the OS is host work and does not need LibTorch.
LEAN_EXPORT lean_obj_res torchlean_runtime_collect_allocator(void) {
  mi_collect(false);
  return lean_io_result_mk_ok(lean_box(0));
}

// A resident launch reports its failure as a value, `Except.error`.
LEAN_EXPORT lean_obj_res torchlean_kernel_run_resident(
    b_lean_obj_arg source, uint32_t format, b_lean_obj_arg encoding, uint64_t width,
    b_lean_obj_arg inputs, uint64_t count, uint8_t pointwise) {
  lean_object* failure = lean_alloc_ctor(0, 1, 0);
  lean_ctor_set(failure, 0, lean_mk_string(TORCHLEAN_UNAVAILABLE_MESSAGE));
  return failure;
}

// Settings read as off, so reports work in either build; an unknown setting is rejected.
LEAN_EXPORT lean_obj_res torchlean_libtorch_get_setting(uint32_t setting) {
  if (setting > 10u) {
    return lean_io_result_mk_error(
        lean_mk_io_user_error(lean_mk_string("LibTorch: unknown runtime setting")));
  }
  return lean_io_result_mk_ok(lean_box_uint32(0u));
}

// No mark is ever taken, so every id reads as three zero words: no time, no error, device 0.
LEAN_EXPORT lean_obj_res torchlean_profiler_resolve(b_lean_obj_arg marks) {
  const size_t total = lean_sarray_size(marks) / 8 * 24;
  lean_object* out = lean_alloc_sarray(1, total, total);
  for (size_t i = 0; i < total; ++i) lean_sarray_cptr(out)[i] = 0;
  return lean_io_result_mk_ok(out);
}

// No native call is ever recorded.
LEAN_EXPORT lean_obj_res torchlean_profiler_calls(uint32_t owner) {
  return lean_io_result_mk_ok(lean_alloc_sarray(1, 0, 0));
}
