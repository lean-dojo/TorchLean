/*
 * The per-thread state of TorchLean's profiler (TorchLean/NN/Profiler/Capture.lean), in a file and
 * library of its own (`torchlean_profiler_thread` in the lakefile), so that a Lean program that
 * uses the profiler links this file and Lean's runtime and nothing else of TorchLean.
 *
 * `torchlean_thread_id` is the value of Lean's `IO.getTID` for the calling thread, read once per
 * thread and kept in thread-local storage: on Linux `IO.getTID` is a system call, which the
 * profiler would otherwise make on every span. A child created by `fork` keeps its parent's
 * value; Lean's process API runs no Lean code in a child before `exec`.
 *
 * The cell holds at most one Lean object per thread and owns it: `torchlean_thread_cell_take`
 * hands it to the caller and leaves the cell empty (the scalar `lean_box(0)`, Lean's `none`, when
 * it is empty), and `torchlean_thread_cell_put` stores one, releasing what the cell held, or
 * empties the cell when given a scalar. Only the calling thread reaches its cell, so a value kept
 * there is never marked as shared between threads, and Lean updates a uniquely referenced one in
 * place. The cell is untyped: the one pair of Lean declarations that use it
 * (`Profiler.Local.take` and `Profiler.Local.put`) give it one type. What a thread leaves in its
 * cell when it exits is not released.
 */
#include <lean/lean.h>

#include <stdint.h>

#if defined(_MSC_VER)
#define TORCHLEAN_THREAD_LOCAL __declspec(thread)
#else
#define TORCHLEAN_THREAD_LOCAL _Thread_local
#endif

#if defined(__GNUC__) || defined(__clang__)
#define TORCHLEAN_WEAK __attribute__((weak))
#else
#define TORCHLEAN_WEAK
#endif

uint64_t lean_io_get_tid(void);

static TORCHLEAN_THREAD_LOCAL uint64_t torchlean_cached_tid;
static TORCHLEAN_THREAD_LOCAL int torchlean_has_tid;
static TORCHLEAN_THREAD_LOCAL lean_object *torchlean_cell;

LEAN_EXPORT uint64_t torchlean_thread_id(void) {
  if (!torchlean_has_tid) {
    torchlean_cached_tid = lean_io_get_tid();
    torchlean_has_tid = 1;
  }
  return torchlean_cached_tid;
}

LEAN_EXPORT lean_obj_res torchlean_thread_cell_take(void) {
  lean_object *value = torchlean_cell;
  torchlean_cell = NULL;
  return value == NULL ? lean_box(0) : value;
}

LEAN_EXPORT lean_obj_res torchlean_thread_cell_put(lean_obj_arg value) {
  lean_object *old = torchlean_cell;
  torchlean_cell = lean_is_scalar(value) ? NULL : value;
  if (old != NULL) {
    lean_dec_ref(old);
  }
  return lean_box(0);
}

/*
 * The boxed wrappers that Lean's evaluator resolves an external declaration through, for `#eval`
 * and the documentation examples; weak, as in torchlean_tensor.c, so that they do not conflict
 * with the strong definitions that compiled modules generate.
 */
LEAN_EXPORT TORCHLEAN_WEAK lean_obj_res
lp_TorchLean_TorchLean_Profiler_threadId___boxed(void) {
  return lean_box_uint64(torchlean_thread_id());
}

LEAN_EXPORT TORCHLEAN_WEAK lean_obj_res
lp_TorchLean_TorchLean_Profiler_Local_take___boxed(void) {
  return torchlean_thread_cell_take();
}

LEAN_EXPORT TORCHLEAN_WEAK lean_obj_res
lp_TorchLean_TorchLean_Profiler_Local_put___boxed(lean_obj_arg value) {
  return torchlean_thread_cell_put(value);
}

#undef TORCHLEAN_WEAK
#undef TORCHLEAN_THREAD_LOCAL
