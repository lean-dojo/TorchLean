#include <lean/lean.h>

#include <stdint.h>
#include <stdlib.h>
#include <stdatomic.h>
#include <string.h>

#if !defined(_WIN32)
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define TORCHLEAN_WEAK __attribute__((weak))
#else
#define TORCHLEAN_WEAK
#endif

static size_t torchlean_clamped_nat(b_lean_obj_arg value, size_t upper) {
  if (!lean_is_scalar(value)) {
    return upper;
  }
  size_t result = lean_unbox(value);
  return result < upper ? result : upper;
}

static size_t torchlean_grown_capacity(size_t current, size_t needed) {
  size_t capacity = current < 4 ? 4 : current;
  while (capacity < needed) {
    if (capacity > SIZE_MAX / 2) {
      return needed;
    }
    capacity *= 2;
  }
  return capacity;
}

/*
 * Append source[start:stop] to output.
 *
 * The Lean declaration keeps `source`, `start`, and `stop` borrowed and owns
 * `output`. Bounds follow `Array.extract`: oversized natural numbers clamp to
 * the source length, including heap-allocated big naturals.
 */
LEAN_EXPORT lean_obj_res torchlean_float_array_append_slice(
    b_lean_obj_arg source, b_lean_obj_arg start_obj,
    b_lean_obj_arg stop_obj, lean_obj_arg output) {
  size_t source_size = lean_sarray_size(source);
  size_t start = torchlean_clamped_nat(start_obj, source_size);
  size_t stop = torchlean_clamped_nat(stop_obj, source_size);
  if (stop <= start) {
    return output;
  }

  size_t length = stop - start;
  size_t output_size = lean_sarray_size(output);
  if (output_size > SIZE_MAX - length) {
    lean_internal_panic_out_of_memory();
  }
  size_t needed = output_size + length;

  // A uniquely owned output with room is extended in place; otherwise copy into a larger array.
  if (lean_is_exclusive(output) &&
      lean_sarray_capacity(output) >= needed) {
    double *output_data = lean_float_array_cptr(output);
    const double *source_data = lean_float_array_cptr(source);
    memmove(output_data + output_size, source_data + start,
            length * sizeof(double));
    lean_sarray_set_size(output, needed);
    return output;
  }

  size_t capacity =
      torchlean_grown_capacity(lean_sarray_capacity(output), needed);
  if (lean_alloc_sarray_would_overflow(sizeof(double), capacity)) {
    lean_internal_panic_out_of_memory();
  }
  lean_object *result =
      lean_alloc_sarray(sizeof(double), needed, capacity);
  double *result_data = lean_float_array_cptr(result);
  const double *output_data = lean_float_array_cptr(output);
  const double *source_data = lean_float_array_cptr(source);
  memcpy(result_data, output_data, output_size * sizeof(double));
  memcpy(result_data + output_size, source_data + start,
         length * sizeof(double));
  lean_dec(output);
  return result;
}

/*
 * The tile edge of the transposes of a [rows, columns] rectangle.
 *
 * A 32-wide tile thrashes L1 cache sets at common power-of-two strides.
 * Sixteen is best for small matrices; eight keeps the larger-stride case
 * below the cache associativity limit.
 */
static size_t torchlean_transpose_tile(size_t rows, size_t columns) {
  return (rows >= 256 || columns >= 256) ? 8 : 16;
}

/*
 * Run STATEMENT once per entry of the row-major [rows, columns] rectangle,
 * tile by tile, with source_index = row * columns + column and result_index
 * = column * rows + row, the entry's index in the row-major [columns, rows]
 * transpose. Blocking keeps both the source reads and the output writes
 * within a small working set. The packed, moved and retained transposes
 * differ only in STATEMENT, which each compiles into the walk.
 */
#define TORCHLEAN_TRANSPOSE_TILES(STATEMENT)                              \
  do {                                                                    \
    const size_t tile = torchlean_transpose_tile(rows, columns);          \
    for (size_t row_block = 0; row_block < rows; row_block += tile) {     \
      size_t row_stop = row_block + tile;                                 \
      if (row_stop > rows) {                                              \
        row_stop = rows;                                                  \
      }                                                                   \
      for (size_t column_block = 0; column_block < columns;               \
           column_block += tile) {                                        \
        size_t column_stop = column_block + tile;                         \
        if (column_stop > columns) {                                      \
          column_stop = columns;                                          \
        }                                                                 \
        for (size_t row = row_block; row < row_stop; ++row) {             \
          for (size_t column = column_block; column < column_stop;        \
               ++column) {                                                \
            size_t source_index = row * columns + column;                 \
            size_t result_index = column * rows + row;                    \
            STATEMENT                                                     \
          }                                                               \
        }                                                                 \
      }                                                                   \
    }                                                                     \
  } while (0)

/*
 * Transpose one row-major [rows, columns] FloatArray into
 * [columns, rows].
 *
 * The Lean caller proves that rows * columns is exactly the source length,
 * so the checks below only defend the FFI boundary.
 */
LEAN_EXPORT lean_obj_res torchlean_float_array_transpose2d(
    b_lean_obj_arg source, b_lean_obj_arg rows_obj,
    b_lean_obj_arg columns_obj) {
  size_t rows = lean_usize_of_nat(rows_obj);
  size_t columns = lean_usize_of_nat(columns_obj);
  size_t source_size = lean_sarray_size(source);

  if (rows != 0 && columns > SIZE_MAX / rows) {
    lean_internal_panic("torchlean FloatArray transpose dimensions overflow");
  }
  size_t output_size = rows * columns;
  if (output_size != source_size) {
    lean_internal_panic("torchlean FloatArray transpose size mismatch");
  }
  if (lean_alloc_sarray_would_overflow(sizeof(double), output_size)) {
    lean_internal_panic_out_of_memory();
  }

  lean_object *result =
      lean_alloc_sarray(sizeof(double), output_size, output_size);
  /* A zero column count permits arbitrarily large row dimensions. */
  if (output_size == 0) {
    return result;
  }
  const double *source_data = lean_float_array_cptr(source);
  double *result_data = lean_float_array_cptr(result);
  TORCHLEAN_TRANSPOSE_TILES(
      result_data[result_index] = source_data[source_index];);
  return result;
}

/*
 * Transpose one row-major ordinary Lean Array into [columns, rows].
 *
 * Generic tensor storage is an Array of retained Lean objects. Moving the
 * pointers directly avoids scalar unboxing/reboxing and preserves exact
 * values such as rationals and bit-level IEEE records. A uniquely owned square
 * array is transposed in place. Other uniquely owned arrays transfer their
 * element ownership to the output; shared arrays retain each copied element.
 */
LEAN_EXPORT lean_obj_res torchlean_array_transpose2d(
    lean_obj_arg source, b_lean_obj_arg rows_obj,
    b_lean_obj_arg columns_obj) {
  size_t rows = lean_usize_of_nat(rows_obj);
  size_t columns = lean_usize_of_nat(columns_obj);
  size_t source_size = lean_array_size(source);

  if (rows != 0 && columns > SIZE_MAX / rows) {
    lean_internal_panic("torchlean Array transpose dimensions overflow");
  }
  size_t output_size = rows * columns;
  if (output_size != source_size) {
    lean_internal_panic("torchlean Array transpose size mismatch");
  }

  /* Empty rectangles need no traversal, regardless of either dimension. */
  if (output_size == 0) {
    return source;
  }

  if (rows == columns && lean_is_exclusive(source)) {
    const size_t tile = torchlean_transpose_tile(rows, columns);
    lean_object **data = lean_array_cptr(source);
    for (size_t row_block = 0; row_block < rows; row_block += tile) {
      size_t row_stop = row_block + tile;
      if (row_stop > rows) {
        row_stop = rows;
      }
      for (size_t column_block = row_block; column_block < columns;
           column_block += tile) {
        size_t column_stop = column_block + tile;
        if (column_stop > columns) {
          column_stop = columns;
        }
        for (size_t row = row_block; row < row_stop; ++row) {
          size_t column_start = column_block;
          if (column_block == row_block && column_start <= row) {
            column_start = row + 1;
          }
          for (size_t column = column_start; column < column_stop; ++column) {
            lean_object *value = data[row * columns + column];
            data[row * columns + column] = data[column * rows + row];
            data[column * rows + row] = value;
          }
        }
      }
    }
    return source;
  }

  bool move_elements = lean_is_exclusive(source);
  lean_object *result = lean_alloc_array(output_size, output_size);
  lean_object **source_data = lean_array_cptr(source);
  lean_object **result_data = lean_array_cptr(result);

  if (move_elements) {
    TORCHLEAN_TRANSPOSE_TILES(
        result_data[result_index] = source_data[source_index];);
    lean_free_object(source);
  } else {
    TORCHLEAN_TRANSPOSE_TILES(
        lean_object *value = source_data[source_index];
        lean_inc(value);
        result_data[result_index] = value;);
    lean_dec(source);
  }
  return result;
}

/* Allocate the output of Array.zipWith, which truncates to the shorter input.
 * Tensor callers have matching shapes, but the safe Lean buffer primitives
 * also accept unequal lengths and their native bodies must preserve that model.
 */
static lean_obj_res torchlean_float_zip_output(
    b_lean_obj_arg left, b_lean_obj_arg right) {
  size_t left_size = lean_sarray_size(left);
  size_t right_size = lean_sarray_size(right);
  size_t size = left_size < right_size ? left_size : right_size;
  if (lean_alloc_sarray_would_overflow(sizeof(double), size)) {
    lean_internal_panic_out_of_memory();
  }
  return lean_alloc_sarray(sizeof(double), size, size);
}

/*
 * Apply one BinaryOp to two packed arrays in one binary64 output loop.
 *
 * The op codes follow the constructor order of BinaryOp: add, sub, mul, div.
 * We switch once, outside the loop, so each loop performs one IEEE binary64
 * operation per element in scalar order, and the compiler may vectorize it.
 * UInt8 entries convert exactly to binary64. Separate functions for the two
 * mixed operand orders keep the scalar Float expression, including the
 * implementation-defined NaN payload selection.
 */
#define TORCHLEAN_ZIP_LOOP(LEFT, OPERATOR, RIGHT)                         \
  for (size_t index = 0; index < output_size; ++index) {                  \
    result_data[index] = (LEFT) OPERATOR (RIGHT);                         \
  }

#define TORCHLEAN_BINARY_SWITCH(LEFT, RIGHT)                              \
  switch (op) {                                                           \
    case 0:                                                               \
      TORCHLEAN_ZIP_LOOP(LEFT, +, RIGHT)                                  \
      break;                                                              \
    case 1:                                                               \
      TORCHLEAN_ZIP_LOOP(LEFT, -, RIGHT)                                  \
      break;                                                              \
    case 2:                                                               \
      TORCHLEAN_ZIP_LOOP(LEFT, *, RIGHT)                                  \
      break;                                                              \
    case 3:                                                               \
      TORCHLEAN_ZIP_LOOP(LEFT, /, RIGHT)                                  \
      break;                                                              \
    default:                                                              \
      lean_internal_panic_unreachable();                                  \
  }

LEAN_EXPORT lean_obj_res torchlean_float_array_binary(
    uint8_t op, b_lean_obj_arg left, b_lean_obj_arg right) {
  lean_object *result = torchlean_float_zip_output(left, right);
  size_t output_size = lean_sarray_size(result);
  const double *left_data = lean_float_array_cptr(left);
  const double *right_data = lean_float_array_cptr(right);
  double *result_data = lean_float_array_cptr(result);
  TORCHLEAN_BINARY_SWITCH(left_data[index], right_data[index])
  return result;
}

LEAN_EXPORT lean_obj_res torchlean_byte_float_array_binary(
    uint8_t op, b_lean_obj_arg left, b_lean_obj_arg right) {
  lean_object *result = torchlean_float_zip_output(left, right);
  size_t output_size = lean_sarray_size(result);
  const uint8_t *left_data = lean_sarray_cptr(left);
  const double *right_data = lean_float_array_cptr(right);
  double *result_data = lean_float_array_cptr(result);
  TORCHLEAN_BINARY_SWITCH((double)left_data[index], right_data[index])
  return result;
}

LEAN_EXPORT lean_obj_res torchlean_float_byte_array_binary(
    uint8_t op, b_lean_obj_arg left, b_lean_obj_arg right) {
  lean_object *result = torchlean_float_zip_output(left, right);
  size_t output_size = lean_sarray_size(result);
  const double *left_data = lean_float_array_cptr(left);
  const uint8_t *right_data = lean_sarray_cptr(right);
  double *result_data = lean_float_array_cptr(result);
  TORCHLEAN_BINARY_SWITCH(left_data[index], (double)right_data[index])
  return result;
}

#undef TORCHLEAN_BINARY_SWITCH
#undef TORCHLEAN_ZIP_LOOP

/*
 * Sync the file or directory at `path` to its storage device: `fsync` on a
 * descriptor opened for reading, which on POSIX systems flushes the file's
 * data, or a directory's entries, whichever descriptor wrote them. A file
 * system that cannot sync that kind of file (`EINVAL`, `ENOTSUP`) is not an
 * error. With `skip_unreadable`, a path that this process may not open for
 * reading (`EACCES`, `EPERM`) is passed over too; a failure of the sync itself
 * is still an error. Windows builds sync nothing.
 */
LEAN_EXPORT lean_obj_res torchlean_sync_path(b_lean_obj_arg path,
                                             uint8_t skip_unreadable) {
#if defined(_WIN32)
  (void)path;
  (void)skip_unreadable;
#else
  int descriptor;
  do {
    descriptor = open(lean_string_cstr(path), O_RDONLY | O_CLOEXEC);
  } while (descriptor < 0 && errno == EINTR);
  if (descriptor < 0) {
    if (skip_unreadable && (errno == EACCES || errno == EPERM)) {
      return lean_io_result_mk_ok(lean_box(0));
    }
    return lean_io_result_mk_error(lean_decode_io_error(errno, path));
  }
  int status;
  do {
    status = fsync(descriptor);
  } while (status != 0 && errno == EINTR);
  int error = status != 0 && errno != EINVAL && errno != ENOTSUP ? errno : 0;
  close(descriptor);
  if (error != 0) {
    return lean_io_result_mk_error(lean_decode_io_error(error, path));
  }
#endif
  return lean_io_result_mk_ok(lean_box(0));
}

/*
 * The target of the symbolic link at `path` (`readlink`), as `some target`,
 * or `none` when `path` is not a symbolic link (`EINVAL`). A target that is
 * not UTF-8 is an error (`EILSEQ`), since a Lean string cannot name it. Windows
 * builds read no links and give `none`.
 */
LEAN_EXPORT lean_obj_res torchlean_read_link(b_lean_obj_arg path) {
#if defined(_WIN32)
  (void)path;
  return lean_io_result_mk_ok(lean_box(0));
#else
  for (size_t capacity = 256;; capacity *= 2) {
    char *buffer = malloc(capacity);
    if (buffer == NULL) {
      return lean_io_result_mk_error(lean_decode_io_error(ENOMEM, path));
    }
    ssize_t size = readlink(lean_string_cstr(path), buffer, capacity);
    if (size < 0) {
      int error = errno;
      free(buffer);
      if (error == EINVAL) {
        return lean_io_result_mk_ok(lean_box(0));
      }
      return lean_io_result_mk_error(lean_decode_io_error(error, path));
    }
    if ((size_t)size < capacity) {
      /* `lean_mk_string_from_bytes` replaces what is not UTF-8, so a changed
       * string is a target that no Lean string names. */
      lean_object *target = lean_mk_string_from_bytes(buffer, (size_t)size);
      int valid = lean_string_size(target) - 1 == (size_t)size &&
                  memcmp(lean_string_cstr(target), buffer, (size_t)size) == 0;
      free(buffer);
      if (!valid) {
        lean_dec_ref(target);
        return lean_io_result_mk_error(lean_decode_io_error(EILSEQ, path));
      }
      lean_object *some = lean_alloc_ctor(1, 1, 0);
      lean_ctor_set(some, 0, target);
      return lean_io_result_mk_ok(some);
    }
    /* The target may be longer than the buffer: read it again into one twice
     * the size. */
    free(buffer);
  }
#endif
}

/*
 * Lean's evaluator resolves an external declaration through the generated
 * boxed wrapper name, while compiled modules generate these wrappers
 * themselves. Weak definitions make the wrappers available from the package
 * dynamic library without conflicting with the generated strong definitions
 * in ordinary executables.
 */
LEAN_EXPORT TORCHLEAN_WEAK lean_obj_res
lp_TorchLean_TorchLean_Storage_floatBufferAppendSlice___boxed(
    lean_obj_arg source, lean_obj_arg start, lean_obj_arg stop,
    lean_obj_arg output) {
  lean_object *result =
      torchlean_float_array_append_slice(source, start, stop, output);
  lean_dec(stop);
  lean_dec(start);
  lean_dec_ref(source);
  return result;
}

LEAN_EXPORT TORCHLEAN_WEAK lean_obj_res
lp_TorchLean_TorchLean_Native_floatBufferTranspose2D___boxed(
    lean_obj_arg source, lean_obj_arg rows, lean_obj_arg columns,
    lean_obj_arg h_size) {
  (void)h_size;
  lean_object *result =
      torchlean_float_array_transpose2d(source, rows, columns);
  lean_dec(columns);
  lean_dec(rows);
  lean_dec_ref(source);
  return result;
}

LEAN_EXPORT TORCHLEAN_WEAK lean_obj_res
lp_TorchLean_TorchLean_Native_arrayBufferTranspose2D___boxed(
    lean_obj_arg type, lean_obj_arg source, lean_obj_arg rows,
    lean_obj_arg columns, lean_obj_arg h_size) {
  (void)type;
  (void)h_size;
  lean_object *result = torchlean_array_transpose2d(source, rows, columns);
  lean_dec(columns);
  lean_dec(rows);
  return result;
}

LEAN_EXPORT TORCHLEAN_WEAK lean_obj_res
lp_TorchLean_TorchLean_Native_floatBufferBinary___boxed(
    lean_obj_arg op, lean_obj_arg left, lean_obj_arg right) {
  lean_object *result =
      torchlean_float_array_binary((uint8_t)lean_unbox(op), left, right);
  lean_dec_ref(right);
  lean_dec_ref(left);
  return result;
}

LEAN_EXPORT TORCHLEAN_WEAK lean_obj_res
lp_TorchLean_TorchLean_Native_byteFloatBufferBinary___boxed(
    lean_obj_arg op, lean_obj_arg left, lean_obj_arg right) {
  lean_object *result =
      torchlean_byte_float_array_binary((uint8_t)lean_unbox(op), left, right);
  lean_dec_ref(right);
  lean_dec_ref(left);
  return result;
}

LEAN_EXPORT TORCHLEAN_WEAK lean_obj_res
lp_TorchLean_TorchLean_Native_floatByteBufferBinary___boxed(
    lean_obj_arg op, lean_obj_arg left, lean_obj_arg right) {
  lean_object *result =
      torchlean_float_byte_array_binary((uint8_t)lean_unbox(op), left, right);
  lean_dec_ref(right);
  lean_dec_ref(left);
  return result;
}

LEAN_EXPORT TORCHLEAN_WEAK lean_obj_res
lp_TorchLean_TorchLean_Checkpoint_syncPath___boxed(
    lean_obj_arg path, lean_obj_arg skip_unreadable) {
  lean_object *result =
      torchlean_sync_path(path, (uint8_t)lean_unbox(skip_unreadable));
  lean_dec_ref(path);
  return result;
}

LEAN_EXPORT TORCHLEAN_WEAK lean_obj_res
lp_TorchLean_TorchLean_Checkpoint_readLink_x3f___boxed(lean_obj_arg path) {
  lean_object *result = torchlean_read_link(path);
  lean_dec_ref(path);
  return result;
}

/*
 * Every binary64 entry of `values` rounded once to binary32, ties to even, as `Float.toFloat32`
 * rounds it (`(float)x` in C, which is how Lean's runtime implements that function), into a new
 * array of boxed binary32 values: the Lean definition `TensorTransfer.float32Array` without its
 * per-entry closure calls and array growth.
 *
 * Entries with the same binary32 bits may share one boxed object. A direct-mapped table of
 * `TORCHLEAN_FLOAT32_SHARED` slots, local to the call, remembers the box of the latest value whose
 * bits hash to each slot; an entry whose bits equal its slot's takes a reference to that box
 * instead of allocating one. The boxes are immutable and are owned by the result, which holds
 * every box the table names until the call returns, so the table owns nothing. Data with few
 * distinct values (one-hot encodings, binary features, padding) then costs about one allocation
 * per distinct value instead of one per entry, as long as those values' slots do not collide (two
 * values that alternate in one slot allocate at every entry, as before), and so does freeing the
 * result; other data allocates as before. The values, and so every bit a reader sees, are the
 * same either way.
 */
#define TORCHLEAN_FLOAT32_SHARED 256
LEAN_EXPORT lean_obj_res torchlean_float32_array_of_float_array(b_lean_obj_arg values) {
  size_t size = lean_sarray_size(values);
  const double *data = lean_float_array_cptr(values);
  lean_object *result = lean_alloc_array(size, size);
  lean_object **out = lean_array_cptr(result);
  lean_object *shared[TORCHLEAN_FLOAT32_SHARED] = {NULL};
  uint32_t shared_bits[TORCHLEAN_FLOAT32_SHARED];
  for (size_t i = 0; i < size; ++i) {
    float value = (float)data[i];
    uint32_t bits;
    memcpy(&bits, &value, sizeof bits);
    /* Fibonacci hashing: the top eight bits of the product pick the slot. */
    uint32_t slot = (uint32_t)(bits * UINT32_C(2654435769)) >> 24;
    lean_object *box = shared[slot];
    if (box != NULL && shared_bits[slot] == bits) {
      lean_inc_ref(box);
    } else {
      box = lean_box_float32(value);
      shared[slot] = box;
      shared_bits[slot] = bits;
    }
    out[i] = box;
  }
  return result;
}

LEAN_EXPORT TORCHLEAN_WEAK lean_obj_res
lp_TorchLean_TorchLean_TensorTransfer_float32Array___boxed(lean_obj_arg values) {
  lean_object *result = torchlean_float32_array_of_float_array(values);
  lean_dec_ref(values);
  return result;
}

/*
 * Every boxed binary32 entry of `values` widened exactly to binary64 (`(double)x`, as Lean's
 * runtime implements `Float32.toFloat`), in order, into a new `FloatArray` of the final size: the
 * Lean definition `TensorTransfer.float32Values` without its per-entry pushes.
 */
LEAN_EXPORT lean_obj_res torchlean_float_array_of_float32_array(b_lean_obj_arg values) {
  size_t size = lean_array_size(values);
  lean_object *const *in = lean_array_cptr((lean_object *)values);
  lean_object *result = lean_alloc_sarray(sizeof(double), size, size);
  double *out = lean_float_array_cptr(result);
  for (size_t i = 0; i < size; ++i) {
    out[i] = (double)lean_unbox_float32(in[i]);
  }
  return result;
}

LEAN_EXPORT TORCHLEAN_WEAK lean_obj_res
lp_TorchLean_TorchLean_TensorTransfer_float32Values___boxed(lean_obj_arg values) {
  lean_object *result = torchlean_float_array_of_float32_array(values);
  lean_dec_ref(values);
  return result;
}

/*
 * `Shape.Positions.memo owner key compute`: the arrays of positions that index operations derive
 * from host index data, kept in a table of `TORCHLEAN_MEMO_SLOTS` entries for the process. An entry
 * holds a reference to its owner, its key, its `compute` closure and its array, so none of them
 * changes (Lean copies a shared object before writing it) or is freed, and no other object takes
 * their addresses, while the entry lives. A lookup finds an entry with an equal key whose owner is
 * the same object, or, for an owner that is an array of scalars (small naturals such as `Fin n`
 * entries), an equal array, and whose closure is the same value as the caller's
 * (`torchlean_memo_same_value`: the same code and structurally equal captured values); it then
 * returns the entry's array and does not run `compute`. Compiled pure code computes the same result
 * from the same code and equal values, so a returned array is always `compute ()`, whatever the
 * caller's key; the key and the owner only sort the entries. Otherwise `compute` runs, outside the
 * table's lock, and its array goes into the table, which drops its least recently used entry when
 * it is full or holds more than `TORCHLEAN_MEMO_POSITIONS` positions. Every object the table keeps
 * is marked as shared between threads first.
 */
#define TORCHLEAN_MEMO_SLOTS 256
#define TORCHLEAN_MEMO_POSITIONS ((size_t)1 << 27)
/* The most object pairs one comparison of closures visits; past it the two count as different, so
 * `compute` runs again, which is correct and only costs time. */
#define TORCHLEAN_MEMO_COMPARE ((size_t)1 << 22)

typedef struct {
  lean_object *owner;
  lean_object *key;
  lean_object *compute;
  lean_object *value;
  uint64_t used;
  int scalar_owner;
} torchlean_memo_entry;

static torchlean_memo_entry torchlean_memo_table[TORCHLEAN_MEMO_SLOTS];
static atomic_flag torchlean_memo_lock = ATOMIC_FLAG_INIT;
static uint64_t torchlean_memo_clock;
static size_t torchlean_memo_positions;

static void torchlean_memo_acquire(void) {
  while (atomic_flag_test_and_set_explicit(&torchlean_memo_lock, memory_order_acquire)) {
  }
}

static void torchlean_memo_release(void) {
  atomic_flag_clear_explicit(&torchlean_memo_lock, memory_order_release);
}

static int torchlean_memo_same_key(b_lean_obj_arg a, b_lean_obj_arg b) {
  size_t n = lean_string_size(a);
  return n == lean_string_size(b) && memcmp(lean_string_cstr(a), lean_string_cstr(b), n) == 0;
}

/* Whether `object` is an array whose entries are all scalars, which equal words then identify. */
static int torchlean_memo_scalar_array(b_lean_obj_arg object) {
  if (lean_is_scalar(object) || !lean_is_array(object)) {
    return 0;
  }
  size_t n = lean_array_size(object);
  lean_object **data = lean_array_cptr(object);
  for (size_t i = 0; i < n; ++i) {
    if (!lean_is_scalar(data[i])) {
      return 0;
    }
  }
  return 1;
}

static int torchlean_memo_same_entries(b_lean_obj_arg a, b_lean_obj_arg b) {
  size_t n = lean_array_size(a);
  return n == lean_array_size(b) &&
         memcmp(lean_array_cptr(a), lean_array_cptr(b), n * sizeof(lean_object *)) == 0;
}

/*
 * Whether `a` and `b` are the same value of the runtime's object graph: the same object, the same
 * scalar, or objects of one kind whose contents are equal, compared pair by pair with an explicit
 * stack: constructors by tag, fields and scalar bytes; closures by code pointer, arity and fixed
 * arguments; arrays by entries; scalar arrays, strings and big numbers by contents. Thunks, tasks,
 * references, promises and external objects are the same value only as the same object. Past
 * `TORCHLEAN_MEMO_COMPARE` pairs, or when the stack cannot grow, the answer is "different". So an
 * answer "same" means compiled code given `a` or `b` reads the same representation.
 */
static int torchlean_memo_same_value(b_lean_obj_arg a, b_lean_obj_arg b) {
  size_t capacity = 64, top = 0, budget = TORCHLEAN_MEMO_COMPARE;
  lean_object **stack = (lean_object **)malloc(2 * capacity * sizeof(lean_object *));
  if (stack == NULL) {
    return 0;
  }
  int same = 1;
#define TORCHLEAN_MEMO_PUSH(x, y)                                                              \
  do {                                                                                         \
    if (top == capacity) {                                                                     \
      lean_object **grown =                                                                    \
          (lean_object **)realloc(stack, 4 * capacity * sizeof(lean_object *));                \
      if (grown == NULL) {                                                                     \
        same = 0;                                                                              \
        goto done;                                                                             \
      }                                                                                        \
      stack = grown;                                                                           \
      capacity *= 2;                                                                           \
    }                                                                                          \
    stack[2 * top] = (x);                                                                      \
    stack[2 * top + 1] = (y);                                                                  \
    ++top;                                                                                     \
  } while (0)
  TORCHLEAN_MEMO_PUSH((lean_object *)a, (lean_object *)b);
  while (top > 0) {
    --top;
    lean_object *x = stack[2 * top];
    lean_object *y = stack[2 * top + 1];
    if (x == y) {
      continue;
    }
    if (budget-- == 0 || lean_is_scalar(x) || lean_is_scalar(y) ||
        lean_ptr_tag(x) != lean_ptr_tag(y)) {
      same = 0;
      goto done;
    }
    uint8_t tag = lean_ptr_tag(x);
    if (tag <= LeanMaxCtorTag) {
      unsigned fields = lean_ctor_num_objs(x);
      size_t size = lean_object_byte_size(x);
      if (fields != lean_ctor_num_objs(y) || size != lean_object_byte_size(y)) {
        same = 0;
        goto done;
      }
      uint8_t *scalars_x = lean_ctor_scalar_cptr(x);
      size_t scalars = size - (size_t)(scalars_x - (uint8_t *)x);
      if (memcmp(scalars_x, lean_ctor_scalar_cptr(y), scalars) != 0) {
        same = 0;
        goto done;
      }
      for (unsigned i = 0; i < fields; ++i) {
        TORCHLEAN_MEMO_PUSH(lean_ctor_get(x, i), lean_ctor_get(y, i));
      }
    } else if (tag == LeanClosure) {
      unsigned fixed = lean_closure_num_fixed(x);
      if (lean_closure_fun(x) != lean_closure_fun(y) ||
          lean_closure_arity(x) != lean_closure_arity(y) || fixed != lean_closure_num_fixed(y)) {
        same = 0;
        goto done;
      }
      for (unsigned i = 0; i < fixed; ++i) {
        TORCHLEAN_MEMO_PUSH(lean_closure_get(x, i), lean_closure_get(y, i));
      }
    } else if (tag == LeanArray) {
      size_t n = lean_array_size(x);
      if (n != lean_array_size(y)) {
        same = 0;
        goto done;
      }
      for (size_t i = 0; i < n; ++i) {
        TORCHLEAN_MEMO_PUSH(lean_array_get_core(x, i), lean_array_get_core(y, i));
      }
    } else if (tag == LeanScalarArray) {
      size_t n = lean_sarray_size(x);
      unsigned width = lean_sarray_elem_size(x);
      if (width != lean_sarray_elem_size(y) || n != lean_sarray_size(y) ||
          memcmp(lean_sarray_cptr(x), lean_sarray_cptr(y), n * width) != 0) {
        same = 0;
        goto done;
      }
    } else if (tag == LeanString) {
      size_t n = lean_string_size(x);
      if (n != lean_string_size(y) || memcmp(lean_string_cstr(x), lean_string_cstr(y), n) != 0) {
        same = 0;
        goto done;
      }
    } else if (tag == LeanMPZ) {
      if (!lean_int_big_eq(x, y)) {
        same = 0;
        goto done;
      }
    } else {
      same = 0;
      goto done;
    }
  }
done:
#undef TORCHLEAN_MEMO_PUSH
  free(stack);
  return same;
}

static void torchlean_memo_keep(lean_object *object) {
  if (!lean_is_scalar(object)) {
    lean_mark_mt(object);
  }
  lean_inc(object);
}

/* Take a reference to the closure and the array of every entry that the lookup may return: an
 * equal key, and the same owner or, for an owner of scalars, an equal one. The caller compares the
 * closures outside the lock and gives the references back. */
static size_t torchlean_memo_candidates(b_lean_obj_arg owner, b_lean_obj_arg key, int scalar_owner,
                                        torchlean_memo_entry *out) {
  size_t count = 0;
  torchlean_memo_acquire();
  for (size_t i = 0; i < TORCHLEAN_MEMO_SLOTS; ++i) {
    torchlean_memo_entry *entry = &torchlean_memo_table[i];
    if (entry->value == NULL || !torchlean_memo_same_key(entry->key, key)) {
      continue;
    }
    if (entry->owner == owner ||
        (scalar_owner && entry->scalar_owner && torchlean_memo_same_entries(entry->owner, owner))) {
      lean_inc(entry->compute);
      lean_inc(entry->value);
      out[count] = *entry;
      entry->used = ++torchlean_memo_clock;
      ++count;
    }
  }
  torchlean_memo_release();
  return count;
}

LEAN_EXPORT lean_obj_res torchlean_positions_memo(b_lean_obj_arg owner, b_lean_obj_arg key,
                                                  lean_obj_arg compute) {
  lean_object *found = NULL;
  int scalar_owner = torchlean_memo_scalar_array(owner);
  torchlean_memo_entry candidates[TORCHLEAN_MEMO_SLOTS];
  /* The references were taken under the lock, atomically, since kept objects are marked shared; a
     dropped entry's references go only after the lock. */
  size_t count = torchlean_memo_candidates(owner, key, scalar_owner, candidates);
  for (size_t i = 0; i < count; ++i) {
    if (found == NULL && torchlean_memo_same_value(candidates[i].compute, compute)) {
      found = candidates[i].value;
    } else {
      lean_dec(candidates[i].value);
    }
    lean_dec(candidates[i].compute);
  }
  if (found != NULL) {
    lean_dec(compute);
    return found;
  }
  torchlean_memo_keep(compute);
  lean_object *value = lean_apply_1(compute, lean_box(0));
  size_t positions = lean_is_scalar(value) ? 0 : lean_array_size(value);
  if (positions > TORCHLEAN_MEMO_POSITIONS) {
    lean_dec(compute);
    return value;
  }
  torchlean_memo_keep(owner);
  torchlean_memo_keep(key);
  torchlean_memo_keep(value);
  torchlean_memo_entry dropped[TORCHLEAN_MEMO_SLOTS];
  size_t drops = 0;
  torchlean_memo_acquire();
  torchlean_memo_positions += positions;
  size_t slot = TORCHLEAN_MEMO_SLOTS;
  for (;;) {
    size_t oldest = TORCHLEAN_MEMO_SLOTS;
    size_t live = 0;
    slot = TORCHLEAN_MEMO_SLOTS;
    for (size_t i = 0; i < TORCHLEAN_MEMO_SLOTS; ++i) {
      torchlean_memo_entry *entry = &torchlean_memo_table[i];
      if (entry->value == NULL) {
        if (slot == TORCHLEAN_MEMO_SLOTS) {
          slot = i;
        }
        continue;
      }
      ++live;
      if (oldest == TORCHLEAN_MEMO_SLOTS || entry->used < torchlean_memo_table[oldest].used) {
        oldest = i;
      }
    }
    int full = slot == TORCHLEAN_MEMO_SLOTS;
    int over = torchlean_memo_positions > TORCHLEAN_MEMO_POSITIONS && live > 0;
    if (!full && !over) {
      break;
    }
    torchlean_memo_entry *gone = &torchlean_memo_table[oldest];
    torchlean_memo_positions -= lean_array_size(gone->value);
    dropped[drops++] = *gone;
    gone->value = NULL;
    gone->owner = NULL;
    gone->key = NULL;
    gone->compute = NULL;
  }
  torchlean_memo_entry *entry = &torchlean_memo_table[slot];
  entry->owner = owner;
  entry->key = key;
  entry->compute = compute;
  entry->value = value;
  entry->used = ++torchlean_memo_clock;
  entry->scalar_owner = scalar_owner;
  torchlean_memo_release();
  for (size_t i = 0; i < drops; ++i) {
    lean_dec(dropped[i].owner);
    lean_dec(dropped[i].key);
    lean_dec(dropped[i].compute);
    lean_dec(dropped[i].value);
  }
  return value;
}

LEAN_EXPORT TORCHLEAN_WEAK lean_obj_res
lp_TorchLean_TorchLean_Shape_Positions_memo___boxed(lean_obj_arg type, lean_obj_arg owner,
                                                    lean_obj_arg key, lean_obj_arg compute) {
  (void)type;
  lean_object *result = torchlean_positions_memo(owner, key, compute);
  lean_dec(key);
  lean_dec(owner);
  return result;
}

#undef TORCHLEAN_WEAK
