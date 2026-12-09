#include <lean/lean.h>

#include <stdint.h>
#include <stdlib.h>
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

#undef TORCHLEAN_WEAK
