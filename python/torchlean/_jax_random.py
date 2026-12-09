"""The importer's random number generation: the key primitives of ``jax.random`` and XLA's
``RngBitGenerator`` (``lax.rng_bit_generator``).

``RandomImport`` is the part of ``torchlean.jaxpr``'s builder that imports them. A key array
(``jax.random.key``, of element type ``key<impl>``) is held as its base array, the uint32 words of
each key along appended axes (``jax.random.key_data``, ``core.physical_aval``), as JAX lowers it.
Each primitive on keys is the function JAX lowers it to, traced on those words and imported in its
place, its equations counted as the one primitive (``_Builder.lowered``):

- ``random_seed``, ``random_split``, ``random_fold_in`` and ``random_bits``: the seed, split,
  fold_in and random_bits functions of the key's implementation (``PRNGImpl``), mapped over the
  axes of the key array, as the lowering rules of ``jax/_src/random/prng.py`` in JAX 0.11.1 write
  them; ``random_gamma``: the function its lowering rule lowers (``_gamma_impl``), on the keys;
- ``random_wrap``, ``random_unwrap``, ``random_clone``, ``to_edtype`` and ``from_edtype``: the
  words themselves, as JAX lowers them;
- the hashes ``threefry2x32``, ``philox4x32``, ``philox2x32`` and ``threefry4x32``: the functions
  their lowering rules lower (``mlir.lower_fun``), unrolled, as on CPU;
- ``iota_2x32_shape``: its value, the high and low words of the row-major index;
- ``rng_bit_generator``: ``rng_bits``, XLA's algorithm on the same hashes;
- any other primitive on keys (a slice, a reshape, a gather, a selection of keys): the primitive
  on the words, mapped over the key's axes (``jax.vmap``), a key being one element of its array,
  as the lowering rules of those primitives append the key's axes.

The importer's errors and helpers are read from ``torchlean.jaxpr`` when a primitive is imported,
since that module imports this one.
"""

from __future__ import annotations

import functools
import math
from typing import Any, Callable

import jax
import numpy as np

# The hash primitives of jax.random's implementations: each is imported as the function its
# lowering rule lowers, named by its module and function in jax._src.random (threefry2x32
# unrolled, as its CPU rule unrolls it).
_HASHES = {"threefry2x32": ("threefry2x32", "_threefry2x32_lowering"),
           "philox4x32": ("philox4x32", "_philox4x32_lowering"),
           "philox2x32": ("philox2x32", "_philox2x32_lowering"),
           "threefry4x32": ("threefry4x32", "_threefry4x32_lowering")}
# The primitives that convert between keys (or values of another extended element type) and their
# words, which they leave unchanged.
_RENAMES = ("random_wrap", "random_unwrap", "random_clone", "to_edtype", "from_edtype")
# The primitives that this module imports, besides any primitive on keys.
PRIMITIVES = ("random_seed", "random_split", "random_fold_in", "random_bits", "random_gamma",
              "iota_2x32_shape", "rng_bit_generator", *_RENAMES, *_HASHES)


def keyed(aval: Any) -> bool:
    """Whether ``aval``, or an array, holds keys: its element type is an extended one."""
    dtype = getattr(aval, "dtype", None)
    return dtype is not None and jax.dtypes.issubdtype(dtype, jax.dtypes.extended)


def words(value: Any) -> Any:
    """The base array of a key array, or the aval of the base array of a key aval; ``value``
    itself otherwise."""
    if not keyed(value):
        return value
    if isinstance(value, jax.Array):
        return jax.random.key_data(value)
    from jax._src import core
    return core.physical_aval(value)


def _hash(name: str) -> Callable[..., Any]:
    """The function of the hash ``name``. If the installed JAX lacks it, this raises
    NotImplementedError naming JAX's version, which the importers report under the name of the
    operation that uses the hash."""
    import importlib
    module, function = _HASHES[name]
    try:
        found = getattr(importlib.import_module(f"jax._src.random.{module}"), function)
    except (ImportError, AttributeError) as error:
        raise NotImplementedError(f"JAX {jax.__version__} has no jax._src.random.{module}."
                                  f"{function}, which the import reads (it is checked with JAX "
                                  "0.12.1)") from error
    return functools.partial(found, use_rolled_loops=False) if name == "threefry2x32" else found


def _low(x: Any) -> Any:
    return jax.lax.convert_element_type(x, np.uint32)


def _high(x: Any) -> Any:
    return _low(jax.lax.shift_right_logical(x, np.uint64(32)))


def _wide(x: Any) -> Any:
    return jax.lax.convert_element_type(x, np.uint64)


def _joined(low: Any, high: Any) -> Any:
    return _wide(low) | jax.lax.shift_left(_wide(high), np.uint64(32))


def _split_axis(shape: tuple[int, ...]) -> int | None:
    """The axis along which threefry draws pairs: the first of even length above 1, else the
    first of length above 1."""
    for axis, n in enumerate(shape):
        if n > 1 and n % 2 == 0:
            return axis
    for axis, n in enumerate(shape):
        if n > 1:
            return axis
    return None


def _threefry(state: list[Any], shape: tuple[int, ...], width: int) -> tuple[list[Any], Any]:
    """XLA's threefry generator: the key is the low and high words of the first state word, and the
    counter the second, which draws its pairs of words ``threefry2x32(key, counter + j)``."""
    import jax.numpy as jnp
    hash2x32 = _hash("threefry2x32")
    k0, k1, counter = _low(state[0]), _high(state[0]), state[1]

    def drawn(counts: Any) -> tuple[Any, Any]:
        return hash2x32(k0, k1, _low(counts), _high(counts))

    n = math.prod(shape)
    if width == 64:
        a, b = drawn(counter + jax.lax.iota(np.uint64, n).reshape(shape))
        return [counter + np.uint64(n)], _joined(a, b)
    axis = _split_axis(shape)
    if axis is None:
        # At most one entry: the first word of one pair, drawn when there is an entry.
        a, _ = drawn(counter)
        words, used = jnp.reshape(a[None][:n], shape), n
    else:
        # The pairs over the shape halved along the axis, rounded up, interleaved along it.
        half = (*shape[:axis], (shape[axis] + 1) // 2, *shape[axis + 1:])
        used = math.prod(half)
        a, b = drawn(counter + jax.lax.iota(np.uint64, used).reshape(half))
        joined = jnp.stack([a, b], axis=axis + 1).reshape(
            *shape[:axis], 2 * half[axis], *shape[axis + 1:])
        words = joined[tuple(slice(0, s) for s in shape)]
    return [counter + np.uint64(used)], jax.lax.convert_element_type(
        words, np.dtype(f"uint{width}"))


def _philox(state: list[Any], shape: tuple[int, ...], width: int) -> tuple[list[Any], Any]:
    """XLA's philox generator: the key is the low and high words of the first state word, and the
    128-bit counter is the second word, the low half, and the third, the high half, or the first
    in a state of two words; vector ``j`` is ``philox4x32(key, counter + j)``, its four words drawn
    in order (two 64-bit entries of two words each, low word first, at width 64). The new state
    adds the vectors drawn to the counter, which in a state of two words is the second word alone,
    modulo ``2^64``, and keeps the key."""
    import jax.numpy as jnp
    hash4x32 = _hash("philox4x32")
    k0, k1, low = _low(state[0]), _high(state[0]), state[1]
    high = state[2] if len(state) == 3 else state[0]
    n = math.prod(shape)
    vectors = (n * (2 if width == 64 else 1) + 3) // 4
    counts = low + jax.lax.iota(np.uint64, vectors)
    carried = high + _wide(counts < low)
    words = hash4x32(k0, k1, _low(counts), _high(counts), _low(carried), _high(carried))
    if width == 64:
        words = [_joined(words[0], words[1]), _joined(words[2], words[3])]
    drawn = jnp.stack(words, axis=1).reshape(-1)[:n].reshape(shape)
    counter = [low + np.uint64(vectors)]
    if len(state) == 3:
        counter.append(high + _wide(counter[0] < low))
    return counter, jax.lax.convert_element_type(drawn, np.dtype(f"uint{width}"))


def rng_bits(key: Any, *, shape: tuple[int, ...], dtype: Any, algorithm: Any) -> tuple[Any, Any]:
    """XLA's ``RngBitGenerator``: the new key and the bits of ``shape`` and the unsigned ``dtype``
    drawn from ``key``, uint32[4] or uint64[2], or uint32[6] or uint64[3] for philox, whose state
    is two or three 64-bit words (the uint32 words in pairs, low word first, as JAX's lowering
    bitcasts them). ``RNG_THREE_FRY`` is ``_threefry`` and ``RNG_PHILOX`` ``_philox``, XLA's
    expansion of each (``RngBitGeneratorExpander``), and ``RNG_DEFAULT`` is philox, the algorithm
    XLA's CPU and GPU compilers expand it to. A state of any other type or length raises
    ValueError, which the importers report under the name of the operation."""
    import jax.numpy as jnp

    key = jnp.asarray(key)
    words = key.dtype == np.uint32
    three_fry = int(algorithm) == int(jax.lax.RandomAlgorithm.RNG_THREE_FRY)
    size = key.shape[0] // 2 if words else key.shape[0]
    if (words and key.shape[0] % 2) or size not in ((2,) if three_fry else (2, 3)):
        raise ValueError(f"a {key.dtype}[{key.shape[0]}] state, which "
                         f"{jax.lax.RandomAlgorithm(int(algorithm)).name} does not take")
    state = ([_joined(key[i], key[i + 1]) for i in range(0, 2 * size, 2)] if words
             else [key[i] for i in range(size)])
    width = 8 * np.dtype(dtype).itemsize
    counter, bits = (_threefry if three_fry else _philox)(state, tuple(shape), width)
    if words:
        return jnp.stack([half for word in (state[0], *counter)
                          for half in (_low(word), _high(word))]), bits
    return jnp.stack([state[0], *counter]), bits


class RandomImport:
    """The random primitives and the primitives on keys of ``torchlean.jaxpr``'s builder."""

    def random(self, equation: Any, parents: list[int]) -> list[int]:
        from .jaxpr import Unsupported, _shape

        name, params = equation.primitive.name, equation.params
        if name in _RENAMES:
            return list(parents)
        if name == "iota_2x32_shape":
            counts = np.arange(math.prod(params["shape"]), dtype=np.uint64).reshape(
                params["shape"])
            return [self.constant(part.astype(np.uint32), var.aval) for part, var in
                    zip((counts >> np.uint64(32), counts), equation.outvars)]
        function, logical = self.lowering(equation)
        avals = [atom.aval if logical else words(atom.aval) for atom in equation.invars]
        outputs = self.lowered(name, function, avals, parents)
        if [self.shape(i) for i in outputs] != [_shape(var.aval) for var in equation.outvars]:
            raise Unsupported(f"{name}: its lowered function changes its result shapes")
        return outputs

    def lowering(self, equation: Any) -> tuple[Callable[..., Any], bool]:
        """The function that JAX lowers ``equation`` to, and whether it takes keys (otherwise it
        takes their words)."""
        from jax._src.random import prng
        from .jaxpr import Unsupported

        name, params = equation.primitive.name, equation.params
        avals = [atom.aval for atom in equation.invars]
        if name == "random_seed":
            return prng.iterated_vmap_unary(avals[0].ndim, params["impl"].seed), False
        if name == "random_split":
            impl = avals[0].dtype._impl
            return prng.iterated_vmap_unary(
                avals[0].ndim, lambda k: impl.split(k, params["shape"])), False
        if name == "random_fold_in":
            return prng.iterated_vmap_binary_bcast(avals[0].shape, avals[1].shape,
                                                   avals[0].dtype._impl.fold_in), False
        if name == "random_bits":
            impl = avals[0].dtype._impl
            return prng.iterated_vmap_unary(avals[0].ndim, lambda k: impl.random_bits(
                k, params["bit_width"], params["shape"])), False
        if name == "random_gamma":
            from jax._src.random import core as random_core
            return functools.partial(random_core._gamma_impl, use_vmap=True,
                                     log_space=params["log_space"]), True
        if name in _HASHES:
            return lambda *operands: tuple(_hash(name)(*operands)), False
        if name == "rng_bit_generator":
            return functools.partial(rng_bits, shape=tuple(params["shape"]),
                                     dtype=params["dtype"], algorithm=params["algorithm"]), False
        # Any other primitive on keys: the same primitive on their words, mapped over the key's
        # axes.
        operands = [keyed(aval) for aval in avals]
        if not all(keyed(var.aval) for var in equation.outvars):
            raise Unsupported(f"{name}: only results that are keys are imported from keys")
        ranks = {len(words(atom.aval).shape) - len(atom.aval.shape)
                 for atom in [*equation.invars, *equation.outvars] if keyed(atom.aval)}
        if len(ranks) != 1:
            raise Unsupported(f"{name}: keys of several shapes")

        def bound(*values: Any) -> Any:
            out = equation.primitive.bind(*values, **params)
            return tuple(out) if equation.primitive.multiple_results else (out,)

        mapped = bound
        for _ in range(ranks.pop()):
            mapped = jax.vmap(mapped, in_axes=[-1 if key else None for key in operands],
                              out_axes=-1)
        return mapped, False
