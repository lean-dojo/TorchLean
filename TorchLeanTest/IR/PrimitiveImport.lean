/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Loaded
public import TorchLean.Verify.Capture
public import TorchLeanTest.IR.TupleImport

/-!
# Random bits, batched loops, integer division, MX scales, reductions, windowed selections,
platforms, scatters, backward operators, and sizes and numbers read from data

Twelve recorded capture documents, each holding its arguments and the framework's outputs as bit
patterns. The first seven are captured by `torchlean`'s JAX import under JAX 0.11.1 with 64-bit
types on, on the CPU:

* `random.json`: from the `uint32[4]` key `k = [1, 2, 2^32 - 1, 2^32 - 1]`, a typed threefry key
  `jax.random.key(3)` and a binary32 matrix `x` of shape `[2, 3]`, the new key and the bits of
  `lax.rng_bit_generator(k, (2, 3))`, the `uint8` bits of `lax.rng_bit_generator` of that new key
  under `RNG_THREE_FRY` at shape `[5]`, `x + jax.random.uniform(key, (2, 3))` and the two keys of
  `jax.random.split(key)`, each key as two 32-bit words;
* `while_batched.json`: `jax.vmap` over the rows `r` of `x` of a `lax.while_loop` that doubles `r`
  and counts from `r[1]` by ones while the count is below `10 * r[0]`, whose test `jax.vmap`
  batches;
* `integer_division.json`: `lax.div` and `lax.rem` at int8, int32, int64, uint8, uint32 and uint64
  of dividends and divisors that include zero divisors and the least signed value by `-1`, then
  `jnp.gcd`, `jnp.lcm` and a `lax.composite` of `lax.rem` of int32 vectors whose lanes stop at
  different iterations, with `lcm(0, 0)` among them;
* `scales.json`: the `float8_e8m0fnu` encodings of binary32 values at the edges of that format
  (ties, zeros, negative values, subnormals, the largest values, infinities and a NaN) converted
  from binary32, bfloat16 and binary16, each of its 256 encodings converted to those three formats,
  and a `lax.scaled_dot` of two binary32 matrices of 64 columns under `float8_e8m0fnu` scales of one
  entry per 32 columns, whose sums are exact;
* `reductions.json`: `lax.reduce` of a binary32 tensor `a` of shape `[2, 3, 4]` and its index along
  the last axis to a maximum and its first index, of a body `p * 0.5 + q` that is not associative,
  of sums from the init `5`, which is not their identity, and of the sums of an int32 tensor `n`;
  a `lax.reduce_window` of the first body over the pairs of `a` and `n` in binary32 in padded,
  base-dilated and window-dilated windows; and one of the sums and products of a `complex64` tensor
  over windows of two rows;
* `select_and_scatter.json`: three `select_and_scatter` equations, bound directly, as JAX binds the
  primitive only in a lowering: `ge` and an addition from `+0` over padded binary64 windows that
  overlap on both axes; the larger magnitude of the int32 vector `[3, -5, 1, 4, -2]`, scattering
  `acc * 2 + v` of the source `[1, 2, 3, 4, 5]` from `1`, over windows of three entries with one
  padding entry on each side; and `lt` and the maximum from `-inf` over binary32 windows strided
  past their extent;
* `platform.json`: two `lax.platform_dependent` selections on a binary32 matrix `x`, one of `x * 2`
  on the CPU and `x + 1` on CUDA, and one of `-x` on a TPU, `x - 1` on CUDA and `x * 4` by default,
  then `x * 2`, `x + 1`, `x * 4` and `x - 1`.

The other five are captured with `torch.export` by `torchlean`'s PyTorch import under PyTorch 2.13:

* `scatter.json`: `torch.scatter_add` of a constant index of a repeated target and of a runtime
  index `k` into sources larger than the index, and `torch.scatter` of a constant index into a
  larger source and of one whose targets repeat;
* `backward.json`: ATen's backward operators `convolution_backward` (its three results),
  `native_layer_norm_backward` with a weight and a bias, `native_group_norm_backward`,
  `embedding_dense_backward`, `max_pool2d_with_indices_backward`, `avg_pool2d_backward` and
  `_adaptive_avg_pool2d_backward`, then the means and reciprocal standard deviations of
  `native_layer_norm`, then `sigmoid_backward` and `tanh_backward` of the results of `sigmoid` and
  `tanh` at zero, calls with one result, at values whose sums, products and roots are exact, so
  that ATen's results are exactly the derivative;
* `nonzero.json`: `torch.nonzero` of the entries of a binary32 matrix `x` of shape `[2, 2]` above
  one half, and `x` times the maximum of a vector `y` read by `.item()` plus one;
* `item.json`: the first `k` rows of a binary32 matrix of three rows, doubled, and its sum times
  `k`, for the integer `k` of a tensor `n` read by `.item()`, with `torch._check` bounds
  `1 ≤ k ≤ 3` and `k % 2 == 1`;
* `item_arithmetic.json`: a binary32 vector `x` times `k & 3`, `k | 3`, `1 / k` and `k * 3 < 0`,
  for the integer `k` of a tensor `n` read by `.item()`, times the number of a vector `y` read by
  `.item()`, and times `j < 2^53 + 4`, for the integer `j` of a tensor `m` read by `.item()`.

The last three also hold `other_arguments`: further arguments, each with the eager outputs at them
or the message that torch.export's program fails with there. In `item_arithmetic.json` an argument
at which int64 or binary64 does not hold Python's numbers has both the eager outputs and the message
that Lean's run fails with.

The importers translate these operations into TorchLean's typed IR as follows.

* A random primitive becomes the integer arithmetic that JAX and XLA lower it to.
* A batched loop becomes the loop with a single test that JAX lowers it to.
* Integer division follows XLA's CPU and GPU code at the divisors where StableHLO leaves the result
  implementation-defined.
* A `float8_e8m0fnu` value is kept as its 8-bit encoding, and conversions are integer arithmetic
  on binary32 bit patterns.
* A reduction whose body is not a single monoid operation starting from its identity folds the body
  from the init over each slice or window in row-major order, one of the schedules StableHLO
  allows.
* A `select_and_scatter` folds its `select` body over each window's operand entries in row-major
  order, and folds its `scatter` body from the init over the source values of the windows that
  select an entry, in row-major window order.
* A scatter whose index repeats a target, or is computed at run time, becomes `Op.scatter`, which
  applies the updates to a target in row-major order.
* A backward operator becomes the pullback of its forward operator given by PyTorch's autograd
  formulas, as pullback steps of the forward operator's IR steps.
* A `platform_index` whose devices select different branches becomes a platform step, which reads
  the device the program runs on, and its `cond` becomes a flow.
* A number read by `.item()` becomes a detached tensor with no axes, with Python's arithmetic on it:
  `&` and `|` are bitwise, and a division by zero is an assertion step with Python's message. An
  integer result outside int64, or an integer that binary64 cannot represent exactly in a true
  division of integers or a comparison with a float, becomes an assertion step that fails, since
  int64 or binary64 would not compute Python's value.
* A size that depends on data, such as the count of `torch.nonzero` or a `.item()` used to slice,
  becomes the index of a `cond` whose branch `j` is the rest of the program at the `j`-th value of
  the size's range. The runtime assertions that torch.export keeps become assertion steps.

The test checks:

* Lean's reference execution of each artifact reproduces the framework's outputs bit for bit.
* The new key of `lax.rng_bit_generator`'s default algorithm, philox, keeps the key's first two
  words and adds the two vectors of four words drawn to the counter, its last two, modulo `2^64`:
  `[1, 2, 1, 0]`.
* The batched loop is a flow artifact: its trip count is decided when it runs.
* The int8 quotients of `[7, -7, 0, -128, -128, 127, 5, -9]` by `[0, 0, 0, -1, 0, -1, 3, 4]` are
  `[-1, -1, -1, -128, -1, -127, 1, -2]` and their remainders `[7, -7, 0, 0, -128, 0, 2, -1]`: a
  quotient by zero is all ones and its remainder the dividend.
* The binary32 values become the `float8_e8m0fnu` encodings
  `[255, 255, 255, 127, 128, 127, 128, 129, 128, 127, 0, 0, 0, 1, 254, 255, 254, 255, 255, 255]`:
  1.5 rounds up to 2 (128) and 3 to 4 (129), a value below `2^-127` is `2^-127` (0), and a zero, a
  negative value, an infinity, a NaN and `1.5 * 2^127` are its NaN (255).
* The maximum of each row of `a` is at the indices `[3, 2, 3, 1, 3, 0]`.
* The int32 `select_and_scatter` gives `[1, 19, 1, 17, 1]`: `-5` is selected by three windows,
  which scatter in row-major order, `((1 * 2 + 1) * 2 + 2) * 2 + 3 = 19`.
* The repeated target of `torch.scatter` takes the update it has last in row-major order.
* The program of `platform.json` loaded for the CPU selects `x * 2` and the default `x * 4`, and
  loaded for a CUDA device `x + 1` and `x - 1`. For a reference recorded on a TPU its types check
  and it does not run, as Lean has no TPU device to select `-x`.
* The backward operators of `backward.json` are pullback steps, the layer norm's means are
  `[0, 1]` and its reciprocal standard deviations `[1, 0.5]`, and the derivatives of `sigmoid` and
  `tanh` at zero along `[1, -2, 0.5]` are `[0.25, -0.5, 0.125]` and `[1, -2, 0.5]`.
* At each of the other arguments of `nonzero.json`, `item.json` and `item_arithmetic.json`, Lean's
  reference execution reproduces the eager outputs bit for bit or fails with the assertion's
  message; the coordinates are `[[0, 1], [1, 0]]`, none for a zero matrix and all four for a matrix
  of ones, `k = 2` and `k = 5` fail, and `1 / k` at `k = 0` fails with Python's `division by zero`,
  where `x * (k & 3)` and `x * (k | 3)` at `k = 6` are `2` and `7`. The run fails at `k = 2^62`,
  where `k * 3` is outside int64, at `k = 2^53 + 1`, which binary64 does not hold, in `1 / k`, and
  at `j = 2^53 + 3` in `j < 2^53 + 4`, which Python computes exactly.
* The number read from `y` is a detach step, as the Python number has no gradient edge to `y`.
-/

@[expose] public section

namespace TorchLeanTest.IR.PrimitiveImport
open TorchLean

open Lean

/-- The recorded JAX capture of random bits and keys. -/
def randomPath : System.FilePath := "TorchLeanTest/IR/random.json"

/-- The recorded JAX capture of a loop with a batched test. -/
def whileBatchedPath : System.FilePath := "TorchLeanTest/IR/while_batched.json"

/-- The recorded JAX capture of integer quotients and remainders. -/
def integerDivisionPath : System.FilePath := "TorchLeanTest/IR/integer_division.json"

/-- The recorded JAX capture of `float8_e8m0fnu` conversions and a scaled product. -/
def scalesPath : System.FilePath := "TorchLeanTest/IR/scales.json"

/-- The recorded JAX capture of reductions by general bodies. -/
def reductionsPath : System.FilePath := "TorchLeanTest/IR/reductions.json"

/-- The recorded JAX capture of `select_and_scatter` equations. -/
def selectAndScatterPath : System.FilePath := "TorchLeanTest/IR/select_and_scatter.json"

/-- The recorded JAX capture of selections by platform. -/
def platformPath : System.FilePath := "TorchLeanTest/IR/platform.json"

/-- The recorded `torch.export` capture of scatters of repeated targets and larger sources. -/
def scatterPath : System.FilePath := "TorchLeanTest/IR/scatter.json"

/-- The recorded `torch.export` capture of ATen's backward operators. -/
def backwardPath : System.FilePath := "TorchLeanTest/IR/backward.json"

/-- The recorded `torch.export` capture of `torch.nonzero` and a number read by `.item()`. -/
def nonzeroPath : System.FilePath := "TorchLeanTest/IR/nonzero.json"

/-- The recorded `torch.export` capture of a size read by `.item()` under `torch._check` bounds. -/
def itemPath : System.FilePath := "TorchLeanTest/IR/item.json"

/-- The recorded `torch.export` capture of Python's arithmetic on numbers read by `.item()`. -/
def run.itemArithmeticPath : System.FilePath := "TorchLeanTest/IR/item_arithmetic.json"

/-- Check that Lean's reference execution of the artifact of the capture document `document`, read
from `path`, on its arguments reproduces the framework's outputs bit for bit, and return the
outputs' bit patterns. Both the results of `Capture.check` and the outputs its report serializes
(`TupleImport.check`) are compared. -/
def checkDocument (path : System.FilePath) (document : Json) : IO (Array (Array Nat)) := do
  let report := Capture.check document #["types", "execute", "compare"] (bitwise := true)
  unless report.getObjValAs? Bool "ok" == .ok true do
    throw <| IO.userError s!"{path}: the checks failed: {report.compress}"
  let lean ← IO.ofExcept (TupleImport.wordsOf report "outputs")
  let reference ← IO.ofExcept (TupleImport.wordsOf document "reference_outputs")
  unless lean == reference do
    throw <| IO.userError s!"{path}: Lean's outputs {lean} are not the capture's {reference}"
  pure lean

/-- Load the capture document at `path`, check that Lean's reference execution of its artifact on
its arguments reproduces the framework's outputs bit for bit, and return the document and the
outputs' bit patterns. -/
def check (path : System.FilePath) : IO (Json × Array (Array Nat)) := do
  let document ← Json.readFile path
  pure (document, ← checkDocument path document)

/-- Check the capture document at `path` on its arguments and on each of its `other_arguments`:
Lean's reference execution reproduces an entry's `reference_outputs` bit for bit, or fails with a
message that ends with the entry's `message`. Return the outputs' bit patterns on the arguments and
on each entry that does not fail. -/
def checkOthers (path : System.FilePath) : IO (Array (Array (Array Nat))) := do
  let (document, words) ← check path
  let others ← IO.ofExcept (document.getObjValAs? (Array Json) "other_arguments")
  let mut outputs := #[words]
  for other in others do
    let atOther := (document.setObjVal! "arguments" (other.getObjValD "arguments")).setObjVal!
      "reference_outputs" (other.getObjValD "reference_outputs")
    match other.getObjValAs? String "message" with
    | .ok message =>
        let report := Capture.check atOther #["execute"]
        let failure :=
          (report.getObjValD "checks").getArrVal? 0 >>= (·.getObjValAs? String "message")
        unless report.getObjValAs? Bool "ok" == .ok false &&
            failure.toOption.map (·.endsWith message) == some true do
          throw <| IO.userError s!"{path}: the run does not fail with {message}: {report.compress}"
    | .error _ => outputs := outputs.push (← checkDocument path atOther)
  pure outputs

/-- Check the twelve capture documents, philox's new key, that the batched loop is a flow, the int8
quotients and remainders, the `float8_e8m0fnu` encodings of the binary32 values, the indices of the
maxima, the order of the windows of `select_and_scatter`, the branches each device selects, that the
platform program recorded on a TPU does not run, the repeated targets of `torch.scatter`, that the
backward operators are pullback steps, the layer norm's statistics, the coordinates and the failures
at the other arguments of the sizes and numbers read from data, the bitwise `&` and `|`, and the
detached number. -/
def run : IO Unit := do
  let (_, random) ← check randomPath
  unless random[0]? == some #[1, 2, 1, 0] do
    throw <| IO.userError s!"{randomPath}: philox's new key is {random[0]?}, not [1, 2, 1, 0]"
  let (document, _) ← check whileBatchedPath
  match IR.loadFlow document with
  | .ok (.block _, _) => throw <| IO.userError s!"{whileBatchedPath}: the loop is not a flow"
  | .ok _ => pure ()
  | .error message => throw <| IO.userError s!"{whileBatchedPath}: {message}"
  let (_, divided) ← check integerDivisionPath
  unless divided.extract 0 2 ==
      #[#[255, 255, 255, 128, 255, 129, 1, 254], #[7, 249, 0, 0, 128, 0, 2, 255]] do
    throw <| IO.userError s!"{integerDivisionPath}: the int8 results are {divided.extract 0 2}"
  let (_, scaled) ← check scalesPath
  unless scaled[0]? ==
      some #[255, 255, 255, 127, 128, 127, 128, 129, 128, 127, 0, 0, 0, 1, 254, 255, 254, 255, 255,
        255] do
    throw <| IO.userError s!"{scalesPath}: the words of the binary32 values are {scaled[0]?}"
  let (_, reduced) ← check reductionsPath
  unless reduced[1]? == some #[3, 2, 3, 1, 3, 0] do
    throw <| IO.userError s!"{reductionsPath}: the indices of the maxima are {reduced[1]?}"
  let (_, selected) ← check selectAndScatterPath
  unless selected[1]? == some #[1, 19, 1, 17, 1] do
    throw <| IO.userError s!"{selectAndScatterPath}: the int32 result is {selected[1]?}"
  let (document, onCpu) ← check platformPath
  unless #[onCpu[0]?, onCpu[1]?] == #[onCpu[2]?, onCpu[4]?] do
    throw <| IO.userError s!"{platformPath}: the CPU selects {onCpu.extract 0 2}"
  let (flow, fuel) ← IO.ofExcept (IR.loadFlow document .cuda)
  let arguments ← IO.ofExcept (IR.loadArguments .reference document)
  let (outputs, _) ← IO.ofExcept
    ((flow.eval (IR.Flow.programs .reference) fuel arguments.toList).run {})
  let onCuda ← IO.ofExcept (outputs.toArray.mapM fun v => (·.2.2) <$> IR.Program.Value.words v)
  unless #[onCuda[0]?, onCuda[1]?] == #[onCpu[3]?, onCpu[5]?] do
    throw <| IO.userError s!"{platformPath}: a CUDA device selects {onCuda.extract 0 2}"
  let onTpu := Capture.check (document.setObjVal! "reference_platform" "tpu") #["types", "execute"]
  let statuses := ((onTpu.getObjValD "checks").getArr?.toOption.getD #[]).map
    (·.getObjValAs? String "status" |>.toOption)
  unless statuses == #[some "checked", some "failed"] do
    throw <| IO.userError s!"{platformPath}: recorded on a TPU, the checks are {onTpu.compress}"
  let (document, scattered) ← check scatterPath
  let updates ← IO.ofExcept (TupleImport.wordsOf document "arguments")
  let repeated := scattered[2]?.map fun words => #[words[0]?, words[5]?]
  unless repeated == some #[updates[1]?.bind (·[1]?), updates[1]?.bind (·[4]?)] do
    throw <| IO.userError s!"{scatterPath}: the repeated targets hold {repeated}"
  let (document, derived) ← check backwardPath
  let steps := (document.getObjValD "artifact").getObjValD "nodes" |>.getArr? |>.toOption
  let pulled := (steps.getD #[]).filter fun step => (step.getObjVal? "pullback").isOk
  let tags := pulled.filterMap fun step =>
    (((step.getObjValD "pullback").getObjValD "record").getObjValAs? String "tag").toOption
  unless 9 ≤ pulled.size && tags.contains "sigmoid" && tags.contains "tanh" do
    throw <| IO.userError s!"{backwardPath}: {pulled.size} pullback steps, of {tags}"
  unless derived.extract 11 15 == #[#[0, 0x3f800000], #[0x3f800000, 0x3f000000],
      #[0x3e800000, 0xbf000000, 0x3e000000], #[0x3f800000, 0xc0000000, 0x3f000000]] do
    throw <| IO.userError <| s!"{backwardPath}: the layer norm's statistics and the " ++
      s!"derivatives of sigmoid and tanh are {derived.extract 11 15}"
  let counted ← checkOthers nonzeroPath
  unless counted.map (·[0]?) == #[some #[0, 1, 1, 0], some #[], some #[0, 0, 0, 1, 1, 0, 1, 1]] do
    throw <| IO.userError s!"{nonzeroPath}: the coordinates are {counted.map (·[0]?)}"
  let sized ← checkOthers itemPath
  unless sized.size == 2 do
    throw <| IO.userError s!"{itemPath}: {sized.size} of the four arguments run"
  let numbered ← checkOthers run.itemArithmeticPath
  unless numbered.size == 1 && numbered[0]!.extract 0 2 == #[#[0x40000000], #[0x40e00000]] do
    throw <| IO.userError s!"{run.itemArithmeticPath}: the runs give {numbered}"
  let document ← Json.readFile run.itemArithmeticPath
  let steps := (document.getObjValD "artifact").getObjValD "nodes" |>.getArr? |>.toOption
  let detached := (steps.getD #[]).filter fun step =>
    ((step.getObjValD "op").getObjValD "record").getObjValAs? String "tag" == .ok "detach"
  unless detached.size == 1 do
    throw <| IO.userError s!"{run.itemArithmeticPath}: {detached.size} detach steps"

end TorchLeanTest.IR.PrimitiveImport
