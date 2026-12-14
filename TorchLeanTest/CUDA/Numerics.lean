/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.LibTorch.Buffer
public import TorchLean.CUDA.LibTorch.Controls
public import TorchLean.CUDA.LibTorch.Kernels
public import TorchLeanTest.Harness.CUDA

/-!
# CUDA rounding and cross-entropy underflow

`Buffer.axpy` rounds `a + c * b` once because its generated kernel calls `fma`, and the
deterministic `Buffer.reduceSumAxis` folds along its axis in order because its generated kernel
sums each column from `+0` in one thread, row by row, in the input's format.

With `e` the spacing at one, `a = -(1 + 2e)` and `b = c = 1 + e` give `e * e` under one rounding
and `0` when `c * b` rounds first. With `p` the precision, `2^p`, 4095 ones and `-2^p` fold to `0`
in order, since each `2^p + 1` is a tie that rounds to `2^p`, while a reversed or regrouped fold,
or one in a wider format, keeps some of the ones; the same values reversed fold to `4095`. Both
sequences as the rows of a matrix check the row sums `reduceSumAxis b #[rows, cols] 1` that the
softmax, attention and batch-normalization kernels read, and `broadcastTo v #[rows] #[rows, cols]
#[1, 0]`, which spreads those sums back along the rows.

In each of the four native dtypes, `Buffer.reduceMaxByRow` gives the largest entry of each row,
NaNs ignored and `+0` above `-0` wherever the zeros stand, in one launch for a row of at most
1024 entries and one more for each further level of parts; `Buffer.extremumAxis` gives the IEEE
`maximum` and `minimum` of fibers along a middle axis of 3000 entries in two launches; and the
deterministic `Buffer.broadcastToBackward` folds each column in order, every sum rounded to the
dtype, in one launch.

Cross-entropy keeps a nonzero loss and target gradient when each non-target exponential
underflows but their combined mass is representable. The binary32 and binary64 cases check the
least subnormal exactly, since an absolute tolerance would admit zero.
-/

@[expose] public section

namespace TorchLeanTest
open TorchLean
namespace CUDA
namespace Numerics

open LibTorch

/-- Download the values of `buffer` and release the buffer. -/
def readAll (buffer : Buffer) : IO FloatArray := do
  let host ← Buffer.toFloatArrayIO buffer
  discard <| Buffer.releaseIO buffer
  pure host

/-- Download the one value of `buffer` and release the buffer. -/
def readOne (label : String) (buffer : Buffer) : IO Float := do
  let host ← readAll buffer
  unless host.size == 1 do
    throw <| IO.userError s!"{label}: native result has {host.size} values"
  pure host[0]!

/-- Check the fixtures in `dtype`, whose binary format `name` has `precision` significand bits. -/
def checkDType (dtype : DType) (name : String) (precision : Nat) : IO Unit := do
  let spacing := Float.scaleB 1.0 (1 - (precision : Int))
  let top := Float.scaleB 1.0 precision
  let a ← Buffer.ofFloatArrayIO (FloatArray.mk #[-(1.0 + 2.0 * spacing)]) dtype
  let b ← Buffer.ofFloatArrayIO (FloatArray.mk #[1.0 + spacing]) dtype
  let fused ← readOne s!"axpy {name}" (Buffer.axpy a b (1.0 + spacing))
  discard <| Buffer.releaseIO a
  discard <| Buffer.releaseIO b
  unless fused == spacing * spacing do
    throw <| IO.userError
      s!"numerics: Buffer.axpy rounds the {name} multiply-add twice"
  let values := (#[top] ++ Array.replicate 4095 1.0).push (-top)
  let data ← Buffer.ofFloatArrayIO (FloatArray.mk values) dtype
  let folded ← readOne s!"reduceSumAxis {name}" (Buffer.reduceSumAxis data #[values.size] 0)
  discard <| Buffer.releaseIO data
  unless folded == 0.0 do
    throw <| IO.userError s!"numerics: Buffer.reduceSumAxis does not fold {name} columns in order"
  let matrix ← Buffer.ofFloatArrayIO (FloatArray.mk (values ++ values.reverse)) dtype
  let sums ← readAll (Buffer.reduceSumAxis matrix #[2, values.size] 1)
  let column ← Buffer.ofFloatArrayIO (FloatArray.mk #[1, 2, 3]) dtype
  let spread ← readAll (Buffer.broadcastTo column #[3] #[3, 2] #[1, 0])
  let none ← readAll (Buffer.broadcastTo column #[3] #[3, 0] #[1, 0])
  let blank ← Buffer.ofFloatArrayIO (FloatArray.mk #[]) dtype
  let empty ← readAll (Buffer.reduceSumAxis blank #[2, 0] 1)
  for buffer in [matrix, column, blank] do
    discard <| Buffer.releaseIO buffer
  unless sums.data == #[0, 4095] do
    throw <| IO.userError s!"numerics: Buffer.reduceSumAxis does not fold {name} rows in order"
  unless spread.data == #[1, 1, 2, 2, 3, 3] do
    throw <| IO.userError s!"numerics: Buffer.broadcastTo does not spread a {name} vector by rows"
  unless empty.data.map Float.toBits == #[0, 0] && none.size == 0 do
    throw <| IO.userError s!"numerics: {name} rows of no columns do not sum to +0 or spread empty"

/-- A two-level cross-entropy normalizer retains the least subnormal at logits `[0, -gap, -gap]`
with target class `0`, in both the loss and its target-logit pullback. -/
def checkCrossEntropyUnderflow (dtype : DType) (gap least : Float) : IO Unit := do
  let logits ← Buffer.ofFloatArrayIO (FloatArray.mk #[0, -gap, -gap]) dtype
  let target ← Buffer.ofFloatArrayIO (FloatArray.mk #[1, 0, 0]) dtype
  let seed ← Buffer.ofFloatArrayIO (FloatArray.mk #[1]) dtype
  let loss ← readOne "cross-entropy underflow"
    (Buffer.crossEntropy logits target #[3] 0 false)
  let (dx, dt) := Buffer.crossEntropyBackward logits target seed #[3] 0 false
  let gradient ← Buffer.toFloatArrayIO dx
  for buffer in [logits, target, seed, dx, dt] do
    discard <| Buffer.releaseIO buffer
  unless loss == least do
    throw <| IO.userError "numerics: cross-entropy lost the combined subnormal tail"
  unless gradient.size == 3 && gradient[0]! == -least do
    throw <| IO.userError "numerics: cross-entropy lost the subnormal target gradient"

/-- ATen's sum of two values of `dtype`: in binary64 for binary64, else in binary32 rounded to the
dtype. -/
def plusIn (dtype : DType) (a b : Float) : Float :=
  if dtype == .float64 then a + b else dtype.round (a.toFloat32 + b.toFloat32).toFloat

/-- Whether `a` lies above `b` in the order of the values with `-0` below `+0`; NaN lies below
everything. -/
def above (a b : Float) : Bool :=
  !a.isNaN &&
    (b.isNaN || a > b || (a == b && a == 0 && b.toBits != a.toBits && b.toBits >>> 63 == 1))

/-- The largest entry of `row`, NaNs ignored and `+0` above `-0`, `-∞` for a row of NaNs. -/
def largest (row : Array Float) : Float :=
  row.foldl (fun m x => if above x m then x else m) (-1.0 / 0.0)

/-- `Buffer.reduceMaxByRow` on rows with NaNs, both zeros in either order and infinities, and on
rows of several parts and levels, against `largest`, with the launches of each call. -/
def checkRowMax (dtype : DType) (name : String) : IO Unit := do
  let nan := 0.0 / 0.0
  let inf := 1.0 / 0.0
  let rows : Array (Array Float) := #[#[1, nan, 3, -2], #[nan, nan, nan, nan],
    #[-0.0, 0, -0.0, -0.0], #[0, -0.0, -0.0, -0.0], #[-0.0, -0.0, -0.0, -0.0],
    #[-inf, nan, -inf, nan], #[inf, 1, nan, 2], #[-5, -3, -4, -6]]
  let value (i : Nat) : Float :=
    if i % 97 == 0 then nan else dtype.round (Float.ofNat ((i * 7919) % 10007) / 64 - 80)
  let wide (cols top : Nat) : Array Float := ((Array.range cols).map value).set! top 1000
  for (label, cols, data, launches) in
      [("fixtures", 4, rows, 1), ("parts", 3000, #[wide 3000 2999, wide 3000 0], 2),
       ("levels", 1048581, #[wide 1048581 1048580], 3)] do
    let input ← Buffer.ofFloatArrayIO ⟨data.flatten⟩ dtype
    discard <| Buffer.toFloatArrayIO (Buffer.reduceMaxByRow input data.size.toUInt32 cols.toUInt32)
    let (host, launched, _) ← Harness.CUDA.countOf fun _ =>
      Buffer.toFloatArrayIO (Buffer.reduceMaxByRow input data.size.toUInt32 cols.toUInt32)
    discard <| Buffer.releaseIO input
    let expected := data.map largest
    unless host.data.map Float.toBits == expected.map Float.toBits do
      throw <| IO.userError
        s!"numerics: {name} row maxima ({label}) are {host.toList}, not {expected.toList}"
    unless launched == launches do
      throw <| IO.userError
        s!"numerics: {name} row maxima ({label}) launched {launched} kernels, not {launches}"

/-- `Buffer.extremumAxis` along the middle axis of `[2, 3000, 3]`, three parts of each fiber and
two launches, against the IEEE 754-2019 `maximum` and `minimum` folded on the host: a NaN
propagates (compared as a NaN only), and at a zero the largest is `0` when the fiber holds one and
the smallest `-0`. One fiber holds a NaN, and the extrema of the others lie in different parts. -/
def checkAxisExtrema (dtype : DType) (name : String) : IO Unit := do
  let entry (o e c : Nat) : Float :=
    if o == 1 && c == 2 && e == 2500 then 0.0 / 0.0
    else if e == (o * 3 + c) * 997 % 3000 then 900
    else if e == (o * 3 + c) * 499 % 3000 then -900
    else if (e + c) % 5 == 0 then (if e % 2 == 0 then 0.0 else -0.0)
    else dtype.round (Float.ofNat ((e * 7919 + c * 31 + o) % 10007) / 16 - 300)
  let data : Array Float := (Array.range 18000).map fun i => entry (i / 9000) (i / 3 % 3000) (i % 3)
  let input ← Buffer.ofFloatArrayIO ⟨data⟩ dtype
  for largest in [true, false] do
    discard <| Buffer.toFloatArrayIO (Buffer.extremumAxis input 2 3000 3 largest)
    let (host, launched, _) ← Harness.CUDA.countOf fun _ =>
      Buffer.toFloatArrayIO (Buffer.extremumAxis input 2 3000 3 largest)
    let pick (m x : Float) : Float :=
      if m.isNaN || x.isNaN then 0.0 / 0.0
      else if largest then (if above x m then x else m) else (if above m x then x else m)
    let expected := (Array.range 6).map fun i =>
      (List.range 3000).foldl (fun m e => pick m (entry (i / 3) e (i % 3)))
        (if largest then -1.0 / 0.0 else 1.0 / 0.0)
    let same := (host.data.zip expected).all fun (a, b) =>
      a.toBits == b.toBits || (a.isNaN && b.isNaN)
    unless host.size == 6 && same && launched == 2 do
      throw <| IO.userError
        s!"numerics: {name} extrema along an axis (largest {largest}) are {host.toList} in \
          {launched} launches, not {expected.toList} in two"
  discard <| Buffer.releaseIO input

/-- The deterministic `Buffer.broadcastToBackward` of a `[600, 3]` gradient to `[3]` folds each
column from `+0` in row order with `plusIn`, in one launch: a large first entry absorbs the small
ones that follow it, which a regrouped fold or a wider format would keep. -/
def checkColumnSums (dtype : DType) (name : String) : IO Unit := do
  let entry (r c : Nat) : Float :=
    dtype.round (if r == 0 then 4096 * Float.ofNat (c + 1) else Float.ofNat ((r * 31 + c) % 7) / 4)
  let data : Array Float := (Array.range 1800).map fun i => entry (i / 3) (i % 3)
  let input ← Buffer.ofFloatArrayIO ⟨data⟩ dtype
  discard <| Buffer.toFloatArrayIO (Buffer.broadcastToBackward input #[3] #[600, 3] #[0, 1])
  let (host, launched, _) ← Harness.CUDA.countOf fun _ =>
    Buffer.toFloatArrayIO (Buffer.broadcastToBackward input #[3] #[600, 3] #[0, 1])
  discard <| Buffer.releaseIO input
  let expected := (Array.range 3).map fun c =>
    (List.range 600).foldl (fun acc r => plusIn dtype acc (entry r c)) 0
  unless host.data.map Float.toBits == expected.map Float.toBits && launched == 1 do
    throw <| IO.userError
      s!"numerics: {name} column sums {host.toList} (in {launched} launches) are not the folds \
        in order {expected.toList} in one launch"

/-- The fixtures in binary32 and binary64, with deterministic algorithms enabled and the previous
setting restored. -/
def run : IO Unit := do
  let previous ← getDeterministic
  setDeterministic true
  unless ← getDeterministic do
    throw <| IO.userError "numerics: deterministic algorithms could not be enabled"
  try
    checkDType .float32 "binary32" 24
    checkDType .float64 "binary64" 53
    checkCrossEntropyUnderflow .float32 104 (Float.scaleB 1.0 (-149))
    checkCrossEntropyUnderflow .float64 745.5 (Float.scaleB 1.0 (-1074))
    for (dtype, name) in [(DType.float32, "binary32"), (.float64, "binary64"),
        (.float16, "binary16"), (.bfloat16, "bfloat16")] do
      checkRowMax dtype name
      checkAxisExtrema dtype name
      checkColumnSums dtype name
    IO.println "  numerics: fused arithmetic, ordered reductions, row maxima and cross-entropy \
      underflow passed"
  finally
    setDeterministic previous

end Numerics
end CUDA
end TorchLeanTest
