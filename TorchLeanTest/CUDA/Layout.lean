/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.CUDA.Replay

/-!
# Strided slices, padding, concatenation, cumulative sums, contraction, power, erf and casts on CUDA

A CUDA session runs these operators through the CUDA entries of `TorchLean.NN.LibTorch.Layout`,
`LibTorch.OpKernel.contraction` and of `Op.pow`, `Op.erf`, `Op.gelu .none` and the casts of index
and integer data. The checks run each operator on a CPU session (the rule) and on a CUDA session,
at `Float`, and compare:

* `Op.slice` along two axes with steps 2 and 3, `Op.pad` with low, high and interior padding on
  every axis, and `Op.cat` of three inputs along the middle axis: values and the pullbacks of the
  input (and of the padding value) word for word, since they move words; the padding value's
  pullback is a sum, which ATen adds in its own order, so it is compared within `1e-12` relative;
* a slice whose steps are `2^32` and `2^63 - 1` along axes it reads one entry of, and a padding
  whose interior padding is `2^40` along an axis of one entry, word for word: steps of `2^32` or
  more once stopped the process at the native interface's `UInt32` bound;
* `Op.cumsum` along each axis of a rank-3 tensor with negative zeros, value and pullback word for
  word (both are left folds from `+0`, one device addition per index);
* `Op.contract` with a batch pair and two contracted pairs, value and both pullbacks within
  `1e-12` relative (the product adds in the kernel's order);
* `Op.pow` with a frozen and with a live exponent on positive bases, within `1e-14` relative (the
  device's `pow` and `log`);
* `Op.cast` of index and of signed integer data, word for word, and of 64-bit words in binary32,
  bfloat16 and binary16, each rounded once to the dtype where rounding to binary64 first would
  round twice;
* `Op.erf` and `Op.gelu .none` against the CPU rule, FloatLib's correctly rounded `Model.erf` at
  binary64 (`TorchLean.floatErf`), and on CUDA against `erf` values from tables (to 16 digits) and
  the formulas of their pullbacks on the host, each within `1e-13` relative, since the device's
  `erf` is within two units in the last place.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.Layout
open TorchLean

/-- Distinct entries whose products round. -/
def ramp (s : Shape) (offset : Float) : Tensor Float s :=
  Tensor.ofFlatFn fun i => Float.ofNat ((i.val * 7) % 11) * 0.37 + offset

/-- A reference of the session. -/
abbrev R (s : Shape) : Type := Ops.Ref (m := SessionM Float) (α := Float) s

/-- `Ops.apply` on a session at `Float`. -/
abbrev ap {ins rest : List Port} {s : Shape} (op : Op ins (.value s :: rest))
    [Op.Supported Float op] :=
  Ops.apply (m := SessionM Float) (α := Float) op

/-- The value of the output `y` of `session` and the pullback of a ramp cotangent to each of
`inputs`. -/
def readOut {t : Shape} (session : Session Float) (y : R t) (inputs : List (Σ s, R s)) :
    IO (Array Float × List (Array Float)) := do
  let value ← session.getValue y
  let grads ← session.backwardDenseAll y (ramp t (-1.5))
  let pulled ← inputs.mapM fun ⟨_, r⟩ => do pure (Tensor.toArray (← Session.grad grads r))
  pure (Tensor.toArray value, pulled)

/-- Whether two runs agree: word for word at `tolerance = 0`, else within it, relative. -/
def agree (tolerance : Float) (a b : Array Float × List (Array Float)) : Bool :=
  let same := fun (u v : Array Float) => u.size == v.size && (u.zip v).all fun (x, y) =>
    if tolerance == 0 then x.toBits == y.toBits else Harness.isClose x y 1e-300 tolerance
  same a.1 b.1 && a.2.length == b.2.length && (a.2.zip b.2).all fun (u, v) => same u v

/-- `run device` on a CPU and a CUDA session agree (`agree`). -/
def compare (label : String) (tolerance : Float)
    (run : Backend.Device → IO (Array Float × List (Array Float))) : IO Unit := do
  let cpu ← run .cpu
  let cuda ← run .cuda
  unless agree tolerance cuda cpu do
    throw <| IO.userError s!"{label}: CUDA {cuda} against the CPU's {cpu}"

/-- A session on `device`. -/
def open_ (device : Backend.Device) : IO (Session Float) :=
  Session.create (α := Float) { backend := .maintained device }

/-- Slice, pad and concatenation: word for word, and the padding value's pullback, a sum, within
`1e-12`. -/
def checkMovement : IO Unit := do
  compare "slice along axes 0 and 2, steps 2 and 3" 0 fun device => do
    let session ← open_ device
    let x ← session.input (ramp [5, 3, 7] 0.25) (requiresGrad := true)
    let y ← (ap (Op.slice (s := [5, 3, 7]) [⟨0, by decide⟩, ⟨2, by decide⟩] [1, 0] [5, 7]
      [2, 3] (by decide)) (x, ())).run session
    readOut session y [⟨_, x⟩]
  compare "pad with low, high and interior padding" 1e-12 fun device => do
    let session ← open_ device
    let x ← session.input (ramp [2, 3, 2] 0.5) (requiresGrad := true)
    let v ← session.input (Tensor.full [] (-2.0)) (requiresGrad := true)
    let y ← (ap (Op.pad (s := [2, 3, 2]) ![1, 0, 2] ![0, 2, 1] ![1, 0, 2]) (x, v, ())).run
      session
    readOut session y [⟨_, x⟩, ⟨_, v⟩]
  compare "cat of three inputs along axis 1" 0 fun device => do
    let session ← open_ device
    let a ← session.input (ramp [2, 1, 3] 0) (requiresGrad := true)
    let b ← session.input (ramp [2, 4, 3] 1) (requiresGrad := true)
    let c ← session.input (ramp [2, 2, 3] 2) (requiresGrad := true)
    let y ← (ap (Op.cat (s := [2, 0, 3]) ⟨1, by decide⟩ [1, 4, 2]) (a, b, c, ())).run
      session
    readOut session y [⟨_, a⟩, ⟨_, b⟩, ⟨_, c⟩]
  compare "slice with steps 2^32 and 2^63 - 1 along axes of one read entry" 0 fun device => do
    let session ← open_ device
    let x ← session.input (ramp [3, 5, 4] 0.25) (requiresGrad := true)
    let y ← (ap (Op.slice (s := [3, 5, 4]) [⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩]
      [1, 2, 0] [2, 5, 4] [2 ^ 32, 2 ^ 63 - 1, 3] (by decide)) (x, ())).run session
    readOut session y [⟨_, x⟩]
  compare "pad with interior padding 2^40 along an axis of one entry" 1e-12 fun device => do
    let session ← open_ device
    let x ← session.input (ramp [1, 3] 0.5) (requiresGrad := true)
    let v ← session.input (Tensor.full [] 3.0) (requiresGrad := true)
    let y ← (ap (Op.pad (s := [1, 3]) ![0, 1] ![2, 0] ![2 ^ 40, 1]) (x, v, ())).run session
    readOut session y [⟨_, x⟩, ⟨_, v⟩]

/-- Cumulative sums along each axis of a `[2, 4, 3]` tensor with negative zeros, values and
pullbacks word for word. -/
def checkCumsum : IO Unit := do
  let x : Tensor Float [2, 4, 3] := Tensor.ofFlatFn fun i =>
    if i.val % 5 = 0 then -0.0 else Float.ofNat ((i.val * 7) % 11) * 0.37 - 1.1
  for dim in List.finRange (Shape.rank [2, 4, 3]) do
    compare s!"cumsum along axis {dim.val}" 0 fun device => do
      let session ← open_ device
      let xr ← session.input x (requiresGrad := true)
      let y ← (ap (Op.cumsum (s := [2, 4, 3]) dim) (xr, ())).run session
      readOut session y [⟨_, xr⟩]

/-- A contraction with one batch pair and two contracted pairs. -/
def checkContract : IO Unit := do
  compare "contract" 1e-12 fun device => do
    let session ← open_ device
    let x ← session.input (ramp [2, 3, 4, 5] 0.1) (requiresGrad := true)
    let w ← session.input (ramp [5, 2, 4, 6] (-0.2)) (requiresGrad := true)
    let y ← (ap (Op.contract (s := [2, 3, 4, 5]) (t := [5, 2, 4, 6])
      [(⟨2, by decide⟩, ⟨2, by decide⟩), (⟨3, by decide⟩, ⟨0, by decide⟩)]
      [(⟨0, by decide⟩, ⟨1, by decide⟩)] (by decide)) (x, w, ())).run session
    readOut session y [⟨_, x⟩, ⟨_, w⟩]

/-- Powers with a frozen and with a live exponent, on positive bases. -/
def checkPow : IO Unit := do
  compare "pow, frozen exponent" 1e-14 fun device => do
    let session ← open_ device
    let x ← session.input (ramp [3, 4] 0.3) (requiresGrad := true)
    let y ← (ap (Op.pow (s := [3, 4]) .scalar .frozen)
      (x, .data (Ops.dataConst (ramp [3, 4] (-1.1))), ())).run session
    readOut session y [⟨_, x⟩]
  compare "pow, live exponent" 1e-14 fun device => do
    let session ← open_ device
    let x ← session.input (ramp [3, 4] 0.3) (requiresGrad := true)
    let e ← session.input (ramp [3, 4] (-1.1)) (requiresGrad := true)
    let y ← (ap (Op.pow (s := [3, 4]) .scalar .live) (x, e, ())).run session
    readOut session y [⟨_, x⟩, ⟨_, e⟩]

/-- The casts of index and integer data: their values, word for word. -/
def checkCasts : IO Unit := do
  let indices : Tensor (Fin 9) [4] := Tensor.ofFlatFn fun i => ⟨(i.val * 5) % 9, by omega⟩
  let words : Tensor (BitVec 64) [4] := Tensor.ofFlatFn fun i => BitVec.ofInt 64 ((i.val : Int) - 2)
  let run (device : Backend.Device) : IO (Array Float × Array Float) := do
    let session ← open_ device
    let a ← (ap (Op.cast (s := [4]) (.index 9)) (Ops.dataConst indices, ())).run
      session
    let b ← (ap (Op.cast (s := [4]) (.integer true 64))
      (Ops.dataConst words, ())).run session
    pure (Tensor.toArray (← session.getValue a), Tensor.toArray (← session.getValue b))
  let cpu ← run .cpu
  let cuda ← run .cuda
  unless cpu == cuda && cpu == (#[0, 5, 1, 6], #[-2, -1, 0, 1]) do
    throw <| IO.userError s!"casts of index and integer data: CUDA {cuda}, CPU {cpu}"

/-- The cast of signed 64-bit words on the CUDA tape in binary32, bfloat16 and binary16 rounds each
word once to the dtype, ties to even, as the rule at a scalar of that format does, at integers
just above a tie of the dtype. From `2 ^ 53` on, the binary64 rounding moves such an integer onto
the tie, so that rounding twice gives the even neighbor on the other side, and the check confirms
that the plain upload of the binary64 value gives that neighbor; below `2 ^ 53` the binary64 value
is exact, the upload rounds it once (`narrowed` in `csrc/libtorch/buffer.cpp`), and the check
confirms that the plain upload gives the cast's value. -/
def checkCastRounding : IO Unit := do
  -- The dtype, the integer, its cast and the plain upload of its binary64 value.
  let cases : List (LibTorch.DType × Int × Float × Float) :=
    [(.float32, 2 ^ 53 + 2 ^ 29 + 1, 2 ^ 53 + 2 ^ 30, 2 ^ 53),
     (.float32, -(2 ^ 53 + 2 ^ 29 + 1), -(2 ^ 53 + 2 ^ 30), -(2 ^ 53)),
     (.bfloat16, 2 ^ 24 + 2 ^ 16 + 1, 2 ^ 24 + 2 ^ 17, 2 ^ 24 + 2 ^ 17),
     (.bfloat16, 2 ^ 40 + 2 ^ 32 + 1, 2 ^ 40 + 2 ^ 33, 2 ^ 40 + 2 ^ 33),
     (.bfloat16, 2 ^ 60 + 2 ^ 52 + 1, 2 ^ 60 + 2 ^ 53, 2 ^ 60),
     (.float16, 2051, 2052, 2052)]
  for (dtype, k, want, plainWant) in cases do
    let words : Tensor (BitVec 64) [1] := Tensor.ofFlatFn fun _ => BitVec.ofInt 64 k
    let (t, result) ← LibTorch.Tape.apply (Tape.empty : Tape LibTorch.SomeBuffer) "cast"
      (Op.cast (s := [1]) (.integer true 64)) (.data words, ()) (pure dtype)
    let (y, ()) ← IO.ofExcept result
    let some value := t.getValue? y | throw <| IO.userError "cast: no node"
    let got := (← LibTorch.Buffer.toFloatArrayIO value.buffer).data
    let plain := (← LibTorch.Buffer.toFloatArrayIO
      (← LibTorch.Buffer.ofFloatArrayIO ⟨#[Float.ofInt k]⟩ dtype)).data
    unless got == #[want] && plain == #[plainWant] do
      throw <| IO.userError s!"cast of the word {k} in {repr dtype}: {got}, not {want} (the plain \
        upload of its binary64 value gives {plain}, not {plainWant})"

/-- Points `p` with `erf p` from the tables, to 16 digits. -/
def erfTable : List (Float × Float) :=
  [(-2.0, -0.9953222650189527), (-0.3, -0.3286267594591112), (0.0, 0.0),
   (0.5, 0.5204998778130465), (1.0, 0.8427007929497149), (1.7, 0.9837904585907746),
   (3.0, 0.9999779095030014)]

/-- `erf` at the points of the table and the exact GELU at `√2` times them: on CUDA against the CPU
rule (`compare`), and on CUDA against the table's values and the pullbacks of a ramp cotangent from
`erf' p = 2 / √π * exp (-p²)` and `gelu' x = Φ(x) + x φ(x)` on the host, each within `1e-13`
relative. -/
def checkErf : IO Unit := do
  let g := Tensor.toArray (ramp [7] (-1.5))
  for gelu in [false, true] do
    let scale := if gelu then Float.sqrt 2 else 1
    let label := if gelu then "gelu" else "erf"
    let run (device : Backend.Device) : IO (Array Float × List (Array Float)) := do
      let session ← open_ device
      let x ← session.input (Tensor.ofFlatFn (s := [7]) fun i =>
        scale * ((erfTable.getD i.val (0, 0)).1)) (requiresGrad := true)
      let y ← (if gelu then ap (Op.gelu (s := [7]) .none) (x, ())
        else ap (Op.erf (s := [7])) (x, ())).run session
      readOut session y [⟨_, x⟩]
    let cuda ← run .cuda
    let cpu ← run .cpu
    unless agree 1e-13 cuda cpu do
      throw <| IO.userError s!"{label}: CUDA {cuda} against the CPU's {cpu}"
    let (value, pulled) := cuda
    let grad := pulled.headD #[]
    for ((p, e), k) in erfTable.zipIdx do
      let u := scale * p
      let pi := 3.141592653589793
      let (want, slope) := if gelu then
          (u * 0.5 * (1 + e), 0.5 * (1 + e) + u * Float.exp (-(u * u) / 2) / Float.sqrt (2 * pi))
        else (e, 2 / Float.sqrt pi * Float.exp (-(p * p)))
      unless Harness.isClose value[k]! want 1e-300 1e-13 &&
          Harness.isClose grad[k]! (slope * g[k]!) 1e-300 1e-13 do
        throw <| IO.userError s!"{label} at {u}: value {value[k]!} \
          (table {want}), pullback {grad[k]!} (formula {slope * g[k]!})"

/-- Run the checks of this file. -/
def run : IO Unit := do
  checkMovement
  checkCumsum
  checkContract
  checkPow
  checkCasts
  checkCastRounding
  checkErf

end TorchLeanTest.CUDA.Layout
