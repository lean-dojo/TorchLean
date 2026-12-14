/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.LibTorch.Host
public import TorchLean.NN.LibTorch.AdamState

/-!
# The host optimizer steps against the CUDA ones

`Buffer.axpyHost` and `Buffer.adamStepHost` run the native code of the CUDA steps on host tensors
(`TorchLean.CUDA.LibTorch.Host`). On every fixture here each must match `Buffer.axpy` and
`Buffer.adamStep` on a device: the same word at every entry whose CUDA result is not a NaN, and a
NaN exactly where the CUDA result is one. NaN words that differ in sign or payload are counted,
not compared, since the host's default NaN is not the device's. The fixtures, in binary32,
binary64, bfloat16 and binary16: signed zeros, the smallest subnormal and normal values, values
near the format's largest, infinities, NaNs, the finite counterexamples that tell a fused update
from a rounded product (`1 + 2^-23` times `1 - 2^-23` added to `-1`), and values with exponents
from `-40` to `40` from a fixed generator, in buffers of 257 entries; the multiply-add for six
coefficients; three steps from zero moments for two Adam settings and one AdamW setting; and the
range repairs of the Adam step with the moments passed through (coefficients `1` and `0`,
denominators `1`): a quotient that overflows with scales `1/2` and `-0`, one that underflows with
scale `2`, an infinite parameter with no decay and with decay `0`, in buffers of 0, 1, 255, 256 and
257 entries whose other entries are generated. Malformed operands must give an error, not stop the
process. These are runtime regressions.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.HostOptimizer
open TorchLean TorchLean.LibTorch

/-- The words of `bytes`, little-endian entries of `w` bytes (`Bytes.wordFromLE`), for a native
dtype's width `w ≤ 8`, so that each word fits a `UInt64`. -/
def compare.words (w : ℕ) (bytes : ByteArray) : Array UInt64 :=
  (Array.range (bytes.size / w)).map fun i => (Bytes.wordFromLE bytes (w * i) w).toUInt64

/-- Whether the word `x` of `dtype` is a NaN. -/
def compare.isNaN (dtype : DType) (x : UInt64) : Bool :=
  match dtype with
  | .float64 => x &&& 0x7ff0000000000000 == 0x7ff0000000000000 && x &&& 0x000fffffffffffff != 0
  | .float32 => x &&& 0x7f800000 == 0x7f800000 && x &&& 0x007fffff != 0
  | .bfloat16 => x &&& 0x7f80 == 0x7f80 && x &&& 0x007f != 0
  | _ => x &&& 0x7c00 == 0x7c00 && x &&& 0x03ff != 0

/-- Compare the host's bytes with the device's for `dtype`: `none` when every entry agrees (NaN
with NaN, whatever the payloads), else the first entry that does not, with both words. The second
component counts the NaNs whose payloads differ. -/
protected def compare (dtype : DType) (device host : ByteArray) :
    Option (ℕ × UInt64 × UInt64) × ℕ := Id.run do
  let (d, h) := (compare.words dtype.bytes device, compare.words dtype.bytes host)
  if d.size != h.size || device.size % dtype.bytes != 0 || host.size % dtype.bytes != 0 then
    return (some (d.size, 0, 0), 0)
  let mut payloads := 0
  for i in [0:d.size] do
    let (x, y) := (d[i]!, h[i]!)
    if compare.isNaN dtype x && compare.isNaN dtype y then
      if x != y then payloads := payloads + 1
    else if x != y then return (some (i, x, y), payloads)
  pure (none, payloads)

/-- Fixed values of every kind: signed zeros, the smallest subnormal and normal binary32 and
binary64 values, values near the largest finite ones, infinities and NaNs, and the counterexample
pair `1 + 2^-23`, `1 - 2^-23`. -/
def values.special : Array Float :=
  let inf : Float := 1.0 / 0.0
  #[0.0, -0.0, 1.0, -1.0, 1.5, 0.1, 7.0, 1.401298464324817e-45, -1.401298464324817e-45,
    1.1754943508222875e-38, 4.9406564584124654e-324, 2.2250738585072014e-308, 3.4028234663852886e38,
    -3.4028234663852886e38, 1.7976931348623157e308, 65504.0, 6.103515625e-5, 1.0e-30, 1.0e30, inf,
    -inf, 0.0 / 0.0, 1.00000011920928955, 0.99999988079071045, 5.9604644775390625e-8,
    1.0e-8, 255.0, -0.5]

/-- `n` values from a fixed generator, of every scale from `2^-40` to `2^40` and both signs,
`values.special` first. -/
def values (n seed : ℕ) : Array Float := Id.run do
  let mut out := values.special
  let mut s := seed * 2654435761 + 12345
  while out.size < n do
    s := (s * 6364136223846793005 + 1442695040888963407) % 2 ^ 64
    let mantissa : Float := ((s >>> 11) % 16777216).toFloat / 8388608.0 - 1.0
    let scale : Float := Float.pow 2.0 (((s >>> 40) % 81).toFloat - 40.0)
    out := out.push (mantissa * scale)
  pure (out.extract 0 n)

/-- The dtypes of the fixtures. -/
def dtypes : List DType := [.float32, .float64, .bfloat16, .float16]

/-- A buffer of `xs` in `dtype` on the selected device, and its bytes. -/
def upload (xs : Array Float) (dtype : DType) : IO (Buffer × ByteArray) := do
  let buffer ← Buffer.ofFloatArrayIO ⟨xs⟩ dtype
  pure (buffer, ← buffer.toBytesIO dtype)

/-- The multiply-add `a + b c` (`Buffer.axpy`): for every dtype and coefficient, the host's bytes
are the device's. -/
def checkAxpy : IO (ℕ × ℕ) := do
  let mut entries := 0
  let mut payloads := 0
  for dtype in dtypes do
    let (a, aBytes) ← upload (values 257 1) dtype
    let (b, bBytes) ← upload (values 257 2) dtype
    for c in [-0.01, -1.00000011920928955, 0.5, -1.0e-30, 3.0, -0.0] do
      let device ← (Buffer.axpy a b c).toBytesIO dtype
      let host ← Buffer.axpyHost aBytes bBytes dtype c
      let (mismatch, nans) := HostOptimizer.compare dtype device host
      if let some (i, x, y) := mismatch then
        throw <| IO.userError s!"host optimizer: axpy in {repr dtype} with c = {c}: entry {i} is \
          {x} on the device and {y} on the host"
      entries := entries + 257
      payloads := payloads + nans
  pure (entries, payloads)

/-- One Adam or AdamW setting: the learning rate, the betas, epsilon and the weight decay. -/
structure checkAdam.Setting where
  /-- The learning rate. -/
  lr : Float
  /-- The decay of the first moment. -/
  beta1 : Float
  /-- The decay of the second moment. -/
  beta2 : Float
  /-- The epsilon of the denominator. -/
  eps : Float
  /-- AdamW's weight decay, `none` for Adam. -/
  weightDecay : Option Float

/-- The settings: the defaults, AdamW with weight decay, and the counterexample setting (betas
`1/2`, epsilon `2^-23`, learning rate `1 + 2^-23`). For the 16-bit dtypes epsilon is `1e-4`, which
they hold. -/
def checkAdam.settings (dtype : DType) : List checkAdam.Setting :=
  let small := match dtype with
    | .float32 | .float64 => 1.0e-8
    | _ => 1.0e-4
  [{ lr := 0.001, beta1 := 0.9, beta2 := 0.999, eps := small, weightDecay := none },
   { lr := 0.01, beta1 := 0.9, beta2 := 0.95, eps := small, weightDecay := some 0.1 },
   { lr := 1.00000011920928955, beta1 := 0.5, beta2 := 0.5,
     eps := (match dtype with | .float32 | .float64 => 1.1920928955078125e-7 | _ => small),
     weightDecay := none }]

/-- Three Adam or AdamW steps from zero moments on the device and on the host, the gradient of
each step from the generator: after each step the host's parameters and moments are the device's,
for every dtype and setting. -/
def checkAdam : IO (ℕ × ℕ) := do
  let mut entries := 0
  let mut payloads := 0
  for dtype in dtypes do
    for setting in checkAdam.settings dtype do
      let config : Session.CUDAAdamConfig :=
        { dtype, kind := if setting.weightDecay.isSome then .adamW else .adam
          beta1 := setting.beta1, beta2 := setting.beta2, eps := setting.eps
          weightDecay := setting.weightDecay.getD 0 }
      let (p0, pBytes0) ← upload (values 257 3) dtype
      let (m0, mBytes0) ← upload (Array.replicate 257 0) dtype
      let (v0, vBytes0) ← upload (Array.replicate 257 0) dtype
      let mut p := p0
      let mut m := m0
      let mut v := v0
      let mut pHost := pBytes0
      let mut mHost := mBytes0
      let mut vHost := vBytes0
      let mut first : Float := 1
      let mut second : Float := 1
      let decay := setting.weightDecay.map fun wd => -(setting.lr * wd)
      for k in [0:3] do
        let (g, gBytes) ← upload (values 257 (10 + k)) dtype
        first := config.nextPower setting.beta1 first
        second := config.nextPower setting.beta2 second
        let (p', m', v') := Buffer.adamStep p g m v setting.beta1 (1 - setting.beta1)
          setting.beta2 (1 - setting.beta2) (config.correctionDenominator first)
          (config.correctionDenominator second) setting.eps decay (-setting.lr)
        let (pHost', mHost', vHost') ← Buffer.adamStepHost pHost gBytes mHost vHost dtype
          setting.beta1 (1 - setting.beta1) setting.beta2 (1 - setting.beta2)
          (config.correctionDenominator first) (config.correctionDenominator second)
          setting.eps decay (-setting.lr)
        for (name, device, host) in [("parameters", p', pHost'), ("first moment", m', mHost'),
            ("second moment", v', vHost')] do
          let (mismatch, nans) := HostOptimizer.compare dtype (← device.toBytesIO dtype) host
          if let some (i, x, y) := mismatch then
            throw <| IO.userError s!"host optimizer: Adam step {k + 1} in {repr dtype} (lr \
              {setting.lr}, decay {setting.weightDecay}): the {name} at entry {i} are {x} on the \
              device and {y} on the host"
          entries := entries + 257
          payloads := payloads + nans
        p := p'
        m := m'
        v := v'
        pHost := pHost'
        mHost := mHost'
        vHost := vHost'
  pure (entries, payloads)

/-- The largest power of two `dtype` holds. -/
def checkRepairs.largestPower : DType → Float
  | .float64 => 8.98846567431158e307
  | .float16 => 32768.0
  | _ => 1.7014118346046923e38

/-- The smallest subnormal value of `dtype`. -/
def checkRepairs.smallest : DType → Float
  | .float64 => 4.9406564584124654e-324
  | .float16 => 5.960464477539063e-8
  | .bfloat16 => 9.183549615799121e-41
  | _ => 1.401298464324817e-45

/-- One Adam step with the moments passed through (coefficients `1` and `0`, denominators `1`),
so that the update is `p + scale m / (sqrt v + eps)`, on the device and on the host, for buffers
of `n` entries: the case's values `(p, g, m, v)` at entry 0 (and at the last entry), the others
generated. The host's words against the device's. -/
def checkRepairs.repairCase (dtype : DType) (n : ℕ) (p g m v eps : Float) (decay : Option Float)
    (scale : Float) : IO ℕ := do
  let place (x : Float) (seed : ℕ) : Array Float :=
    let xs := (values n seed).map fun y => y.abs
    if n == 0 then #[] else (xs.set! 0 x).set! (n - 1) x
  let (pB, pBytes) ← upload (place p 21) dtype
  let (gB, gBytes) ← upload (place g 22) dtype
  let (mB, mBytes) ← upload (place m 23) dtype
  let (vB, vBytes) ← upload (place v 24) dtype
  let (p', m', v') := Buffer.adamStep pB gB mB vB 1 0 1 0 1 1 eps decay scale
  let (pHost, mHost, vHost) ← Buffer.adamStepHost pBytes gBytes mBytes vBytes dtype 1 0 1 0 1 1
    eps decay scale
  let mut payloads := 0
  for (name, device, host) in [("parameters", p', pHost), ("first moment", m', mHost),
      ("second moment", v', vHost)] do
    let (mismatch, nans) := HostOptimizer.compare dtype (← device.toBytesIO dtype) host
    if let some (i, x, y) := mismatch then
      throw <| IO.userError s!"host optimizer: the range repair in {repr dtype}, {n} entries \
        (p {p}, m {m}, eps {eps}, scale {scale}, decay {decay}): the {name} at entry {i} \
        are {x} on the device and {y} on the host"
    payloads := payloads + nans
  pure payloads

/-- The range repairs of the Adam step, for every dtype and the lengths 0, 1, 255, 256 and 257:
a quotient `m / eps` that overflows (the largest power of two over `1/2`) with scales `1/2`
and `-0`, one that underflows (the smallest subnormal over `2`) with scale `2`, and an infinite
parameter with zero moments, without decay and with decay `0`. -/
def checkRepairs : IO (ℕ × ℕ) := do
  let inf : Float := 1.0 / 0.0
  let mut cases := 0
  let mut payloads := 0
  for dtype in dtypes do
    for n in [0, 1, 255, 256, 257] do
      for (p, m, eps, decay, scale) in
          [(-0.0, checkRepairs.largestPower dtype, 0.5, (none : Option Float), 0.5),
           (-0.0, checkRepairs.largestPower dtype, 0.5, none, -0.0),
           (0.0, checkRepairs.smallest dtype, 2.0, none, 2.0),
           (inf, 0.0, 1.0, none, 1.0),
           (inf, 0.0, 1.0, some 0.0, 1.0)] do
        payloads := payloads + (← checkRepairs.repairCase dtype n p 0 m 0 eps decay scale)
        cases := cases + 1
  pure (cases, payloads)

/-- Malformed host operands give an error, not a stopped process: bytes that are not whole entries,
operands of different lengths, and an Adam step whose moments are shorter than its parameters. -/
def checkErrors : IO Unit := do
  let ragged := ByteArray.mk #[1, 2, 3]
  let (_, two) ← upload #[1, 2] .float32
  let (_, three) ← upload #[1, 2, 3] .float32
  let cases : List (String × IO Unit) :=
    [("bytes that are not whole entries", discard <| Buffer.axpyHost ragged ragged .float32 1),
     ("operands of different lengths", discard <| Buffer.axpyHost two three .float32 1),
     ("moments of another length", discard <|
        Buffer.adamStepHost three three two two .float32 0.9 0.1 0.999 0.001 0.1 0.001 1e-8 none
          (-0.001))]
  for (name, action) in cases do
    match ← action.toBaseIO with
    | .ok _ => throw <| IO.userError s!"host optimizer: {name} were accepted"
    | .error _ => pure ()

/-- An Adam step of a buffer longer than the native update's part (`kAdamPart`, `2 ^ 22` entries,
`csrc/libtorch/torchlean.cpp`), which the bridge updates part by part to bound its temporary
memory, gives every entry the word it gets in a buffer of its own part: a buffer of `4 * 2 ^ 22 +
257` generated values against its five consecutive pieces of at most one part, each updated alone
in one pass, with an AdamW decay, in binary32 and binary64. In binary32 the step's peak
allocation above what was allocated before it, its three results included, stays under ten
buffers of its size, where one pass over the whole buffer holds about 24 temporaries of that size.
Returns the entries compared and the binary32 peak in bytes. -/
def checkParts : IO (ℕ × ℕ) := do
  let part := 2 ^ 22
  let n := 4 * part + 257
  let tile (seed : ℕ) : Array Float :=
    let base := values 257 seed
    Array.ofFn fun i : Fin n => base[i.val % 257]!
  let starts := [0, part, 2 * part, 3 * part, 4 * part]
  let pieces (xs : Array Float) := starts.map fun a => xs.extract a (min n (a + part))
  let mut entries := 0
  let mut peak := 0
  for dtype in [DType.float32, .float64] do
    let (p, g, m, v) := (tile 3, tile 11, tile 17, (tile 23).map Float.abs)
    let step (p g m v : Array Float) : IO (ByteArray × ByteArray × ByteArray × ℕ) := do
      let (pb, _) ← upload p dtype
      let (gb, _) ← upload g dtype
      let (mb, _) ← upload m dtype
      let (vb, _) ← upload v dtype
      let before := (← MemoryStats.read).allocatedBytes.toNat
      resetPeakMemoryStats
      let (p', m', v') := Buffer.adamStep pb gb mb vb 0.9 0.1 0.999 0.001 0.1 0.001 1e-8
        (some (-1e-4)) (-1e-3)
      let pBytes ← p'.toBytesIO dtype
      let high := (← MemoryStats.read).peakAllocatedBytes.toNat - before
      pure (pBytes, ← m'.toBytesIO dtype, ← v'.toBytesIO dtype, high)
    let (wp, wm, wv, high) ← step p g m v
    let mut ep := ByteArray.empty
    let mut em := ByteArray.empty
    let mut ev := ByteArray.empty
    for (((p1, g1), m1), v1) in ((pieces p).zip (pieces g)).zip (pieces m) |>.zip (pieces v) do
      let (a, b, c, _) ← step p1 g1 m1 v1
      ep := ep ++ a
      em := em ++ b
      ev := ev ++ c
    for (name, got, expected) in [("parameters", wp, ep), ("first moment", wm, em),
        ("second moment", wv, ev)] do
      unless got == expected do
        throw <| IO.userError s!"host optimizer: the Adam step of {n} entries in {repr dtype} \
          differs from its parts' steps in the {name}"
    if dtype == .float32 then
      peak := high
      unless high ≤ 10 * 4 * n do
        throw <| IO.userError s!"host optimizer: the Adam step of {n} binary32 entries peaked \
          {high} bytes above the allocation before it, more than ten buffers of {4 * n} bytes"
    entries := entries + n
  pure (entries, peak)

/-- Run every check of this file. -/
def run : IO Unit := do
  IO.println "=== Host optimizer steps against the CUDA ones ==="
  let (axpyEntries, axpyPayloads) ← checkAxpy
  let (adamEntries, adamPayloads) ← checkAdam
  let (repairs, repairPayloads) ← checkRepairs
  checkErrors
  let (parts, peak) ← checkParts
  IO.println s!"  an Adam step of {parts} entries in binary32 and binary64, longer than the \
    native update's part: the words of its parts' steps; binary32 peak {peak} bytes above the \
    allocation before it"
  IO.println s!"  the multiply-add on the host: {axpyEntries} entries, Adam and AdamW: \
    {adamEntries} entries, and {repairs} cases of the Adam step's range repairs, in binary32, \
    binary64, bfloat16 and binary16: the words of the CUDA steps, NaN where they are NaN \
    ({axpyPayloads + adamPayloads + repairPayloads} NaN words differ in sign or payload); \
    malformed operands give an error"

end TorchLeanTest.CUDA.HostOptimizer
