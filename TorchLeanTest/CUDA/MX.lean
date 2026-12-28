/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import FloatLib.Floats.Formats.OCP.MX.Standard.Format
public import TorchLean.CUDA.LibTorch.MX
public import TorchLean.CUDA.LibTorch.Replay
public import TorchLeanTest.Harness.CUDA
import all TorchLean.CUDA.LibTorch.MX

/-!
# OCP MX tensors on CUDA against FloatLib

The operations of `TorchLean.CUDA.LibTorch.MX` against FloatLib's `OCP.MX.Standard`, whose rules
their native side looks up or implements.

* Decoding: every code of every profile, at the scale codes 0, 1, 126, 127, 128, 254 and 255, in
  tensors whose blocks have different scales. The
  result has the bits of FloatLib's exact value, the sign of a zero included, `±∞` where that value
  is beyond binary32's finite range, and NaN where it is NaN.
* Conversion: for each profile every finite value, every midpoint between neighbours and a point
  close to each on either side, values past the largest finite one, blocks of zeros of either sign,
  of subnormals, whose scale clamps at `2 ^ (-127)`, of the largest binary32 value and with an
  element that is not finite, and pseudo-random blocks. Codes and scales are those of FloatLib's
  `quantize` at the scales of §6.3, and those of `Element.quantize` at given scales, NaN among them,
  under SAT and, for FP8, OVF. A block whose scale exponent passes 127 has no binary32 input: the
  exponent is at most that of the largest element.
* Refusals: invalid inputs beside valid ones. The native checks that the Lean
  wrappers make first are reached through the private declarations.
* An empty tensor, the bytes of an upload after its download, and the ownership counters.
* The tables stay on the device: a repeated call at the scales of §6.3 uploads nothing.
* Replay: a decoding and a conversion replayed as a graph give the bytes of the same calls run one
  by one.
-/

@[expose] public section

namespace TorchLeanTest
open TorchLean
namespace CUDA
namespace MX

open FloatLib.Floats.Formats
open FloatLib.Floats.Formats.OCP.MX (E8M0)
open FloatLib.Floats.Formats.OCP.MX.Standard
open FloatLib.Numerics (NumericalValue OverflowMode SignedRat)
open LibTorch

/-- An element before its conversion. -/
abbrev Input := NumericalValue SignedRat

/-- The six profiles. -/
def profiles : List Profile := [.e5m2, .e4m3, .e3m2, .e2m3, .e2m1, .int8]

/-- Fail with `message`. -/
def fail {β : Type} (message : String) : IO β := throw <| IO.userError s!"MX: {message}"

/-- The largest finite binary32 value. -/
def largestBinary32 : Rat := (2 ^ 24 - 1) * 2 ^ 104

/-- The binary64 value nearest a rational whose numerator and denominator are binary64 values. Every
input and every expected result here is such a rational and is a binary32 value. -/
def quotient (q : Rat) : Float := Float.ofInt q.num / Float.ofNat q.den

/-- A value as binary32 holds it: `±∞` beyond the finite range. -/
def expected : Input → Float
  | .finite x =>
    if x.value = 0 then (if x.negative then -0.0 else 0.0)
    else if |x.value| ≤ largestBinary32 then quotient x.value
    else if x.negative then -1.0 / 0.0 else 1.0 / 0.0
  | .infinity negative => if negative then -1.0 / 0.0 else 1.0 / 0.0
  | .exceptional _ => 0.0 / 0.0

/-- Whether two values have the same bits or are both NaN. -/
def agree (x y : Float) : Bool := x.toBits == y.toBits || (x.isNaN && y.isNaN)

/-- The bytes of a list of numbers below 256. -/
def bytes (values : Array Nat) : ByteArray := ⟨values.map (·.toUInt8)⟩

/-- Codes in the byte layout of `LibTorch.MX`. -/
def layOut (profile : Profile) (codes : Array Nat) : ByteArray :=
  if profile = .e2m1 then
    bytes <| (Array.range (codes.size / 2)).map fun i => codes[2 * i]! + 16 * codes[2 * i + 1]!
  else bytes codes

/-- `blocks` rows of one block. -/
def blockRows (profile : Profile) (blocks : Nat) : LibTorch.MX.Shape :=
  ⟨profile, blocks, 32, by decide, by decide⟩

/-- The codes of a profile, repeated to fill eight blocks. -/
def everyCode (profile : Profile) : Array Nat :=
  (Array.range 256).map (· % 2 ^ profile.width)

/-! ## Decoding -/

/-- FloatLib's value of one element code at one scale code. -/
def decoded (profile : Profile) (scale code : Nat) : Input :=
  Block.Tensor.decode (F := format (fun _ : Fin 1 => ()) profile)
    { scales := (fun _ => E8M0.ofNatBits scale, ())
      elements := fun _ => BitVec.ofNat profile.width code } 0

/-- Decode every code of a profile at each of seven scales and compare with FloatLib. The scales
move along the blocks from one tensor to the next. -/
def checkDecode (profile : Profile) : IO Unit := do
  let codes := everyCode profile
  for shift in [0:7] do
    let scales := (Array.range 8).map fun b => #[0, 1, 126, 127, 128, 254, 255][(b + shift) % 7]!
    let t ← LibTorch.MX.upload (blockRows profile 8) (layOut profile codes) (bytes scales)
    let result ← Buffer.toFloatArrayIO (← t.decode)
    unless result.size = codes.size do fail s!"{repr profile} decodes to {result.size} elements"
    for code in codes, i in [0:codes.size] do
      let scale := scales[i / 32]!
      let wanted := expected (decoded profile scale code)
      unless agree result[i]! wanted do
        fail s!"{repr profile} code {code} at scale {scale} is {result[i]!}, FloatLib's {wanted}"

/-! ## Conversion -/

/-- A finite input. -/
def finite (q : Rat) : Input := .finite (SignedRat.ofRat q)

/-- The codes and the scale of one block. -/
structure Stored where
  /-- The scale code. -/
  scale : Nat
  /-- The element codes. -/
  codes : Array Nat

/-- FloatLib's block for 32 inputs at the scale of §6.3 or at a given one, and the NaN block when
an input is not finite or the given scale is NaN. -/
def floatLibBlock (profile : Profile) (overflow : OverflowMode) (inputs : Array Input)
    (chosen : Option Nat) : Stored :=
  let nan : Stored := ⟨255, Array.replicate 32 0⟩
  match inputs.mapM NumericalValue.finite? with
  | none => nan
  | some finite =>
    match chosen with
    | none =>
      let group := fun _ : Fin 32 => ()
      let t := (format group profile overflow).quantize (policy group profile)
        fun i => finite[i]?.getD .negZero
      ⟨(Tensor.scaleCode t 0).toNat, Array.ofFn fun i => (t.elements i).toNat⟩
    | some scale =>
      match (E8M0.ofNatBits scale).exponent? with
      | none => nan
      | some exponent =>
        ⟨scale, finite.map fun x =>
          let scaled := x * SignedRat.ofRat (2 ^ (-exponent))
          (Element.quantize profile (.finite scaled) overflow).toNat⟩

/-- Inputs in blocks of 32 that each begin with `lead`, filled with zeros. -/
def ledBlocks (lead : Input) (inputs : Array Input) : Array (Array Input) :=
  (Array.range ((inputs.size + 30) / 31)).map fun b =>
    (Array.range 32).map fun i =>
      if i = 0 then lead else inputs[31 * b + i - 1]?.getD (finite 0)

/-- Every finite value of a profile and every midpoint between neighbours, with a binary32 value
close to each on either side, and values past the largest finite one, both signs of each. -/
def boundaries (profile : Profile) : Array Input := Id.run do
  let values := ((Element.candidates profile).map (·.2)).mergeSort (· ≤ ·) |>.eraseReps.toArray
  let midpoints := (Array.range (values.size - 1)).map fun i => (values[i]! + values[i + 1]!) / 2
  let top := values.back!
  let step := top - values[values.size - 2]!
  let past := #[top + step / 2, top + step, 2 * top]
  let mut inputs := #[.finite SignedRat.negZero]
  for q in values ++ midpoints ++ past ++ past.map (-·) do
    let near : Rat := 2 ^ (if q = 0 then -30 else Int.log 2 |q| - 20)
    inputs := inputs ++ #[finite q, finite (q + near), finite (q - near)]
  return inputs

/-- Blocks of zeros, of subnormals, of the largest value, and with an element that is not finite. -/
def specialBlocks : Array (Array Input) :=
  let block (f : Nat → Input) := (Array.range 32).map f
  #[block fun _ => finite 0,
    block fun i => if i % 2 = 0 then .finite SignedRat.negZero else finite 0,
    block fun i => finite ((i + 1 : Nat) * 2 ^ (-149 : Int)),
    block fun i => finite (if i = 3 then 2 ^ (-120 : Int) else -(2 ^ (-128 : Int))),
    block fun i => finite (if i = 7 then -largestBinary32 else largestBinary32),
    block fun i => if i = 5 then .infinity false else finite 1,
    block fun i => if i = 31 then .infinity true else finite (-3),
    block fun i => if i = 0 then .exceptional .nan else finite (1 / 2)]

/-- `count` blocks of pseudo-random binary32 values from a linear congruential sequence. The
exponents of block `b` are drawn from 24 binades that move up with `b`. -/
def randomBlocks (seed count : Nat) : Array (Array Input) := Id.run do
  let mut state := seed
  let mut blocks := #[]
  for b in [0:count] do
    let mut block := #[]
    for _ in [0:32] do
      state := (state * 6364136223846793005 + 1442695040888963407) % 2 ^ 64
      let bits := state >>> 32
      let exponent : Nat := b * 37 % 200 + (bits >>> 23) % 24
      let magnitude : Rat := ((2 ^ 23 + bits % 2 ^ 23 : Nat) : Rat) * 2 ^ ((exponent : Int) - 149)
      block := block.push (finite (if bits >>> 31 = 1 then -magnitude else magnitude))
    blocks := blocks.push block
  return blocks

/-- Convert `input` under one shape and compare the bytes with FloatLib's `blocks`. -/
def compareConversion (label : String) (shape : LibTorch.MX.Shape) (input : Buffer)
    (overflow : OverflowMode) (chosen : Option (Array Nat)) (blocks : Array Stored) : IO Unit := do
  let t ← LibTorch.MX.quantize input shape overflow (chosen.map bytes)
  let (codes, scales) ← t.download
  let expectedScales := bytes (blocks.map (·.scale))
  let expectedCodes := layOut shape.profile (blocks.flatMap (·.codes))
  for (name, actual, wanted) in
      [("scale", scales, expectedScales), ("code byte", codes, expectedCodes)] do
    unless actual.size = wanted.size do
      fail s!"{label} {repr shape.profile}: {actual.size} {name}s, expected {wanted.size}"
    for i in [0:actual.size] do
      unless actual[i]! = wanted[i]! do
        fail s!"{label} {repr shape.profile}: {name} {i} is {actual[i]!}, FloatLib's {wanted[i]!}"

/-- Compare the conversion of a profile with FloatLib on all the blocks, in rows of one block and of
two, at the scales of §6.3 and at given ones. The blocks of `boundaries` are given the scale 1, at
which each input reaches the element conversion as it is. -/
def checkConversion (profile : Profile) : IO Unit := do
  let atBoundaries := ledBlocks (finite (2 ^ profile.maxPowerExponent)) (boundaries profile)
  let listed := atBoundaries ++ specialBlocks ++ randomBlocks (profile.width + 17) 48
  let blocks := if listed.size % 2 = 0 then listed else listed.push specialBlocks[0]!
  let input ← Buffer.ofFloatArrayIO ⟨blocks.flatMap (·.map expected)⟩
  let modes := if (LibTorch.MX.overflowBound profile).isSome then
    [("SAT", OverflowMode.saturate), ("OVF", .native)] else [("SAT", .saturate)]
  let chosen : Array Nat := (Array.range blocks.size).map fun b =>
    if b < atBoundaries.size then 127 else #[127, 120, 135, 0, 1, 254, 255][b % 7]!
  for (label, overflow) in modes do
    let selected := blocks.map (floatLibBlock profile overflow · none)
    compareConversion label (blockRows profile blocks.size) input overflow none selected
    compareConversion s!"{label}, two blocks a row,"
      ⟨profile, blocks.size / 2, 64, by decide, by decide⟩ input overflow none selected
    compareConversion s!"{label} at given scales" (blockRows profile blocks.size) input overflow
      chosen
      ((blocks.zip chosen).map fun (block, scale) => floatLibBlock profile overflow block scale)

/-! ## Refusals, empty tensors, ownership and replay -/

/-- Each refusal of the wrappers and of the native side, beside a valid input. -/
@[no_expose] def checkRefusals : IO Unit := do
  let upload := LibTorch.MX.upload
  let zeros (n : Nat) := bytes (Array.replicate n 0)
  let last (code : Nat) := bytes ((Array.replicate 31 0).push code)
  let e4m3 := blockRows .e4m3 1
  let one := bytes #[127]
  for profile in [Profile.e3m2, .e2m3] do
    discard <| upload (blockRows profile 1) (last 63) one
    for code in [64, 128, 255] do
      Harness.refuses s!"FP6 code {code}" "an FP6 code is at most 63"
        (upload (blockRows profile 1) (last code) one)
  discard <| upload (blockRows .e2m1 1) (zeros 16) one
  Harness.refuses "15 bytes of E2M1 codes" "15 code bytes"
    (upload (blockRows .e2m1 1) (zeros 15) one)
  let t ← upload e4m3 (zeros 32) one
  Harness.refuses "31 bytes of E4M3 codes" "31 code bytes" (upload e4m3 (zeros 31) one)
  Harness.refuses "two scales for one block" "2 scale bytes"
    (upload e4m3 (zeros 32) (bytes #[127, 127]))
  -- The element count is checked before anything is allocated.
  discard <| LibTorch.MX.Shape.count ⟨.e4m3, 2 ^ 27 - 1, 32, by decide, by decide⟩
  Harness.refuses "2^32 elements" "UInt32"
    (LibTorch.MX.Shape.count ⟨.e4m3, 2 ^ 27, 32, by decide, by decide⟩)
  -- Conversion takes the shape's elements in binary32.
  let ones : FloatArray := ⟨Array.replicate 32 1⟩
  let input ← Buffer.ofFloatArrayIO ones
  discard <| LibTorch.MX.quantize input e4m3
  Harness.refuses "a binary64 input" "binary32"
    (do LibTorch.MX.quantize (← Buffer.ofFloatArrayIO ones .float64) e4m3)
  Harness.refuses "32 elements for two blocks" "size is 32"
    (LibTorch.MX.quantize input (blockRows .e4m3 2))
  let freed ← Buffer.ofFloatArrayIO ones
  discard <| Buffer.releaseIO freed
  Harness.refuses "a released input" "size is 0" (LibTorch.MX.quantize freed e4m3)
  Harness.refuses "two given scales for one block" "2 scale bytes"
    (LibTorch.MX.quantize input e4m3 .saturate (bytes #[127, 127]))
  -- The native reader of a buffer of bytes.
  let values ← Buffer.ofConstantIO (LibTorch.MX.elementValues .e4m3)
  let powers ← Buffer.ofConstantIO LibTorch.MX.scaleValues
  let decode (codes scales : Buffer) := LibTorch.MX.decodeRaw codes scales values powers 32 false
  discard <| decode t.codes t.scales
  Harness.refuses "codes in binary32" "expected a buffer of bytes" (decode input t.scales)
  Harness.refuses "32 scale bytes" "number of bytes" (decode t.codes t.codes)
  let short ← Buffer.ofFloatArrayIO ones
  Harness.refuses "a table of 32 elements" "element table"
    (LibTorch.MX.decodeRaw t.codes t.scales short powers 32 false)
  Harness.refuses "a scale table of 32 elements" "scale table"
    (LibTorch.MX.decodeRaw t.codes t.scales values short 32 false)
  Harness.refuses "33 elements" "whole blocks"
    (LibTorch.MX.decodeRaw t.codes t.scales values powers 33 false)
  Harness.refuses "a conversion table of 32 words" "conversion table"
    (LibTorch.MX.quantizeRaw input short short short powers none LibTorch.MX.byteFormat 32 8 false)
  let released ← upload e4m3 (zeros 32) one
  discard <| Buffer.releaseIO released.codes
  Harness.refuses "released codes" "released" (decode released.codes t.scales)

/-- A tensor of no rows uploads, decodes and converts to no elements. -/
def checkEmpty : IO Unit := do
  for profile in [Profile.e4m3, .e2m1] do
    let t ← LibTorch.MX.upload (blockRows profile 0) .empty .empty
    let values ← t.decode
    let (codes, scales) ← (← LibTorch.MX.quantize values (blockRows profile 0)).download
    unless (← Buffer.toFloatArrayIO values).size = 0 && codes.size = 0 && scales.size = 0 do
      fail s!"an empty {repr profile} tensor has elements"

/-- Decode, and convert the result back at the scales of §6.3 or at given ones. -/
def recode (t : LibTorch.MX.Tensor) (scales : Option ByteArray := none) :
    IO LibTorch.MX.Tensor := do
  LibTorch.MX.quantize (← t.decode) t.shape .saturate scales

/-- The bytes of an upload come back from its download. -/
def checkRoundTrip : IO Unit := do
  for profile in profiles do
    let codes := layOut profile (everyCode profile)
    let scales := bytes ((Array.range 8).map (· * 53 % 256))
    let t ← LibTorch.MX.upload (blockRows profile 8) codes scales
    discard <| recode t
    let (codesBack, scalesBack) ← t.download
    unless codesBack = codes && scalesBack = scales do
      fail s!"{repr profile}: the download differs from the upload"

/-- Every buffer that `checkRoundTrip` makes, those of a decoding and a conversion included, is
freed. -/
def checkOwnership : IO Unit := do
  let before ← MemoryStats.read
  checkRoundTrip
  let after ← MemoryStats.read
  unless after.wrapperLiveCount = before.wrapperLiveCount && after.liveBytes = before.liveBytes do
    fail s!"{after.wrapperLiveCount} buffers live after the round trips, {before.wrapperLiveCount} \
      before"

/-- Once a process has used a profile, decoding and conversion upload nothing. -/
def checkTraffic (t : LibTorch.MX.Tensor) : IO Unit := do
  discard <| recode t
  let (_, downloaded, uploaded) ← Harness.CUDA.traffic (recode t)
  unless downloaded = 0 && uploaded = 0 do
    fail s!"a repeated call uploads {uploaded} bytes and downloads {downloaded}"

/-- Regions that decode and convert a tensor are replayed as graphs with the bytes of the calls run
one by one. A region that also uploads a tensor and converts at given scales runs call by call with
the bytes of its calls. -/
def checkReplay (t : LibTorch.MX.Tensor) : IO Unit := do
  let wanted ← (← recode t).download
  let replay ← Replay.new
  let launches ← Replay.launches
  let misses ← Replay.misses
  for step in [0:4] do
    replay.begin
    let result ← recode t
    discard <| replay.finish
    unless (← result.download) == wanted do fail s!"region {step} differs from its calls"
  unless launches < (← Replay.launches) && (← Replay.misses) = misses do
    fail "the regions were not replayed"
  let (codes, scales) ← t.download
  let evenScales := bytes (Array.replicate t.shape.blocks 128)
  let atGiven ← (← recode t evenScales).download
  let uploading ← Replay.new
  for step in [0:3] do
    uploading.begin
    let result ← recode (← LibTorch.MX.upload t.shape codes scales) evenScales
    discard <| uploading.finish
    unless (← result.download) == atGiven do fail s!"uploading region {step} differs"

/-- The checks of OCP MX tensors. -/
def run : IO Unit := do
  IO.println "=== CUDA kernel coverage: OCP MX ==="
  checkOwnership
  for profile in profiles do
    checkDecode profile
    checkConversion profile
  checkRefusals
  checkEmpty
  for profile in [Profile.e4m3, .e2m1] do
    let t ← LibTorch.MX.upload (blockRows profile 8) (layOut profile (everyCode profile))
      (bytes ((Array.range 8).map (· + 124)))
    checkTraffic t
    checkReplay t

end MX
end CUDA
end TorchLeanTest
