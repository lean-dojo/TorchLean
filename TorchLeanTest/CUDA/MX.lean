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

The operations of `TorchLean.CUDA.LibTorch.MX` against FloatLib's `OCP.MX.Standard`.

* Decoding: every code of every profile, at the scale codes 0, 1, 126, 127, 128, 254 and 255, in
  tensors whose blocks have different scales. The
  result has the bits of FloatLib's exact value, the sign of a zero included, `±∞` where that value
  is beyond binary32's finite range, and NaN where it is NaN.
* Refusals: invalid inputs beside valid ones. The native checks that the Lean
  wrappers make first are reached through the private declarations.
* An empty tensor, the bytes of an upload after its download, and the ownership counters.
* The tables stay on the device: a repeated call uploads nothing.
* Replay: a decoding replayed as a graph gives the bits of the same call run alone.
-/

@[expose] public section

namespace TorchLeanTest
open TorchLean
namespace CUDA
namespace MX

open FloatLib.Floats.Formats
open FloatLib.Floats.Formats.OCP.MX (E8M0)
open FloatLib.Floats.Formats.OCP.MX.Standard
open FloatLib.Numerics (NumericalValue SignedRat)
open LibTorch

/-- The value of an element. -/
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
  let ones : FloatArray := ⟨Array.replicate 32 1⟩
  let input ← Buffer.ofFloatArrayIO ones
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
  let released ← upload e4m3 (zeros 32) one
  discard <| Buffer.releaseIO released.codes
  Harness.refuses "released codes" "released" (decode released.codes t.scales)

/-- A tensor of no rows uploads and decodes to no elements. -/
def checkEmpty : IO Unit := do
  for profile in [Profile.e4m3, .e2m1] do
    let t ← LibTorch.MX.upload (blockRows profile 0) .empty .empty
    let (codes, scales) ← t.download
    unless (← Buffer.toFloatArrayIO (← t.decode)).size = 0 && codes.size = 0 && scales.size = 0 do
      fail s!"an empty {repr profile} tensor has elements"

/-- The bytes of an upload come back from its download. -/
def checkRoundTrip : IO Unit := do
  for profile in profiles do
    let codes := layOut profile (everyCode profile)
    let scales := bytes ((Array.range 8).map (· * 53 % 256))
    let t ← LibTorch.MX.upload (blockRows profile 8) codes scales
    discard <| t.decode
    let (codesBack, scalesBack) ← t.download
    unless codesBack = codes && scalesBack = scales do
      fail s!"{repr profile}: the download differs from the upload"

/-- Every buffer that `checkRoundTrip` makes, that of a decoding included, is freed. -/
def checkOwnership : IO Unit := do
  let before ← MemoryStats.read
  checkRoundTrip
  let after ← MemoryStats.read
  unless after.wrapperLiveCount = before.wrapperLiveCount && after.liveBytes = before.liveBytes do
    fail s!"{after.wrapperLiveCount} buffers live after the round trips, {before.wrapperLiveCount} \
      before"

/-- Once a process has used a profile, decoding uploads nothing. -/
def checkTraffic (t : LibTorch.MX.Tensor) : IO Unit := do
  discard <| t.decode
  let (_, downloaded, uploaded) ← Harness.CUDA.traffic t.decode
  unless downloaded = 0 && uploaded = 0 do
    fail s!"a repeated call uploads {uploaded} bytes and downloads {downloaded}"

/-- The bits of a buffer's values. -/
def bits (b : Buffer) : IO (Array UInt64) := do
  pure ((← Buffer.toFloatArrayIO b).data.map (·.toBits))

/-- Regions that decode a tensor are replayed as graphs with the bits of the call run alone. A
region that also uploads a tensor runs call by call with the same bits. -/
def checkReplay (t : LibTorch.MX.Tensor) : IO Unit := do
  let wanted ← bits (← t.decode)
  let replay ← Replay.new
  let launches ← Replay.launches
  let misses ← Replay.misses
  for step in [0:4] do
    replay.begin
    let result ← t.decode
    discard <| replay.finish
    unless (← bits result) == wanted do fail s!"region {step} differs from its call"
  unless launches < (← Replay.launches) && (← Replay.misses) = misses do
    fail "the regions were not replayed"
  let (codes, scales) ← t.download
  let uploading ← Replay.new
  for step in [0:3] do
    uploading.begin
    let result ← (← LibTorch.MX.upload t.shape codes scales).decode
    discard <| uploading.finish
    unless (← bits result) == wanted do fail s!"uploading region {step} differs"

/-- The checks of OCP MX tensors. -/
def run : IO Unit := do
  IO.println "=== CUDA kernel coverage: OCP MX ==="
  checkOwnership
  for profile in profiles do
    checkDecode profile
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
