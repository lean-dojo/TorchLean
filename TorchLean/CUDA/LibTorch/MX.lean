/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import FloatLib.Floats.Formats.IEEE754.Native
public import FloatLib.Floats.Formats.OCP.MX.Standard.Runtime
public import TorchLean.CUDA.LibTorch.Buffer

/-!
# OCP MX tensors on the GPU

Tensors in the six concrete formats of the OCP *Microscaling Formats (MX) Specification* 1.0 (E5M2,
E4M3, E3M2, E2M3, E2M1 and INT8), held in device memory in their stored size, with the conversions
to and from binary32. FloatLib's `FloatLib.Floats.Formats.OCP.MX.Standard` is their semantics: a
block is 32 elements that share one E8M0 scale, a power of two.

A tensor here is a row-major matrix of `rows × columns` elements, blocked by 32 consecutive
elements along each row, so `columns` is a positive multiple of 32 (the specification pads a
shorter row, §6.2). The specification leaves the byte layout open (§5.1). Here a code takes one
byte, except E2M1, two to a byte with element 0 in the low four bits. An FP6 code is in its byte's
low six bits, and the top two are zero. The scales take one byte per block.

`Tensor.decode` multiplies each element's binary32 value by its block's power of two, once. The
product is exact when the value is within binary32's finite range, subnormals included: it has at
most 7 significant bits and is a multiple of `2 ^ (-143)`. Beyond that range it overflows to an
infinity, where FloatLib keeps the exact rational. `quantize` converts binary32 values at the scales
of §6.3 or at given ones.

## What Lean computes and what the native side does

The element rules come from FloatLib as tables: the value of each code, the power of two of each
scale code, and FloatLib's own `Element.quantize` as a step function (`Conversion`). The native side
(`csrc/libtorch/mx.cpp`) looks values up, and implements the rest itself: the byte layout, the scale
selection of §6.3 with its clamp at `2 ^ (-127)`, and the NaN block. The CUDA check
(`TorchLeanTest/CUDA/MX.lean`) compares both operations with FloatLib. The tables are uploaded
through the device cache of constants (`Buffer.ofConstantIO`), so outside a replay region a call
sends none that is still cached.

Reference: OCP Microscaling Formats (MX) Specification v1.0, §§5.1-5.4 and 6.2-6.3,
<https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf>.
-/

@[expose] public section

namespace TorchLean
namespace LibTorch
namespace MX

open FloatLib.Floats (Binary64 ExecFloat.Binary.ofModel ExecFloat.Binary.toFloat)
open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat Model)
open FloatLib.Floats.Formats.OCP.MX (E8M0)
open FloatLib.Floats.Formats.OCP.MX.Standard
open FloatLib.Numerics (NumericalValue OverflowMode SignedRat)

/-- A row-major `rows × columns` matrix of MX elements of one profile, blocked by 32 along each
row. -/
structure Shape where
  /-- The element format of every block. -/
  profile : Profile
  /-- The number of rows. Zero gives an empty tensor. -/
  rows : Nat
  /-- The number of elements per row. -/
  columns : Nat
  /-- A row has at least one block. -/
  columns_pos : 0 < columns
  /-- A row is whole blocks. -/
  columns_dvd : 32 ∣ columns

namespace Shape

/-- The number of elements. -/
def elements (s : Shape) : Nat := s.rows * s.columns

/-- The number of blocks, one scale byte each. -/
def blocks (s : Shape) : Nat := s.elements / 32

/-- Whether two codes share a byte, as the four-bit codes of E2M1 do. -/
def packed (s : Shape) : Bool := s.profile = .e2m1

/-- The number of bytes that hold the element codes. -/
def codeBytes (s : Shape) : Nat := if s.packed then s.elements / 2 else s.elements

/-- The elements are whole blocks. -/
theorem dvd_elements (s : Shape) : 32 ∣ s.elements :=
  Nat.dvd_mul_left_of_dvd s.columns_dvd _

/-- The scales cover the elements exactly. -/
theorem blocks_mul (s : Shape) : s.blocks * 32 = s.elements :=
  Nat.div_mul_cancel s.dvd_elements

/-- Packed codes fill their bytes exactly. -/
theorem codeBytes_mul_of_packed (s : Shape) (h : s.packed = true) :
    s.codeBytes * 2 = s.elements := by
  simp only [codeBytes, h, ite_true]
  exact Nat.div_mul_cancel (Nat.dvd_trans (by decide) s.dvd_elements)

/-- Other codes take a byte each. -/
theorem codeBytes_of_not_packed (s : Shape) (h : s.packed = false) :
    s.codeBytes = s.elements := by
  simp [codeBytes, h]

end Shape

/-! ## The tables of the element and scale formats -/

/-- A signed rational as a `Float`, by FloatLib's conversion to binary64, keeping the sign of a
zero. Every value the tables hold converts exactly. -/
private def toFloat (value : SignedRat) : Float :=
  ExecFloat.Binary.toFloat (ExecFloat.Binary.ofModel
    (if value.value = 0 then Model.zero .binary64 value.negative
      else Model.ofRat .binary64 value.value) : Binary64)

/-- The value of an element or a scale as a `Float`, `±∞` and NaN included. -/
private def observationToFloat : NumericalValue SignedRat → Float
  | .finite value => toFloat value
  | .infinity negative => if negative then -1.0 / 0.0 else 1.0 / 0.0
  | .exceptional _ => 0.0 / 0.0

/-- The value of each code of a profile, by code. -/
@[no_expose] def elementValues (profile : Profile) : FloatArray :=
  ⟨(Array.range (2 ^ profile.width)).map fun code =>
    observationToFloat (Element.decode (profile := profile) (BitVec.ofNat profile.width code))⟩

/-- The power of two of each E8M0 code, `2 ^ (code - 127)`, and NaN for code 255. -/
@[no_expose] def scaleValues : FloatArray :=
  ⟨(Array.range 256).map fun code =>
    match (E8M0.ofNatBits code).exponent? with
    | some exponent => toFloat (SignedRat.ofRat (2 ^ exponent))
    | none => 0.0 / 0.0⟩

/-- The magnitude past which an FP8 element overflows under OVF, and whether that magnitude itself
does. The other profiles saturate in both modes. -/
def overflowBound : Profile → Option (Rat × Bool)
  | .e4m3 => some (464, false)
  | .e5m2 => some (61440, true)
  | _ => none

/-- `overflowBound` is the overflow test of FloatLib's conversion to FP8. -/
theorem roundsOut_eq_of_overflowBound {profile : Profile} {bound : Rat} {inclusive : Bool}
    (h : overflowBound profile = some (bound, inclusive)) (x : Rat) :
    Element.roundsOut profile x =
      if inclusive then decide (bound ≤ |x|) else decide (bound < |x|) := by
  cases profile <;> simp_all [overflowBound, Element.roundsOut]

/-- FloatLib's conversion to an element, `Element.quantize`, as a step function for each sign bit.
For one sign bit it changes only at the midpoints between neighbouring element values and at
`overflowBound`, which the CUDA check tests and nothing proves. With `n` breakpoints it
takes `2 * n + 1` words: entry `2 * i` is the word below breakpoint `i` and above the one before it,
and entry `2 * i + 1` the word at breakpoint `i`. So the index of an input's word is the number of
breakpoints below it plus the number of those at most it. -/
structure Conversion where
  /-- The breakpoints, increasing. -/
  breakpoints : FloatArray
  /-- The words for an input whose sign bit is clear. -/
  positive : FloatArray
  /-- The words for an input whose sign bit is set. They differ from `positive` at zero alone. -/
  negative : FloatArray

/-- The breakpoints of a profile's conversion as rationals, increasing. -/
def breakpoints (profile : Profile) : Array Rat :=
  let values := ((Element.candidates profile).map (·.2)).mergeSort (· ≤ ·) |>.eraseReps
  let midpoints := (values.zip values.tail).map fun (low, high) => (low + high) / 2
  let bounds := (overflowBound profile).elim [] fun (bound, _) => [-bound, bound]
  (midpoints ++ bounds).mergeSort (· ≤ ·) |>.eraseReps.toArray

/-- An input for each entry of a `Conversion`: each breakpoint, a point between each two
neighbours, and one beyond each end. -/
private def representatives (breakpoints : Array Rat) : Array Rat :=
  (Array.range (2 * breakpoints.size + 1)).map fun entry =>
    let i := entry / 2
    if entry % 2 = 1 then breakpoints[i]!
    else if i = 0 then breakpoints[0]! - 1
    else if i = breakpoints.size then breakpoints[i - 1]! + 1
    else (breakpoints[i - 1]! + breakpoints[i]!) / 2

/-- The conversion table of a profile, from `Element.quantize` at `representatives`. -/
@[no_expose] def conversion (profile : Profile) (overflow : OverflowMode) : Conversion :=
  let points := breakpoints profile
  let words (negative : Bool) : FloatArray :=
    ⟨(representatives points).map fun value =>
      let input := if value = 0 ∧ negative then SignedRat.negZero else SignedRat.ofRat value
      (Element.quantize profile (.finite input) overflow).toNat.toFloat⟩
  { breakpoints := ⟨points.map fun value => toFloat (SignedRat.ofRat value)⟩
    positive := words false
    negative := words true }

/-- The tables of one profile, each computed at its first use. -/
private structure Tables where
  /-- `elementValues`. -/
  values : Thunk FloatArray
  /-- `conversion` under SAT. -/
  saturating : Thunk Conversion
  /-- `conversion` under OVF. -/
  overflowing : Thunk Conversion

/-- The tables of a profile, not yet computed. -/
private def Tables.of (profile : Profile) : Tables where
  values := .mk fun _ => elementValues profile
  saturating := .mk fun _ => conversion profile .saturate
  overflowing := .mk fun _ => conversion profile .native

@[no_expose] private def e5m2Tables : Tables := .of .e5m2
@[no_expose] private def e4m3Tables : Tables := .of .e4m3
@[no_expose] private def e3m2Tables : Tables := .of .e3m2
@[no_expose] private def e2m3Tables : Tables := .of .e2m3
@[no_expose] private def e2m1Tables : Tables := .of .e2m1
@[no_expose] private def int8Tables : Tables := .of .int8
@[no_expose] private def scaleTable : Thunk FloatArray := .mk fun _ => scaleValues

/-- The tables of a profile, which the process computes once. -/
@[no_expose] private def tables : Profile → Tables
  | .e5m2 => e5m2Tables
  | .e4m3 => e4m3Tables
  | .e3m2 => e3m2Tables
  | .e2m3 => e2m3Tables
  | .e2m1 => e2m1Tables
  | .int8 => int8Tables

/-! ## Tensors -/

/-- The descriptor of the buffers of codes and scales. It says that their words are bytes and
nothing of what the bytes mean, which is the tensor's profile. -/
private def byteFormat : FloatFormat := .e4m3

/-- An MX tensor in device memory. Its buffers hold bytes, not scalars of `byteFormat`, so they are
private: no operation on encoded buffers may read them. -/
structure Tensor where
  private mk ::
  /-- The profile and the matrix shape. -/
  shape : Shape
  private codes : Buffer
  private scales : Buffer

@[never_extract, extern "torchlean_mx_decode_io"]
private opaque decodeRaw (codes scales values powers : @& Buffer) (elements : UInt32)
    (packed : Bool) : IO Buffer

@[never_extract, extern "torchlean_mx_quantize_io"]
private opaque quantizeRaw (input breakpoints positive negative powers : @& Buffer)
    (given : @& Option Buffer) (format : @& FloatFormat) (elements : UInt32) (maxPower : UInt8)
    (packed : Bool) : IO (Buffer × Buffer)

/-- The number of elements as the native ABI takes it, or an error when it passes a buffer's
`UInt32` size. -/
private def Shape.count (s : Shape) : IO UInt32 := do
  unless s.elements < 2 ^ 32 do
    throw <| IO.userError s!"MX: {s.elements} elements exceed a buffer's UInt32 size"
  pure s.elements.toUInt32

/-- The scale bytes of a shape on the selected device, or an error when their number is not
`Shape.blocks`. -/
private def uploadScales (s : Shape) (scales : ByteArray) : IO Buffer := do
  unless scales.size = s.blocks do
    throw <| IO.userError s!"MX: {scales.size} scale bytes, the shape needs {s.blocks}"
  Buffer.ofEncodedIO scales byteFormat 1

/-- Upload codes and scales in the layout of the module header to the selected device. There must be
`Shape.codeBytes` and `Shape.blocks` of them, and an FP6 code must leave the top two bits of its
byte clear. Anything else is an `IO` error. -/
@[no_expose] def upload (s : Shape) (codes scales : ByteArray) : IO Tensor := do
  discard s.count
  unless codes.size = s.codeBytes do
    throw <| IO.userError s!"MX: {codes.size} code bytes, the shape needs {s.codeBytes}"
  if s.profile.width = 6 then
    if let some i := codes.findIdx? (64 ≤ ·) then
      throw <| IO.userError s!"MX: byte {i} is {codes[i]!}, and an FP6 code is at most 63"
  let scales ← uploadScales s scales
  pure ⟨s, ← Buffer.ofEncodedIO codes byteFormat 1, scales⟩

/-- The codes and scales, in the layout `upload` takes. -/
@[no_expose] def Tensor.download (t : Tensor) : IO (ByteArray × ByteArray) := do
  pure (← Buffer.toEncodedIO t.codes, ← Buffer.toEncodedIO t.scales)

/-- Decode to a binary32 buffer of the `rows * columns` elements in row-major order, on the tensor's
device. A value within binary32's finite range is exact, one beyond it is `±∞`, and a block whose
scale is NaN is all NaN. Beside its result the call holds a 32-bit index and a binary32 value for
each element on the device. -/
@[no_expose] def Tensor.decode (t : Tensor) : IO Buffer := do
  let count ← t.shape.count
  withDevice (Buffer.device t.codes) do
    let values ← Buffer.ofConstantIO (tables t.shape.profile).values.get
    let powers ← Buffer.ofConstantIO scaleTable.get
    decodeRaw t.codes t.scales values powers count t.shape.packed

/-- Convert a binary32 buffer of the shape's elements in row-major order, on its device, as
FloatLib's `Element.quantize` converts each element divided by its block's scale. The scales are
those of §6.3, or `scales`, one E8M0 byte per block. `overflow` chooses between SAT and OVF for FP8,
and the other profiles always saturate. A block with an element that is not finite, or with the NaN
scale 255, becomes the NaN block: scale 255 and codes 0. The conversion works in binary64, where
each division by a scale is exact, and holds several binary64 values for each element on the device
during the call. -/
@[no_expose] def quantize (input : Buffer) (s : Shape) (overflow : OverflowMode := .saturate)
    (scales : Option ByteArray := none) : IO Tensor := do
  let count ← s.count
  -- A released buffer has size 0, and reading its device would end the process.
  let size ← Buffer.sizeIO input
  unless size = count do
    throw <| IO.userError s!"MX: the input's size is {size}, the shape has {count} elements"
  withDevice (Buffer.device input) do
    let table := match overflow with
      | .saturate => (tables s.profile).saturating.get
      | .native => (tables s.profile).overflowing.get
    let given ← scales.mapM (uploadScales s)
    let (codes, scales) ← quantizeRaw input
      (← Buffer.ofConstantIO table.breakpoints .float64)
      (← Buffer.ofConstantIO table.positive .float64)
      (← Buffer.ofConstantIO table.negative .float64)
      (← Buffer.ofConstantIO scaleTable.get .float64)
      given byteFormat count s.profile.maxPowerExponent.toNat.toUInt8 s.packed
    pure ⟨s, codes, scales⟩

end MX
end LibTorch
end TorchLean
