/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public meta import TorchLean.Tensor.Einops.Elab.Einsum
public meta import TorchLean.Tensor.Einops.Elab.Pack
public meta import TorchLean.Tensor.Literal
public meta import TorchLean.Tensor.Einops.Elab.Transform
public meta import TorchLean.Tensor.Tactic.Einops.Report
public meta import TorchLean.Tensor.Layers.Linear
public import TorchLean.Tensor.Einops.Elab.Syntax
public import TorchLean.Tensor.Literal
public import TorchLean.Tensor.Einops.Lowering.Pack.Index
public import TorchLean.Tensor.Einops.Lowering.Pack
public import TorchLean.Tensor.Einops.Lowering.TransformFusion
public import TorchLean.Tensor.ConfiguredBinary
public meta import TorchLean.Tensor.ConfiguredBinary
public import TorchLean.Tensor.LinearAlgebra
public meta import TorchLean.Tensor.LinearAlgebra
public import TorchLean.Tensor.Native.Construction
public import TorchLean.Tensor.Native.Transpose
public import TorchLean.Tensor.Operations
public meta import TorchLean.Tensor.Operations
public import TorchLean.Tensor.ShapeErasure
public meta import TorchLean.Tensor.ShapeErasure
public import TorchLean.Tensor.Tactic.Init
public import TorchLeanTest.Harness

/-!
# Tensor operations through the C kernels

The packed `Float` arithmetic of `csrc/cpu/torchlean_tensor.c`, the tagged entry point
`torchlean_float_array_binary` and the fused `UInt8` and `Float` additions, produces the same bits
as the host's scalar IEEE operations, signed zeros, infinities and NaNs included. `rearrange` keeps
every element through the tiled transposes `torchlean_float_array_transpose2d` and
`torchlean_array_transpose2d`, also on empty shapes with `2 ^ 60` rows and after 1000 square
transposes, and a leading `expand` copies its source with `torchlean_float_array_append_slice`.
On rectangles with partial tiles of 16 and of 8 entries, the packed transpose and the moved and
retained transposes of boxed entries agree bit for bit with the definitions
`Native.floatBufferTranspose2D` and `Native.arrayBufferTranspose2D`, and a retained
source keeps its entries.

`cartesianProd [2, 3, 4]` has the 24 points of three vectors in row-major order, row `r` holding
entry `r / 12`, `r / 4 % 3` and `r % 4` of them, and an empty vector gives no points.

`linspace` with one infinite endpoint is that infinity at every interior point, in the binary format
`Tiny` of three exponent and two fraction bits, whose smallest subnormal is `2 ^ -4`. Over `34`
points the weight `1 / 33` of the second point rounds to `0` beside `32 / 33`, which rounds to `1`,
so the weighted form `s * lower + t * upper` would give `0 * (+∞)` there, and symmetrically at the
next to last point of `linspace (-∞) 0 34`. Opposite infinities give NaN at the interior points.

`Tensor.qr` factors the binary32 `1 × 1` matrices `[2 ^ 100]` and `[2 ^ -100]` exactly, as
`Q = [1]` and `R = A`: the norm is scaled by the largest magnitude before squaring. Taking the
square root of the square directly would give `+∞` and `0`, and so the wrong factors `Q = [0]` with
`R = [+∞]` and `Q = R = [0]`. On a
wide `2 × 3` matrix its reduced factors are `2 × 2` and `2 × 3` and its `.sameShape` factors
`2 × 3` and `3 × 3`, with a zero last column of `Q` and zero last row of `R`; on a tall matrix
whose second column is twice the first, the second column of `Q` and row of `R` are zero.
-/

@[expose] public section

namespace TorchLeanTest.Tensor.Operations
open TorchLean

open TorchLean.Tensor
open scoped TorchLean.Einops
open TorchLeanTest.Harness (expect)

/-- The `Float` matrix `[[1, 2], [3, 4]]`, transposed by `checkPackedTransposes`. -/
def floatMatrix : Tensor Float [2, 2] :=
  [[1.0, 2.0], [3.0, 4.0]]

/-- Packed native loops must retain scalar IEEE behavior, including signed zeros and NaNs. -/
def checkNativeArithmetic : IO Unit := do
  let positiveZero := Float.ofBits 0x0000000000000000
  let negativeZero := Float.ofBits 0x8000000000000000
  let positiveInfinity := Float.ofBits 0x7ff0000000000000
  let negativeInfinity := Float.ofBits 0xfff0000000000000
  let quietNaN := Float.ofBits 0x7ff8000000000042
  let specialLeft : Tensor Float [6] :=
    [positiveZero, negativeZero, positiveInfinity, negativeInfinity,
      quietNaN, 1.5]
  let specialRight : Tensor Float [6] :=
    [negativeZero, negativeZero, 1.0, positiveInfinity, 2.0, -0.5]
  let expectedSpecialBits :=
    #[positiveZero + negativeZero, negativeZero + negativeZero,
      positiveInfinity + 1.0, negativeInfinity + positiveInfinity,
      quietNaN + 2.0, 1.5 + -0.5].map Float.toBits
  let actualSpecialBits :=
    (Tensor.to (Tensor.add specialLeft specialRight : Tensor Float [6]) (Array Float)).map
      Float.toBits
  expect "native Float addition preserves scalar IEEE bit behavior"
    (actualSpecialBits == expectedSpecialBits)
  expect "Float tensor `+` on one element type has the scalar IEEE bits"
    ((Tensor.to (specialLeft + specialRight) (Array Float)).map Float.toBits ==
      expectedSpecialBits)

  let expectedSubBits :=
    #[positiveZero - negativeZero, negativeZero - negativeZero,
      positiveInfinity - 1.0, negativeInfinity - positiveInfinity,
      quietNaN - 2.0, 1.5 - -0.5].map Float.toBits
  let actualSubBits :=
    (Tensor.to (Tensor.sub specialLeft specialRight : Tensor Float [6]) (Array Float)).map
      Float.toBits
  expect "native Float subtraction preserves scalar IEEE bit behavior"
    (actualSubBits == expectedSubBits)
  expect "Float tensor `-` on one element type has the scalar IEEE bits"
    ((Tensor.to (specialLeft - specialRight) (Array Float)).map Float.toBits ==
      expectedSubBits)
  let expectedMulBits :=
    #[positiveZero * negativeZero, negativeZero * negativeZero,
      positiveInfinity * 1.0, negativeInfinity * positiveInfinity,
      quietNaN * 2.0, 1.5 * -0.5].map Float.toBits
  let actualMulBits :=
    (Tensor.to (Tensor.mul specialLeft specialRight : Tensor Float [6]) (Array Float)).map
      Float.toBits
  expect "native Float multiplication preserves scalar IEEE bit behavior"
    (actualMulBits == expectedMulBits)
  expect "Float tensor `*` on one element type has the scalar IEEE bits"
    ((Tensor.to (specialLeft * specialRight) (Array Float)).map Float.toBits ==
      expectedMulBits)
  let expectedDivBits :=
    #[positiveZero / negativeZero, negativeZero / negativeZero,
      positiveInfinity / 1.0, negativeInfinity / positiveInfinity,
      quietNaN / 2.0, 1.5 / -0.5].map Float.toBits
  let actualDivBits :=
    (Tensor.to (Tensor.div specialLeft specialRight : Tensor Float [6]) (Array Float)).map
      Float.toBits
  expect "native Float division preserves scalar IEEE bit behavior"
    (actualDivBits == expectedDivBits)
  expect "Float tensor `/` on one element type has the scalar IEEE bits"
    ((Tensor.to (specialLeft / specialRight) (Array Float)).map Float.toBits ==
      expectedDivBits)
  -- With `eps := some 0.5` every divisor is shifted first, so `-0.5` becomes the zero divisor `+0`.
  let shift : Float := 0.5
  let expectedShiftedDivBits :=
    #[positiveZero / (negativeZero + shift), negativeZero / (negativeZero + shift),
      positiveInfinity / (1.0 + shift), negativeInfinity / (positiveInfinity + shift),
      quietNaN / (2.0 + shift), 1.5 / (-0.5 + shift)].map Float.toBits
  expect "Float division with a divisor shift divides by the shifted divisor"
    ((Tensor.to (Tensor.div specialLeft specialRight (some shift) : Tensor Float [6])
      (Array Float)).map Float.toBits == expectedShiftedDivBits)

  let mixedBytes : Tensor UInt8 [6] := [0, 1, 2, 3, 4, 255]
  let mixedFloats : Tensor Float [6] :=
    [negativeZero, positiveInfinity, negativeInfinity, quietNaN, -4.0, 0.5]
  let expectedByteFloatBits :=
    #[(0 : UInt8).toFloat + negativeZero,
      (1 : UInt8).toFloat + positiveInfinity,
      (2 : UInt8).toFloat + negativeInfinity,
      (3 : UInt8).toFloat + quietNaN,
      (4 : UInt8).toFloat + -4.0,
      (255 : UInt8).toFloat + 0.5].map Float.toBits
  let actualByteFloatBits :=
    (Tensor.to (mixedBytes + mixedFloats) (Array Float)).map Float.toBits
  expect "native UInt8 + Float preserves promoted scalar IEEE bit behavior"
    (actualByteFloatBits == expectedByteFloatBits)
  let expectedFloatByteBits :=
    #[negativeZero + (0 : UInt8).toFloat,
      positiveInfinity + (1 : UInt8).toFloat,
      negativeInfinity + (2 : UInt8).toFloat,
      quietNaN + (3 : UInt8).toFloat,
      -4.0 + (4 : UInt8).toFloat,
      0.5 + (255 : UInt8).toFloat].map Float.toBits
  let actualFloatByteBits :=
    (Tensor.to (mixedFloats + mixedBytes) (Array Float)).map Float.toBits
  expect "native Float + UInt8 preserves promoted scalar IEEE bit behavior"
    (actualFloatByteBits == expectedFloatByteBits)

/-- `rearrange` transposes square, rectangular and empty `Float` matrices, rectangular `UInt8` and
`Float32` ones, and `Float` and `Nat` matrices with `2 ^ 60` rows and no column. -/
def checkPackedTransposes : IO Unit := do
  let transposed : Tensor Float [2, 2] :=
    rearrange floatMatrix "row column -> column row"
  expect "rearrange materializes row-major transpose"
    (transposed.to (Array Float) == #[1.0, 3.0, 2.0, 4.0])

  let rectangular : Tensor Float [2, 3] :=
    [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
  let rectangularTranspose : Tensor Float [3, 2] :=
    rearrange rectangular "row column -> column row"
  expect "packed rearrange transposes rectangular matrices"
    (rectangularTranspose.to (Array Float) ==
      #[1.0, 4.0, 2.0, 5.0, 3.0, 6.0])

  let emptyRows : Tensor Float [0, 3] :=
    Tensor.ofFlatFn fun _ => 0.0
  let emptyRowsTranspose : Tensor Float [3, 0] :=
    rearrange emptyRows "row column -> column row"
  expect "packed rearrange preserves empty rectangular tensors"
    (emptyRowsTranspose.to (Array Float)).isEmpty

  -- A zero column count must not traverse the potentially enormous row axis.
  let emptyColumns : Tensor Float [2 ^ 60, 0] :=
    Tensor.ofFlatFn fun _ => 0.0
  let emptyColumnsTranspose : Tensor Float [0, 2 ^ 60] :=
    rearrange emptyColumns "row column -> column row"
  expect "packed transpose skips enormous empty row axes"
    (emptyColumnsTranspose.to (Array Float)).isEmpty
  let emptyBoxedColumns : Tensor Nat [2 ^ 60, 0] :=
    Tensor.ofFlatFn fun _ => 0
  let emptyBoxedTranspose : Tensor Nat [0, 2 ^ 60] :=
    rearrange emptyBoxedColumns "row column -> column row"
  expect "boxed transpose skips enormous empty row axes"
    (emptyBoxedTranspose.to (Array Nat)).isEmpty

  let bytesMatrix : Tensor UInt8 [2, 3] :=
    [[1, 2, 3], [4, 5, 6]]
  let bytesTranspose : Tensor UInt8 [3, 2] :=
    rearrange bytesMatrix "row column -> column row"
  expect "generic packed-byte rearrange remains correct"
    (bytesTranspose.to (Array UInt8) == #[1, 4, 2, 5, 3, 6])

  let binary32Input : Tensor Float32 [2, 3] :=
    Tensor.ofFlatFn fun ⟨index, _⟩ =>
      (Float.ofNat (index + 1)).toFloat32
  let binary32Transposed : Tensor Float32 [3, 2] :=
    rearrange binary32Input "row column -> column row"
  expect "Float32 rearrange remains correct"
    ((binary32Transposed.to (Array Float32)).map (Float32.toFloat ·) ==
      #[1.0, 4.0, 2.0, 5.0, 3.0, 6.0])

/-- `rearrange` keeps every entry of boxed `Rat` and `ComplexScalar Float` matrices through one
transpose and 1000 transposes of a `16 × 16` matrix, and of a `ComplexScalar Float` matrix through
a round trip. -/
def checkBoxedTransposes : IO Unit := do
  let rationalMatrix : Tensor Rat [2, 3] :=
    [[1, 2, 3], [4, 5, 6]]
  let rationalTranspose : Tensor Rat [3, 2] :=
    rearrange rationalMatrix "row column -> column row"
  expect "exact rational rearrange remains correct"
    (rationalTranspose.to (Array Rat) == #[1, 4, 2, 5, 3, 6])

  let complexRectangular : Tensor (ComplexScalar Float) [2, 3] :=
    Tensor.ofFlatFn fun ⟨index, _⟩ =>
      { re := Float.ofNat (index + 1), im := Float.ofNat (index + 7) }
  let complexTranspose : Tensor (ComplexScalar Float) [3, 2] :=
    rearrange complexRectangular "row column -> column row"
  expect "boxed complex rearrange remains correct"
    (complexTranspose.to (Array (ComplexScalar Float)) ==
      #[{ re := 1.0, im := 7.0 }, { re := 4.0, im := 10.0 },
        { re := 2.0, im := 8.0 }, { re := 5.0, im := 11.0 },
        { re := 3.0, im := 9.0 }, { re := 6.0, im := 12.0 }])

  let complexRoundTrip : Tensor (ComplexScalar Float) [2, 3] :=
    rearrange
      (rearrange complexRectangular "row column -> column row")
      "column row -> row column"
  expect "owned rectangular complex transposes transfer every element safely"
    (complexRoundTrip.to (Array (ComplexScalar Float)) ==
      complexRectangular.to (Array (ComplexScalar Float)))

  let mut complexSquare : Tensor (ComplexScalar Float) [16, 16] :=
    Tensor.ofFlatFn fun ⟨index, _⟩ =>
      { re := Float.ofNat index, im := Float.ofNat (index + 1) }
  for _ in [:1000] do
    complexSquare :=
      rearrange complexSquare "row column -> column row"
  expect "repeated owned square complex transposes preserve all values"
    (complexSquare.to (Array (ComplexScalar Float)) ==
      Array.ofFn (n := 16 * 16) fun index =>
        { re := Float.ofNat index, im := Float.ofNat (index + 1) })

  let mut rationalSquare : Tensor Rat [16, 16] :=
    Tensor.ofFlatFn fun ⟨index, _⟩ =>
      Rat.ofInt (Int.ofNat (index % 31) - 15)
  for _ in [:1000] do
    rationalSquare :=
      rearrange rationalSquare "row column -> column row"
  expect "repeated owned square rational transposes preserve exact values"
    (rationalSquare.to (Array Rat) ==
      Array.ofFn (n := 16 * 16) fun index =>
        Rat.ofInt (Int.ofNat (index % 31) - 15))

/-- The row-major transpose of `source` as `Native.arrayBufferTranspose2D` defines it: entry `o`
of the `columns × rows` result is entry `o / rows + columns * (o % rows)` of the source. -/
def transposeReference {α : Type} [Inhabited α] (source : Array α) (rows columns : Nat) :
    Array α :=
  Array.ofFn fun o : Fin (columns * rows) => source[o.val / rows + columns * (o.val % rows)]!

/-- The entries of a `rows × columns` source: binary64 values with signed zeros, infinities and
NaNs among them, and strings, which are boxed. -/
def tileEntry (rows k : Nat) : Float :=
  match k % 7 with
  | 0 => -0.0
  | 1 => 0.0 / 0.0
  | 2 => -1.0 / 0.0
  | _ => Float.ofNat k / Float.ofNat (rows + 1)

/-- The C transposes on rectangles whose tiles of 16 entries (both sides below 256) and of 8
(a side of 256 or more) end in partial tiles: the packed `Float` transpose, the transpose of an
owned boxed array, which moves its entries, and of a shared one, which retains them, against
`transposeReference`, bit for bit, and the shared source unchanged. -/
def checkTileEdges : IO Unit := do
  for (rows, columns) in [(1, 1), (15, 17), (17, 33), (16, 16), (257, 9), (9, 257), (263, 261),
      (256, 1)] do
    let shape := s!"{rows} × {columns}"
    let values := Array.ofFn (n := rows * columns) fun k => tileEntry rows k.val
    let packed : FloatArray := ⟨values⟩
    if h : packed.data.size = rows * columns then
      let result := Native.floatBufferTranspose2D packed rows columns h
      expect s!"{shape}: the packed transpose differs from its definition"
        (result.data.map Float.toBits == (transposeReference values rows columns).map Float.toBits)
    else expect s!"{shape}: the packed source has the wrong size" false
    let strings := Array.ofFn (n := rows * columns) fun k => s!"entry {k.val}"
    let reference := transposeReference strings rows columns
    -- Built otherwise than `strings`, so that it is a second array, owned by the transpose.
    let owned := (Array.range (rows * columns)).map fun k => s!"entry {k}"
    if h : owned.size = rows * columns then
      expect s!"{shape}: the moved transpose differs from its definition"
        (Native.arrayBufferTranspose2D owned rows columns h == reference)
    else expect s!"{shape}: the owned source has the wrong size" false
    if h : strings.size = rows * columns then
      let result := Native.arrayBufferTranspose2D strings rows columns h
      expect s!"{shape}: the retained transpose differs from its definition" (result == reference)
      expect s!"{shape}: the retained source changed"
        (strings == ((List.range (rows * columns)).map fun k => s!"entry {k}").toArray)
    else expect s!"{shape}: the shared source has the wrong size" false

/-- `expand` repeats a `Float` vector along one or two leading axes and along the grouped axis
`(batch row)`, and a `UInt8` vector along one leading axis. -/
def checkLeadingExpand : IO Unit := do
  let vector : Tensor Float [2] := [1.0, 2.0]
  let repeated : Tensor Float [3, 2] :=
    expand vector "column -> row column" with row := 3
  expect "expand materializes every requested row"
    (repeated.to (Array Float) == #[1.0, 2.0, 1.0, 2.0, 1.0, 2.0])

  let repeatedLeadingAxes : Tensor Float [2, 3, 2] :=
    expand vector "column -> batch row column"
      with batch := 2, row := 3
  expect "expand copies a source buffer across multiple leading axes"
    (repeatedLeadingAxes.to (Array Float) ==
      #[1.0, 2.0, 1.0, 2.0, 1.0, 2.0,
        1.0, 2.0, 1.0, 2.0, 1.0, 2.0])

  let repeatedComposite : Tensor Float [6, 2] :=
    expand vector "column -> (batch row) column"
      with batch := 2, row := 3
  expect "expand preserves contiguous copies through composite output axes"
    (repeatedComposite.to (Array Float) ==
      #[1.0, 2.0, 1.0, 2.0, 1.0, 2.0,
        1.0, 2.0, 1.0, 2.0, 1.0, 2.0])

  let repeatedBytes : Tensor UInt8 [3, 2] :=
    expand ([1, 2] : Tensor UInt8 [2])
      "column -> row column" with row := 3
  expect "leading expand uses packed byte storage"
    (repeatedBytes.to (Array UInt8) == #[1, 2, 1, 2, 1, 2])

/-- Vectors of lengths two, three and four whose entries name their index. -/
def gridA : Tensor Nat [2] := Tensor.ofFn fun i => i.val
def gridB : Tensor Nat [3] := Tensor.ofFn fun i => 10 + i.val
def gridC : Tensor Nat [4] := Tensor.ofFn fun i => 100 + i.val

#guard Tensor.toArray (cartesianProd [2, 3, 4] (gridA, gridB, gridC, ())) ==
  (Array.range 24).flatMap fun r => #[r / 12, 10 + r / 4 % 3, 100 + r % 4]
#guard Tensor.toArray (cartesianProd [2, 0, 4] (gridA, Tensor.ofFn (n := 0) (·.val), gridC, ())) ==
  #[]
#guard Tensor.toArray (cartesianProd [3] (gridB, ())) == #[10, 11, 12]

/-- The binary format of three exponent bits and two fraction bits. -/
abbrev Tiny := FloatLib.Floats.ExecFloat.Binary (exponentBits := 3) (fractionBits := 2)

/-- The bit patterns of a `Tiny` vector. -/
def tinyWords {n : Nat} (x : Tensor Tiny [n]) : Array Nat :=
  (Tensor.toArray x).map FloatLib.Floats.ExecFloat.Binary.toNatBits

/-- `+∞` in `Tiny`, the bit pattern `0b011100`. -/
def tinyInfinity : Tiny := FloatLib.Floats.ExecFloat.Binary.ofNatBits 28

#guard tinyWords (linspace 0 tinyInfinity 34) == #[0] ++ Array.replicate 33 28
#guard tinyWords (linspace (-tinyInfinity) 0 34) == Array.replicate 33 60 ++ #[0]
#guard (Tensor.toArray (linspace (-tinyInfinity) tinyInfinity 4)).map Algebraic.isNaN ==
  #[false, true, true, false]

/-- The bit patterns of `Q` and `R` of `Tensor.qr` at the binary32 `1 × 1` matrix with bit
pattern `word`. -/
def qrWords (word : Nat) : Array Nat × Array Nat :=
  let A : Tensor FloatLib.Floats.Binary32 [1, 1] :=
    Tensor.full [1, 1] (FloatLib.Floats.ExecFloat.Binary.ofNatBits word)
  let QR := Tensor.qr A
  ((Tensor.toArray QR.q).map FloatLib.Floats.ExecFloat.Binary.toNatBits,
    (Tensor.toArray QR.r).map FloatLib.Floats.ExecFloat.Binary.toNatBits)

#guard qrWords 0x71800000 == (#[0x3f800000], #[0x71800000])
#guard qrWords 0x0d800000 == (#[0x3f800000], #[0x0d800000])

/-- The entries of `Q` and `R` of `Tensor.qr` in `mode`, row by row. -/
def qrEntries {m n : Nat} (A : Tensor Float [m, n]) (mode : Tensor.QRMode) :
    Array Float × Array Float :=
  let QR := Tensor.qr A mode
  (Tensor.toArray QR.q, Tensor.toArray QR.r)

#guard qrEntries ([[1.0, 0.0, 2.0], [0.0, 1.0, 3.0]] : Tensor Float [2, 3]) .reduced ==
  (#[1, 0, 0, 1], #[1, 0, 2, 0, 1, 3])
#guard qrEntries ([[1.0, 0.0, 2.0], [0.0, 1.0, 3.0]] : Tensor Float [2, 3]) .sameShape ==
  (#[1, 0, 0, 0, 1, 0], #[1, 0, 2, 0, 1, 3, 0, 0, 0])
#guard qrEntries ([[1.0, 2.0], [0.0, 0.0], [0.0, 0.0]] : Tensor Float [3, 2]) .reduced ==
  (#[1, 0, 0, 0, 0, 0], #[1, 2, 0, 0])

/-- The bit patterns of a `Float` matrix, row by row. -/
def floatWords {m n : Nat} (x : Tensor Float [m, n]) : Array UInt64 :=
  (Tensor.toArray x).map Float.toBits

/-- The rows `[-1, 0]` and `[1, 1]`: at `[0, -0]` both products of the first row are `-0`. -/
def linearWeight : Tensor Float [2, 2] := [[-1.0, 0.0], [1.0, 1.0]]

/-- Three rows, the first with two `-0` products in the first output and the last with `+∞`. -/
def linearRows : Tensor Float [3, 2] := [[0.0, -0.0], [-0.0, 1.0], [1.0 / 0.0, 2.0]]

-- `Tensor.linear` without a bias is the zero bias, and it gives the matrix-vector products of the
-- rows bit for bit: each is a sum folded from `+0`, `+0` at `[0, -0]`, never `-0`.
#guard floatWords (Tensor.linear linearRows linearWeight) ==
  floatWords (Tensor.mapLeading [3] (fun row => Tensor.matmul linearWeight row) linearRows)
#guard floatWords (Tensor.linear linearRows linearWeight) ==
  #[0, 0, 0, 0x3FF0000000000000, 0xFFF0000000000000, 0x7FF0000000000000]
#guard floatWords (Tensor.linear linearRows linearWeight) ==
  floatWords (Tensor.linear linearRows linearWeight (some (Tensor.zeros [2])))

/-- A pack of a `[2]` tensor of ones and a `[3, 1]` tensor of twos. -/
def erasurePack : TensorPack Float [[2], [3, 1]] :=
  .cons (Tensor.full [2] 1) (.cons (Tensor.full [3, 1] 2) .nil)

-- Erased from index `5`, its tensors are numbered `5` and `6` and keep their shapes and values.
#guard (TensorPack.eraseIndexed erasurePack 5).toList.map
    (fun entry => (entry.1, entry.2.shape, Tensor.toArray entry.2.tensor)) ==
  [(5, [2], #[1, 1]), (6, [3, 1], #[2, 2, 2])]

/-- The `[2, 3, 4, 5]` tensor whose row-major entry `k` is `k`. -/
def flattenSource : Tensor Nat [2, 3, 4, 5] := Tensor.ofFlatFn fun k => k.val

-- Flattening the two middle axes moves no entry: entry `(b, m, t)` of the `[2, 12, 5]` result is
-- row-major entry `60 * b + 5 * m + t` of the source.
#guard (Tensor.flatten [2] flattenSource (middle := [3, 4]) (trailing := [5])).toArray ==
  Array.range 120
#guard (show Tensor Nat [2, 12, 5] from
    Tensor.flatten [2] flattenSource (middle := [3, 4]) (trailing := [5])) (1, 7, 3, ()) ==
  60 + 5 * 7 + 3
#guard (Tensor.flatten [] (Tensor.scalar (7 : Nat))).toArray == #[7]

/-- The packed arithmetic, the transposes, their tile edges and the leading expand. -/
def run : IO Unit := do
  checkNativeArithmetic
  checkPackedTransposes
  checkBoxedTransposes
  checkTileEdges
  checkLeadingExpand
  IO.println "  public tensor operations: passed"

end TorchLeanTest.Tensor.Operations
