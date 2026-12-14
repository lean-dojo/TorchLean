/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Table
public import Mathlib.Data.Fintype.Card
public import Mathlib.Logic.Equiv.Fintype
meta import Lean.Elab.Command

/-!
# The wire records of the registered operators

An erased operator is `Σ ins outs, Op ins outs`. `Op.encode` writes it as a wire record (`Op.Wire`):
the format version `Op.Wire.formatVersion`, the constructor's name as its tag, and one field
(`Op.Wire.Field`) for each implicit shape and attribute, in binder order. The fields are shapes,
naturals, Booleans, lists of naturals for axis lists and functions on `Fin r`, and pairs for batch
dimensions. A custom node's name is a string, a generalized operator's element type is an
`Op.Element` and a reduction's order is a `ReduceOrder`. Every attribute has its field in every
record, at every value: a square root writes its policy code, a generalized operator its element
(the scalar too), a reduction, contraction, matrix product, pool or cumulative sum, product, maximum
or minimum its order (the left fold too), a loss with a `Loss.Reduction` its reduction (as the
Boolean `reduction == .mean`), `pow` the role of its exponent (as the Boolean `exponent == .live`),
`crossEntropy` its input (as the Boolean `input == .probabilities`), `softplus` its tail (as the
Boolean `tail == .linear`), `clamp` its bounds' code, whether they are tensors and whether its ties
are closed, `multiheadAttention` its leading shape, `[]` for one sequence, and the attention
operators whether they take a mask (as the Boolean `masking == .masked`; the mask itself is an
input).

Records are version 21 (`Op.Wire.formatVersion`), and `Op.decode` accepts version 21 only. Proof
attributes are not sent, and `Op.decode` decides each one. It checks what the typed operator needs:
an axis below the rank, an equivalence that is a bijection and a key
below `2 ^ 64`. On an arithmetic operator or a comparison the element must be numeric. It rejects
any unknown tag and any field list other than its tag's. It does not run `Op.check`: a decoded
pooling with an ill-formed window is an operator value, which a recorder rejects before reading its
input. The ports are recomputed from the attributes, so two operators at different shapes have
different records. `TorchLean.Tensor.Op.Codec` proves that decoding inverts encoding.

`Op.tag` reads the tag from the constructor alone, without building the record: one case per
constructor, each its literal name, which `ctor_name%` generates from the declaration of `Op`.
`Op.encode_tag` proves it the tag of `Op.encode` at every operator, so the eager interpreter, the
session and the recorders, which need the tag at every call, read it there.

The record holds attributes only. A frozen scalar (an epsilon, a slope) is a graph input and a
custom node's program is graph payload, so neither is part of the operator value. A record
identifies an operator, not its arithmetic. What the operator computes at a scalar type (the
`InverseTrig` instance that computes `atan`, `Context.sign` at a NaN, the sign of a zero
`remainder`) is that of the TorchLean revision that evaluates the record. An artifact whose results
must be reproduced should cite that revision alongside its records.
-/

meta section

open Lean Elab Term Meta in
/-- `ctor_name% T` is the function from the values of the inductive type `T` to the names of their
constructors (the last component of each), at every value of `T`'s parameters and indices: one
`casesOn` of `T` whose case of the constructor `c` is the literal name of `c`, so it reduces in one
step at a constructor and compiles to a jump on the constructor. -/
elab "ctor_name% " t:ident : term => do
  let ind ← getConstInfoInduct (← realizeGlobalConstNoOverloadWithInfo t)
  let levels := ind.levelParams.map mkLevelParam
  let string := Lean.mkConst ``String
  forallTelescope ind.type fun args _ => do
    let params := args.extract 0 ind.numParams
    let indices := args.extract ind.numParams args.size
    let value := mkAppN (Lean.mkConst ind.name levels) args
    withLocalDeclD `x value fun x => do
      let motive ← mkLambdaFVars indices
        (← withLocalDeclD `y value fun y => mkLambdaFVars #[y] string)
      let cases ← ind.ctors.toArray.mapM fun c => do
        forallTelescope (← inferType (mkAppN (Lean.mkConst c levels) params)) fun fields _ =>
          mkLambdaFVars fields (mkStrLit c.lastComponentAsString)
      let body := mkAppN (Lean.mkConst (mkCasesOnName ind.name) (.succ .zero :: levels))
        (params ++ #[motive] ++ indices ++ #[x] ++ cases)
      mkLambdaFVars (args.push x) body

end

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

/-- The validity of a gather's dimension numbers, decided from its three conditions. -/
instance Shape.decidableGatherValid (s t : Shape) (dims : List (Fin s.rank))
    (batchDims : List (Fin s.rank × Fin t.rank)) :
    Decidable (Shape.GatherValid s t dims batchDims) :=
  decidable_of_iff ((dims ++ batchDims.map Prod.fst).Nodup ∧ (batchDims.map Prod.snd).Nodup ∧
      ∀ p ∈ batchDims, s.extent p.1 = t.extent p.2)
    ⟨fun ⟨a, b, c⟩ => ⟨a, b, c⟩, fun h => ⟨h.nodup, h.nodup_snd, h.extent_eq⟩⟩

/-- The validity of a contraction's axis pairs, decided from its three conditions. -/
instance Shape.decidableContractValid (s t : Shape)
    (dims batchDims : List (Fin s.rank × Fin t.rank)) :
    Decidable (Shape.ContractValid s t dims batchDims) :=
  decidable_of_iff (((batchDims ++ dims).map Prod.fst).Nodup ∧
      ((batchDims ++ dims).map Prod.snd).Nodup ∧
      ∀ p ∈ batchDims ++ dims, s.extent p.1 = t.extent p.2)
    ⟨fun ⟨a, b, c⟩ => ⟨a, b, c⟩, fun h => ⟨h.nodup_left, h.nodup_right, h.extent_eq⟩⟩

/-- One field of an operator's wire record. -/
inductive Op.Wire.Field where
  /-- A shape. -/
  | shape (value : Shape)
  /-- A list of shapes. -/
  | shapes (value : List Shape)
  /-- A natural number. -/
  | nat (value : Nat)
  /-- A list of naturals: an axis list, the images of an equivalence, a function on `Fin r`. -/
  | nats (value : List Nat)
  /-- A list of pairs of naturals: batch dimensions. -/
  | pairs (value : List (Nat × Nat))
  /-- A Boolean. -/
  | bool (value : Bool)
  /-- A name. -/
  | name (value : String)
  /-- The element type of a generalized operator. -/
  | element (value : Op.Element)
  /-- The order of a reduction. -/
  | order (value : ReduceOrder)
  deriving DecidableEq, Hashable, Repr

/-- The wire record of an erased operator. -/
structure Op.Wire where
  /-- The format version. -/
  version : Nat
  /-- The constructor's name. -/
  tag : String
  /-- The implicit shapes and attributes, in binder order. -/
  fields : List Op.Wire.Field
  deriving DecidableEq, Hashable, Repr

namespace Op.Wire

/-- The format version of the records `Op.encode` writes and the one version `Op.decode` reads,
raised by any change that makes a stored record name another operator or other attributes, or fail
to decode. -/
def formatVersion : Nat := 21

/-- `i` as an index below `n`, if it is one: `Tensor.ReduceOrder.position`. -/
def fin? (n i : Nat) : Option (Fin n) := Tensor.ReduceOrder.position n i

/-- `fin? n` reads back every index below `n` from its value. -/
@[simp] theorem fin?_val {n : Nat} (i : Fin n) : fin? n i.val = some i :=
  Tensor.ReduceOrder.position_of_lt i.isLt

/-- Every entry of `l` as an index below `n`, if each is one. -/
def finList? (n : Nat) (l : List Nat) : Option (List (Fin n)) := l.mapM (fin? n)

/-- `finList? n` reads back every list of indices below `n` from their values. -/
@[simp] theorem finList?_map {n : Nat} (l : List (Fin n)) :
    finList? n (l.map (·.val)) = some l := by
  induction l with
  | nil => rfl
  | cons i l ih => simp_all [finList?, List.mapM_cons]

/-- Every pair of `l` as a pair of indices below `m` and `n`, if each is one. -/
def finPairs? (m n : Nat) (l : List (Nat × Nat)) : Option (List (Fin m × Fin n)) :=
  l.mapM fun p => do pure (← fin? m p.1, ← fin? n p.2)

/-- `finPairs? m n` reads back every list of index pairs from their values. -/
@[simp] theorem finPairs?_map {m n : Nat} (l : List (Fin m × Fin n)) :
    finPairs? m n (l.map fun p => (p.1.val, p.2.val)) = some l := by
  induction l with
  | nil => rfl
  | cons p l ih => simp_all [finPairs?, List.mapM_cons]

/-- A proof of `p`, if it holds. -/
def prop? (p : Prop) [Decidable p] : Option (PLift p) := if h : p then some ⟨h⟩ else none

/-- `prop? p` is the proof of `p` when `p` holds. -/
@[simp] theorem prop?_of {p : Prop} [Decidable p] (h : p) : prop? p = some ⟨h⟩ := by
  simp [prop?, h]

/-- The function on `Fin n` reading `l`, if `l` has length `n`. -/
def fun? (n : Nat) (l : List Nat) : Option (Fin n → Nat) :=
  if h : l.length = n then some fun i => l[i.val]'(h ▸ i.isLt) else none

/-- `fun? n` reads back every function on `Fin n` from the list of its values. -/
@[simp] theorem fun?_ofFn {n : Nat} (f : Fin n → Nat) : fun? n (List.ofFn f) = some f := by
  simp [fun?]

/-- The pooling window of rank `r` whose kernel, stride, low and high padding and dilation read
the five lists, if each has length `r`. -/
def window? (r : Nat) (kernel stride padLow padHigh dilation : List Nat) :
    Option (Shape.Window r) :=
  return ⟨← fun? r kernel, ← fun? r stride, ← fun? r padLow, ← fun? r padHigh, ← fun? r dilation⟩

/-- `window? r` reads back every pooling window of rank `r` from the lists of its values. -/
@[simp] theorem window?_ofFn {r : Nat} (window : Shape.Window r) :
    window? r (List.ofFn window.kernel) (List.ofFn window.stride) (List.ofFn window.padLow)
      (List.ofFn window.padHigh) (List.ofFn window.dilation) = some window := by
  simp only [window?, fun?_ofFn]
  rfl

/-- The function `Fin m → Fin n` reading `l`, if `l` has length `m` and its entries are below `n`.
It need not be injective or surjective (`equiv?` reads a bijection). -/
def finFun? (m n : Nat) (l : List Nat) : Option (Fin m → Fin n) := do
  let f ← fun? m l
  if h : ∀ i, f i < n then some fun i => ⟨f i, h i⟩ else none

/-- `finFun? m n` reads back every function `Fin m → Fin n` from the list of its values. -/
@[simp] theorem finFun?_ofFn {m n : Nat} (f : Fin m → Fin n) :
    finFun? m n (List.ofFn fun i => (f i).val) = some f := by
  simp [finFun?]

/-- `k` as a 64-bit word, if it is below `2 ^ 64`. -/
def uint64? (k : Nat) : Option UInt64 := if k < UInt64.size then some (UInt64.ofNat k) else none

/-- `uint64?` reads back every 64-bit word from its value. -/
@[simp] theorem uint64?_toNat (k : UInt64) : uint64? k.toNat = some k := by
  simp [uint64?, UInt64.toNat_lt_size]

/-- The equivalence `Fin m ≃ Fin n` sending `i` to the `i`-th entry of `l`, if `l` lists a
bijection. -/
def equiv? (m n : Nat) (l : List Nat) : Option (Fin m ≃ Fin n) :=
  if hlen : l.length = m then
    if hlt : ∀ i : Fin m, l[i.val]'(hlen ▸ i.isLt) < n then
      let f : Fin m → Fin n := fun i => ⟨l[i.val]'(hlen ▸ i.isLt), hlt i⟩
      if hb : Function.Bijective f then
        some ⟨f, Fintype.bijInv hb, Fintype.leftInverse_bijInv hb, Fintype.rightInverse_bijInv hb⟩
      else none
    else none
  else none

/-- `equiv? m n` reads back every equivalence `Fin m ≃ Fin n` from the list of its values. -/
@[simp] theorem equiv?_ofFn {m n : Nat} (e : Fin m ≃ Fin n) :
    equiv? m n (List.ofFn fun i => (e i).val) = some e := by
  unfold equiv?
  simp only [List.length_ofFn, dite_true, List.getElem_ofFn, Fin.is_lt, implies_true]
  split
  · congr 1
    exact Equiv.ext fun i => by simp
  · rename_i h
    exact absurd (by simp) h

/-- A pooling reduction as a natural. -/
def poolOpCode : PoolOp → Nat
  | .sum => 0
  | .max => 1
  | .min => 2
  | .avg false => 3
  | .avg true => 4

/-- The pooling reduction of a code. -/
def poolOp? : Nat → Option PoolOp
  | 0 => some .sum
  | 1 => some .max
  | 2 => some .min
  | 3 => some (.avg false)
  | 4 => some (.avg true)
  | _ => none

/-- `poolOp?` reads back every `PoolOp` from its code. -/
@[simp] theorem poolOp?_code (op : PoolOp) : poolOp? (poolOpCode op) = some op := by
  cases op with
  | avg countIncludePad => cases countIncludePad <;> rfl
  | _ => rfl

/-- A reduction as a natural. -/
def reduceOpCode : Tensor.ReduceOp → Nat
  | .sum => 0
  | .prod => 1
  | .max => 2
  | .min => 3

/-- The reduction of a code. -/
def reduceOp? : Nat → Option Tensor.ReduceOp
  | 0 => some .sum
  | 1 => some .prod
  | 2 => some .max
  | 3 => some .min
  | _ => none

/-- `reduceOp?` reads back every `Tensor.ReduceOp` from its code. -/
@[simp] theorem reduceOp?_code (op : Tensor.ReduceOp) : reduceOp? (reduceOpCode op) = some op := by
  cases op <;> rfl

/-- A scatter operation as a natural: `0` for replacement, one more than the reduction's code for
a reduction that includes the base, and five more for one that leaves it out. -/
def scatterOpCode : Tensor.ScatterOp → Nat
  | .replace => 0
  | .reduce op true => reduceOpCode op + 1
  | .reduce op false => reduceOpCode op + 5

/-- The scatter operation of a code. -/
def scatterOp? : Nat → Option Tensor.ScatterOp
  | 0 => some .replace
  | n + 1 => if n < 4 then (reduceOp? n).map (.reduce · true)
      else (reduceOp? (n - 4)).map (.reduce · false)

/-- `scatterOp?` reads back every `Tensor.ScatterOp` from its code. -/
@[simp] theorem scatterOp?_code (rule : Tensor.ScatterOp) :
    scatterOp? (scatterOpCode rule) = some rule := by
  cases rule with
  | replace => rfl
  | reduce op includeSelf => cases op <;> cases includeSelf <;> rfl

/-- A division's rounding as a natural: `0` for true division, `1` toward zero, `2` flooring. -/
def divRoundingCode : DivRounding → Nat
  | .none => 0
  | .trunc => 1
  | .floor => 2

/-- The division rounding of a code. -/
def divRounding? : Nat → Option DivRounding
  | 0 => some .none
  | 1 => some .trunc
  | 2 => some .floor
  | _ => none

/-- `divRounding?` reads back every `DivRounding` from its code. -/
@[simp] theorem divRounding?_code (rounding : DivRounding) :
    divRounding? (divRoundingCode rounding) = some rounding := by
  cases rounding <;> rfl

/-- A GELU approximation as a natural: `0` for the exact formula, `1` for the tanh formula. -/
def geluApproximationCode : GELUApproximation → Nat
  | .none => 0
  | .tanh => 1

/-- The GELU approximation of a code. -/
def geluApproximation? : Nat → Option GELUApproximation
  | 0 => some .none
  | 1 => some .tanh
  | _ => none

/-- `geluApproximation?` reads back every `GELUApproximation` from its code. -/
@[simp] theorem geluApproximation?_code (approximate : GELUApproximation) :
    geluApproximation? (geluApproximationCode approximate) = some approximate := by
  cases approximate <;> rfl

/-- A square root's policy as a natural: `0` for IEEE's root (`.unclamped`), `1` for the root of
the argument clamped below at zero (`.clampNegative`). -/
def sqrtPolicyCode : Tensor.SqrtPolicy → Nat
  | .unclamped => 0
  | .clampNegative => 1

/-- The square-root policy of a code. -/
def sqrtPolicy? : Nat → Option Tensor.SqrtPolicy
  | 0 => some .unclamped
  | 1 => some .clampNegative
  | _ => none

/-- `sqrtPolicy?` reads back every `Tensor.SqrtPolicy` from its code. -/
@[simp] theorem sqrtPolicy?_code (policy : Tensor.SqrtPolicy) :
    sqrtPolicy? (sqrtPolicyCode policy) = some policy := by
  cases policy <;> rfl

/-- The bounds of a clamp as a natural: `0` for a lower bound, `1` for an upper bound, `2` for
both. -/
def clampBoundsCode : Op.ClampBounds → Nat
  | .below => 0
  | .above => 1
  | .both => 2

/-- The bounds of a clamp of a code. -/
def clampBounds? : Nat → Option Op.ClampBounds
  | 0 => some .below
  | 1 => some .above
  | 2 => some .both
  | _ => none

/-- `clampBounds?` reads back every `Op.ClampBounds` from its code. -/
@[simp] theorem clampBounds?_code (bounds : Op.ClampBounds) :
    clampBounds? (clampBoundsCode bounds) = some bounds := by
  cases bounds <;> rfl

/-- The tie rule of a clamp as a field: the Boolean `ties = .closed` for `.interior` and
`.closed`, as records before `.split` wrote them, and the natural `2` for `.split`. -/
def clampTiesField : Tensor.ClampTies → Field
  | .interior => .bool false
  | .closed => .bool true
  | .split => .nat 2

/-- The tie rule of a clamp of a field. -/
def clampTies? : Field → Option Tensor.ClampTies
  | .bool false => some .interior
  | .bool true => some .closed
  | .nat 2 => some .split
  | _ => none

/-- `clampTies?` reads back every `Tensor.ClampTies` from its field. -/
@[simp] theorem clampTies?_field (ties : Tensor.ClampTies) :
    clampTies? (clampTiesField ties) = some ties := by
  cases ties <;> rfl

/-- A cast source as a record field: the natural `0` for Booleans and `bound + 1` for indices below
`bound`, and the element field of their integer type for integer words. -/
def castSourceField : Op.CastSource → Field
  | .bool => .nat 0
  | .index bound => .nat (bound + 1)
  | .integer signed width => .element (.integer signed width)

/-- The cast source of a field. Every natural is the field of a Boolean or index source, and the
element field of an integer type that of its words. -/
def castSource? : Field → Option Op.CastSource
  | .nat 0 => some .bool
  | .nat (bound + 1) => some (.index bound)
  | .element (.integer signed width) => some (.integer signed width)
  | _ => none

/-- `castSource?` reads back every `Op.CastSource` from its field. -/
@[simp] theorem castSource?_field (source : Op.CastSource) :
    castSource? (castSourceField source) = some source := by
  cases source <;> rfl

/-- The field of an index below `bound` is the natural of an index below `0` plus `bound`, so that
the op table lists one index code. -/
theorem castSourceField_index (bound : Nat) :
    castSourceField (.index bound) = .nat (1 + bound) := by
  simp [castSourceField, Nat.add_comm]

/-- A side of `Op.bitcast` as a natural: `0` for the scalar, `1` for an unsigned and `2` for a
signed integer. -/
def bitcastSideCode : Op.BitcastSide → Nat
  | .scalar => 0
  | .integer false => 1
  | .integer true => 2

/-- The side of `Op.bitcast` of a code. -/
def bitcastSide? : Nat → Option Op.BitcastSide
  | 0 => some .scalar
  | 1 => some (.integer false)
  | 2 => some (.integer true)
  | _ => none

/-- `bitcastSide?` reads back every `Op.BitcastSide` from its code. -/
@[simp] theorem bitcastSide?_code (word : Op.BitcastSide) :
    bitcastSide? (bitcastSideCode word) = some word := by
  obtain _ | ⟨_ | _⟩ := word <;> rfl

/-- A softmax schedule as a natural: `0` for the two-pass schedule, `size + 1` for the online
schedule over blocks of `size` keys. -/
def scheduleCode : Softmax.Schedule → Nat
  | .twoPass => 0
  | .online blocks => blocks.size + 1

/-- The softmax schedule of a code. Every natural is the code of one. -/
def scheduleOfCode : Nat → Softmax.Schedule
  | 0 => .twoPass
  | size + 1 => .online ⟨size⟩

/-- `scheduleOfCode` reads back every `Softmax.Schedule` from its code. -/
@[simp] theorem scheduleOfCode_code (schedule : Softmax.Schedule) :
    scheduleOfCode (scheduleCode schedule) = schedule := by
  cases schedule <;> rfl

end Op.Wire

open Op.Wire in
/-- The wire record of an erased operator. -/
def Op.encode : (Σ ins outs, Op ins outs) → Op.Wire
  | ⟨_, _, @Op.relu s⟩ => ⟨formatVersion, "relu", [.shape s]⟩
  | ⟨_, _, @Op.sigmoid s⟩ => ⟨formatVersion, "sigmoid", [.shape s]⟩
  | ⟨_, _, @Op.tanh s⟩ => ⟨formatVersion, "tanh", [.shape s]⟩
  | ⟨_, _, @Op.exp s⟩ => ⟨formatVersion, "exp", [.shape s]⟩
  | ⟨_, _, @Op.abs s⟩ => ⟨formatVersion, "abs", [.shape s]⟩
  | ⟨_, _, @Op.sqrt s policy⟩ => ⟨formatVersion, "sqrt", [.shape s, .nat (sqrtPolicyCode policy)]⟩
  | ⟨_, _, @Op.sin s⟩ => ⟨formatVersion, "sin", [.shape s]⟩
  | ⟨_, _, @Op.cos s⟩ => ⟨formatVersion, "cos", [.shape s]⟩
  | ⟨_, _, @Op.neg s e⟩ => ⟨formatVersion, "neg", [.shape s, .element e.toElement]⟩
  | ⟨_, _, @Op.add s e⟩ => ⟨formatVersion, "add", [.shape s, .element e.toElement]⟩
  | ⟨_, _, @Op.mul s e⟩ => ⟨formatVersion, "mul", [.shape s, .element e.toElement]⟩
  | ⟨_, _, @Op.maximum s e⟩ => ⟨formatVersion, "maximum", [.shape s, .element e.toElement]⟩
  | ⟨_, _, @Op.log s⟩ => ⟨formatVersion, "log", [.shape s]⟩
  | ⟨_, _, @Op.detach s⟩ => ⟨formatVersion, "detach", [.shape s]⟩
  | ⟨_, _, @Op.straightThrough s⟩ => ⟨formatVersion, "straightThrough", [.shape s]⟩
  | ⟨_, _, @Op.softplus s tail⟩ =>
      ⟨formatVersion, "softplus", [.shape s, .bool (tail == .linear)]⟩
  | ⟨_, _, @Op.silu s⟩ => ⟨formatVersion, "silu", [.shape s]⟩
  | ⟨_, _, @Op.square s⟩ => ⟨formatVersion, "square", [.shape s]⟩
  | ⟨_, _, @Op.reciprocal s⟩ => ⟨formatVersion, "reciprocal", [.shape s]⟩
  | ⟨_, _, @Op.sub s e⟩ => ⟨formatVersion, "sub", [.shape s, .element e.toElement]⟩
  | ⟨_, _, @Op.div s rounding e⟩ =>
      ⟨formatVersion, "div", [.shape s, .nat (divRoundingCode rounding), .element e.toElement]⟩
  | ⟨_, _, @Op.minimum s e⟩ => ⟨formatVersion, "minimum", [.shape s, .element e.toElement]⟩
  | ⟨_, _, @Op.cumsum s dim order⟩ =>
      ⟨formatVersion, "cumsum", [.shape s, .nat dim.val, .order order]⟩
  | ⟨_, _, @Op.safeLogSoftplus s⟩ => ⟨formatVersion, "safeLogSoftplus", [.shape s]⟩
  | ⟨_, _, @Op.clamp s bounds bound ties⟩ =>
      ⟨formatVersion, "clamp", [.shape s, .nat (clampBoundsCode bounds), .bool (bound == .tensor),
        clampTiesField ties]⟩
  | ⟨_, _, @Op.scale s⟩ => ⟨formatVersion, "scale", [.shape s]⟩
  | ⟨_, _, @Op.elu s⟩ => ⟨formatVersion, "elu", [.shape s]⟩
  | ⟨_, _, @Op.leakyReLU s⟩ => ⟨formatVersion, "leakyReLU", [.shape s]⟩
  | ⟨_, _, @Op.softmax s dim⟩ => ⟨formatVersion, "softmax", [.shape s, .nat dim.val]⟩
  | ⟨_, _, @Op.logSoftmax s dim⟩ => ⟨formatVersion, "logSoftmax", [.shape s, .nat dim.val]⟩
  | ⟨_, _, @Op.linear lead inDim outDim⟩ =>
      ⟨formatVersion, "linear", [.shape lead, .nat inDim, .nat outDim]⟩
  | ⟨_, _, @Op.attentionFromScores batch rows keys width masking .weighted⟩ =>
      ⟨formatVersion, "attentionFromScores", [.shape batch, .nat rows, .nat keys, .nat width,
        .bool (masking == .masked)]⟩
  | ⟨_, _, @Op.attentionFromScores batch rows keys width masking .unweighted⟩ =>
      ⟨formatVersion, "attentionFromScores", [.shape batch, .nat rows, .nat keys, .nat width,
        .bool (masking == .masked), .bool false]⟩
  | ⟨_, _, @Op.sort s dim descending e⟩ =>
      ⟨formatVersion, "sort", [.shape s, .nat dim.val, .bool descending, .element e]⟩
  | ⟨_, _, @Op.topk s k dim _ largest⟩ =>
      ⟨formatVersion, "topk", [.shape s, .nat dim.val, .nat k, .bool largest]⟩
  | ⟨_, _, @Op.gather s t dims batchDims _ e⟩ =>
      ⟨formatVersion, "gather", [.shape s, .shape t, .nats (dims.map (·.val)),
        .pairs (batchDims.map fun p => (p.1.val, p.2.val)), .element e]⟩
  | ⟨_, _, @Op.rand s key⟩ => ⟨formatVersion, "rand", [.shape s, .nat key.toNat]⟩
  | ⟨_, _, @Op.randn s key⟩ => ⟨formatVersion, "randn", [.shape s, .nat key.toNat]⟩
  | ⟨_, _, @Op.sign s⟩ => ⟨formatVersion, "sign", [.shape s]⟩
  | ⟨_, _, @Op.floor s⟩ => ⟨formatVersion, "floor", [.shape s]⟩
  | ⟨_, _, @Op.ceil s⟩ => ⟨formatVersion, "ceil", [.shape s]⟩
  | ⟨_, _, @Op.round s⟩ => ⟨formatVersion, "round", [.shape s]⟩
  | ⟨_, _, @Op.trunc s⟩ => ⟨formatVersion, "trunc", [.shape s]⟩
  | ⟨_, _, @Op.frac s⟩ => ⟨formatVersion, "frac", [.shape s]⟩
  | ⟨_, _, @Op.rsqrt s⟩ => ⟨formatVersion, "rsqrt", [.shape s]⟩
  | ⟨_, _, @Op.exp2 s⟩ => ⟨formatVersion, "exp2", [.shape s]⟩
  | ⟨_, _, @Op.expm1 s⟩ => ⟨formatVersion, "expm1", [.shape s]⟩
  | ⟨_, _, @Op.log2 s⟩ => ⟨formatVersion, "log2", [.shape s]⟩
  | ⟨_, _, @Op.log10 s⟩ => ⟨formatVersion, "log10", [.shape s]⟩
  | ⟨_, _, @Op.log1p s⟩ => ⟨formatVersion, "log1p", [.shape s]⟩
  | ⟨_, _, @Op.tan s⟩ => ⟨formatVersion, "tan", [.shape s]⟩
  | ⟨_, _, @Op.asinh s⟩ => ⟨formatVersion, "asinh", [.shape s]⟩
  | ⟨_, _, @Op.acosh s⟩ => ⟨formatVersion, "acosh", [.shape s]⟩
  | ⟨_, _, @Op.atanh s⟩ => ⟨formatVersion, "atanh", [.shape s]⟩
  | ⟨_, _, @Op.atan s⟩ => ⟨formatVersion, "atan", [.shape s]⟩
  | ⟨_, _, @Op.asin s⟩ => ⟨formatVersion, "asin", [.shape s]⟩
  | ⟨_, _, @Op.acos s⟩ => ⟨formatVersion, "acos", [.shape s]⟩
  | ⟨_, _, @Op.erf s⟩ => ⟨formatVersion, "erf", [.shape s]⟩
  | ⟨_, _, @Op.atan2 s⟩ => ⟨formatVersion, "atan2", [.shape s]⟩
  | ⟨_, _, @Op.fmod s⟩ => ⟨formatVersion, "fmod", [.shape s]⟩
  | ⟨_, _, @Op.remainder s e⟩ => ⟨formatVersion, "remainder", [.shape s, .element e.toElement]⟩
  | ⟨_, _, @Op.hypot s⟩ => ⟨formatVersion, "hypot", [.shape s]⟩
  | ⟨_, _, @Op.copysign s⟩ => ⟨formatVersion, "copysign", [.shape s]⟩
  | ⟨_, _, @Op.fmax s⟩ => ⟨formatVersion, "fmax", [.shape s]⟩
  | ⟨_, _, @Op.fmin s⟩ => ⟨formatVersion, "fmin", [.shape s]⟩
  | ⟨_, _, @Op.nanToNum s⟩ => ⟨formatVersion, "nanToNum", [.shape s]⟩
  | ⟨_, _, @Op.select s e⟩ => ⟨formatVersion, "select", [.shape s, .element e]⟩
  | ⟨_, _, @Op.lerp s⟩ => ⟨formatVersion, "lerp", [.shape s]⟩
  | ⟨_, _, @Op.addcmul s⟩ => ⟨formatVersion, "addcmul", [.shape s]⟩
  | ⟨_, _, @Op.addcdiv s⟩ => ⟨formatVersion, "addcdiv", [.shape s]⟩
  | ⟨_, _, @Op.mulDiv s⟩ => ⟨formatVersion, "mulDiv", [.shape s]⟩
  | ⟨_, _, @Op.mulDivTangent s⟩ => ⟨formatVersion, "mulDivTangent", [.shape s]⟩
  | ⟨_, _, @Op.mulDivJet s k _⟩ => ⟨formatVersion, "mulDivJet", [.shape s, .nat k]⟩
  | ⟨_, _, @Op.gelu s approximate⟩ =>
      ⟨formatVersion, "gelu", [.shape s, .nat (geluApproximationCode approximate)]⟩
  | ⟨_, _, @Op.sinh s⟩ => ⟨formatVersion, "sinh", [.shape s]⟩
  | ⟨_, _, @Op.cosh s⟩ => ⟨formatVersion, "cosh", [.shape s]⟩
  | ⟨_, _, @Op.safeInv s⟩ => ⟨formatVersion, "safeInv", [.shape s]⟩
  | ⟨_, _, @Op.smoothAbs s⟩ => ⟨formatVersion, "smoothAbs", [.shape s]⟩
  | ⟨_, _, @Op.safeDiv s⟩ => ⟨formatVersion, "safeDiv", [.shape s]⟩
  | ⟨_, _, @Op.pow s e exponent⟩ =>
      ⟨formatVersion, "pow", [.shape s, .element e.toElement, .bool (exponent == .live)]⟩
  | ⟨_, _, @Op.cumprod s dim order⟩ =>
      ⟨formatVersion, "cumprod", [.shape s, .nat dim.val, .order order]⟩
  | ⟨_, _, @Op.cummax s dim order⟩ =>
      ⟨formatVersion, "cummax", [.shape s, .nat dim.val, .order order]⟩
  | ⟨_, _, @Op.cummin s dim order⟩ =>
      ⟨formatVersion, "cummin", [.shape s, .nat dim.val, .order order]⟩
  | ⟨_, _, @Op.mseLoss s reduction⟩ =>
      ⟨formatVersion, "mseLoss", [.shape s, .bool (reduction == .mean)]⟩
  | ⟨_, _, @Op.l1Loss s reduction⟩ =>
      ⟨formatVersion, "l1Loss", [.shape s, .bool (reduction == .mean)]⟩
  | ⟨_, _, @Op.huberLoss s reduction⟩ =>
      ⟨formatVersion, "huberLoss", [.shape s, .bool (reduction == .mean)]⟩
  | ⟨_, _, @Op.hingeLoss s reduction⟩ =>
      ⟨formatVersion, "hingeLoss", [.shape s, .bool (reduction == .mean)]⟩
  | ⟨_, _, @Op.poissonNLLLoss s reduction⟩ =>
      ⟨formatVersion, "poissonNLLLoss", [.shape s, .bool (reduction == .mean)]⟩
  | ⟨_, _, @Op.logCoshLoss s reduction⟩ =>
      ⟨formatVersion, "logCoshLoss", [.shape s, .bool (reduction == .mean)]⟩
  | ⟨_, _, @Op.binaryCrossEntropy s reduction⟩ =>
      ⟨formatVersion, "binaryCrossEntropy", [.shape s, .bool (reduction == .mean)]⟩
  | ⟨_, _, @Op.binaryCrossEntropyWithLogits s⟩ =>
      ⟨formatVersion, "binaryCrossEntropyWithLogits", [.shape s]⟩
  | ⟨_, _, @Op.cosineLoss s dims keepdim⟩ =>
      ⟨formatVersion, "cosineLoss", [.shape s, .nats (dims.map (·.val)), .bool keepdim]⟩
  | ⟨_, _, @Op.crossEntropy s dim reduction input⟩ =>
      ⟨formatVersion, "crossEntropy",
        [.shape s, .nat dim.val, .bool (reduction == .mean), .bool (input == .probabilities)]⟩
  | ⟨_, _, @Op.distillLoss s dim reduction⟩ =>
      ⟨formatVersion, "distillLoss", [.shape s, .nat dim.val, .bool (reduction == .mean)]⟩
  | ⟨_, _, @Op.reshape s t _ e⟩ =>
      ⟨formatVersion, "reshape", [.shape s, .shape t, .element e]⟩
  | ⟨_, _, @Op.permute s perm out _ e⟩ =>
      ⟨formatVersion, "permute", [.shape s, .nats (List.ofFn fun i => (perm i).val), .shape out,
        .element e]⟩
  | ⟨_, _, @Op.broadcast s t dims _ e⟩ =>
      ⟨formatVersion, "broadcast", [.shape s, .shape t, .nats (List.ofFn fun i => (dims i).val),
        .element e]⟩
  | ⟨_, _, @Op.fullLike s⟩ => ⟨formatVersion, "fullLike", [.shape s]⟩
  | ⟨_, _, @Op.dropout s⟩ => ⟨formatVersion, "dropout", [.shape s]⟩
  | ⟨_, _, @Op.embedding num dim t⟩ => ⟨formatVersion, "embedding", [.nat num, .nat dim, .shape t]⟩
  | ⟨_, _, @Op.matmul batchA batchB batch m n p lv rv _ _ _ _ order⟩ =>
      ⟨formatVersion, "matmul", [.shape batchA, .shape batchB, .shape batch, .nat m, .nat n,
        .nat p, .bool lv, .bool rv, .order order]⟩
  | ⟨_, _, @Op.scaledMatmul batchA batchB batch m n p lv rv _ _ _ _ order⟩ =>
      ⟨formatVersion, "scaledMatmul", [.shape batchA, .shape batchB, .shape batch, .nat m, .nat n,
        .nat p, .bool lv, .bool rv, .order order]⟩
  | ⟨_, _, @Op.conv s k r dims stride padLow padHigh dilation groups lead _ _ _ _ _ _⟩ =>
      ⟨formatVersion, "conv", [.shape s, .shape k, .nat r,
        .nats (List.ofFn fun i => (dims.input i).val),
        .nats (List.ofFn fun i => (dims.kernel i).val), .nats (List.ofFn stride),
        .nats (List.ofFn padLow), .nats (List.ofFn padHigh), .nats (List.ofFn dilation),
        .nat groups, .shape lead]⟩
  | ⟨_, _, @Op.pool s op window ceilMode order⟩ =>
      ⟨formatVersion, "pool", [.shape s, .nat (poolOpCode op), .nats (List.ofFn window.kernel),
        .nats (List.ofFn window.stride), .nats (List.ofFn window.padLow),
        .nats (List.ofFn window.padHigh), .nats (List.ofFn window.dilation), .bool ceilMode,
        .order order]⟩
  | ⟨_, _, @Op.smoothMaxPool s window ceilMode⟩ =>
      ⟨formatVersion, "smoothMaxPool", [.shape s, .nats (List.ofFn window.kernel),
        .nats (List.ofFn window.stride), .nats (List.ofFn window.padLow),
        .nats (List.ofFn window.padHigh), .nats (List.ofFn window.dilation), .bool ceilMode]⟩
  | ⟨_, _, @Op.layerNorm seqLen embedDim lead normalized _ _ _ _⟩ =>
      ⟨formatVersion, "layerNorm", [.nat seqLen, .nat embedDim, .shape lead, .shape normalized]⟩
  | ⟨_, _, @Op.batchNorm s dim⟩ =>
      ⟨formatVersion, "batchNorm", [.shape s, .nat dim.val]⟩
  | ⟨_, _, @Op.batchNormRunning s dim⟩ =>
      ⟨formatVersion, "batchNormRunning", [.shape s, .nat dim.val]⟩
  | ⟨_, _, @Op.multiheadAttention batch n numHeads dModel headDim _ masking⟩ =>
      ⟨formatVersion, "multiheadAttention", [.shape batch, .nat n, .nat numHeads, .nat dModel,
        .nat headDim, .bool (masking == .masked)]⟩
  | ⟨_, _, @Op.convTranspose s k r dims stride padLow padHigh outputPadding dilation groups⟩ =>
      ⟨formatVersion, "convTranspose", [.shape s, .shape k, .nat r,
        .nats (List.ofFn fun i => (dims.input i).val),
        .nats (List.ofFn fun i => (dims.kernel i).val), .nats (List.ofFn stride),
        .nats (List.ofFn padLow), .nats (List.ofFn padHigh), .nats (List.ofFn outputPadding),
        .nats (List.ofFn dilation), .nat groups]⟩
  | ⟨_, _, @Op.eq s e⟩ => ⟨formatVersion, "eq", [.shape s, .element e.toElement]⟩
  | ⟨_, _, @Op.ne s e⟩ => ⟨formatVersion, "ne", [.shape s, .element e.toElement]⟩
  | ⟨_, _, @Op.lt s e⟩ => ⟨formatVersion, "lt", [.shape s, .element e.toElement]⟩
  | ⟨_, _, @Op.le s e⟩ => ⟨formatVersion, "le", [.shape s, .element e.toElement]⟩
  | ⟨_, _, @Op.gt s e⟩ => ⟨formatVersion, "gt", [.shape s, .element e.toElement]⟩
  | ⟨_, _, @Op.ge s e⟩ => ⟨formatVersion, "ge", [.shape s, .element e.toElement]⟩
  | ⟨_, _, @Op.isNaN s⟩ => ⟨formatVersion, "isNaN", [.shape s]⟩
  | ⟨_, _, @Op.isInf s⟩ => ⟨formatVersion, "isInf", [.shape s]⟩
  | ⟨_, _, @Op.isFinite s⟩ => ⟨formatVersion, "isFinite", [.shape s]⟩
  | ⟨_, _, @Op.logicalNot s⟩ => ⟨formatVersion, "logicalNot", [.shape s]⟩
  | ⟨_, _, @Op.logicalAnd s⟩ => ⟨formatVersion, "logicalAnd", [.shape s]⟩
  | ⟨_, _, @Op.logicalOr s⟩ => ⟨formatVersion, "logicalOr", [.shape s]⟩
  | ⟨_, _, @Op.logicalXor s⟩ => ⟨formatVersion, "logicalXor", [.shape s]⟩
  | ⟨_, _, @Op.bitwiseAnd signed width s⟩ =>
      ⟨formatVersion, "bitwiseAnd", [.bool signed, .nat width, .shape s]⟩
  | ⟨_, _, @Op.bitwiseOr signed width s⟩ =>
      ⟨formatVersion, "bitwiseOr", [.bool signed, .nat width, .shape s]⟩
  | ⟨_, _, @Op.bitwiseXor signed width s⟩ =>
      ⟨formatVersion, "bitwiseXor", [.bool signed, .nat width, .shape s]⟩
  | ⟨_, _, @Op.bitwiseNot signed width s⟩ =>
      ⟨formatVersion, "bitwiseNot", [.bool signed, .nat width, .shape s]⟩
  | ⟨_, _, @Op.bitwiseLeftShift signed width s⟩ =>
      ⟨formatVersion, "bitwiseLeftShift", [.bool signed, .nat width, .shape s]⟩
  | ⟨_, _, @Op.shiftRight signed width s arithmetic⟩ =>
      ⟨formatVersion, "shiftRight", [.bool signed, .nat width, .shape s, .bool arithmetic]⟩
  | ⟨_, _, @Op.populationCount signed width s⟩ =>
      ⟨formatVersion, "populationCount", [.bool signed, .nat width, .shape s]⟩
  | ⟨_, _, @Op.countLeadingZeros signed width s⟩ =>
      ⟨formatVersion, "countLeadingZeros", [.bool signed, .nat width, .shape s]⟩
  | ⟨_, _, @Op.mulhi signed width s⟩ =>
      ⟨formatVersion, "mulhi", [.bool signed, .nat width, .shape s]⟩
  | ⟨_, _, @Op.bitcast s width source target⟩ =>
      ⟨formatVersion, "bitcast", [.shape s, .nat width, .nat (bitcastSideCode source),
        .nat (bitcastSideCode target)]⟩
  | ⟨_, _, @Op.cbrt s⟩ => ⟨formatVersion, "cbrt", [.shape s]⟩
  | ⟨_, _, @Op.special orders f s⟩ =>
      ⟨formatVersion, "special", [.name f.torchName, .nats orders, .shape s]⟩
  | ⟨_, _, @Op.nextafter s⟩ => ⟨formatVersion, "nextafter", [.shape s]⟩
  | ⟨_, _, @Op.frexp s⟩ => ⟨formatVersion, "frexp", [.shape s]⟩
  | ⟨_, _, @Op.fma s⟩ => ⟨formatVersion, "fma", [.shape s]⟩
  | ⟨_, _, @Op.complexUnary f s⟩ => ⟨formatVersion, "complexUnary", [.name f.jaxName, .shape s]⟩
  | ⟨_, _, @Op.complexPow s⟩ => ⟨formatVersion, "complexPow", [.shape s]⟩
  | ⟨_, _, @Op.argmax s dim keepdim _⟩ =>
      ⟨formatVersion, "argmax", [.shape s, .nat dim.val, .bool keepdim]⟩
  | ⟨_, _, @Op.argmin s dim keepdim _⟩ =>
      ⟨formatVersion, "argmin", [.shape s, .nat dim.val, .bool keepdim]⟩
  | ⟨_, _, @Op.flip s dims e⟩ =>
      ⟨formatVersion, "flip", [.shape s, .nats (dims.map (·.val)), .element e]⟩
  | ⟨_, _, @Op.broadcastedIota s dim⟩ =>
      ⟨formatVersion, "broadcastedIota", [.shape s, .nat dim.val]⟩
  | ⟨_, _, @Op.cast s source⟩ => ⟨formatVersion, "cast", [.shape s, castSourceField source]⟩
  | ⟨_, _, @Op.encodeIndex s bounds signed width⟩ =>
      ⟨formatVersion, "encodeIndex", [.shape s, .nats bounds, .bool signed, .nat width]⟩
  | ⟨_, _, @Op.decodeIndex s bounds signed width _⟩ =>
      ⟨formatVersion, "decodeIndex", [.shape s, .nats bounds, .bool signed, .nat width]⟩
  | ⟨_, _, @Op.scaledDotProductAttention batch rows keys depth width masking schedule⟩ =>
      ⟨formatVersion, "scaledDotProductAttention", [.shape batch, .nat rows, .nat keys,
        .nat depth, .nat width, .bool (masking == .masked), .nat (scheduleCode schedule)]⟩
  | ⟨_, _, @Op.reduce s op dims keepdim _ order⟩ =>
      ⟨formatVersion, "reduce", [.shape s, .nat (reduceOpCode op), .nats (dims.map (·.val)),
        .bool keepdim, .order order]⟩
  | ⟨_, _, @Op.mean s dims keepdim order⟩ =>
      ⟨formatVersion, "mean", [.shape s, .nats (dims.map (·.val)), .bool keepdim, .order order]⟩
  | ⟨_, _, @Op.contract s t dims batchDims _ order⟩ =>
      ⟨formatVersion, "contract", [.shape s, .shape t,
        .pairs (dims.map fun p => (p.1.val, p.2.val)),
        .pairs (batchDims.map fun p => (p.1.val, p.2.val)), .order order]⟩
  | ⟨_, _, @Op.maskedSoftmax s dim⟩ => ⟨formatVersion, "maskedSoftmax", [.shape s, .nat dim.val]⟩
  | ⟨_, _, @Op.slice s dims starts stops steps _ e⟩ =>
      ⟨formatVersion, "slice", [.shape s, .nats (dims.map (·.val)), .nats starts, .nats stops,
        .nats steps, .element e]⟩
  | ⟨_, _, @Op.pad s low high interior e⟩ =>
      ⟨formatVersion, "pad", [.shape s, .nats (List.ofFn low), .nats (List.ofFn high),
        .nats (List.ofFn interior), .element e]⟩
  | ⟨_, _, @Op.indexAt s dim index⟩ =>
      ⟨formatVersion, "indexAt", [.shape s, .nat dim.val, .nat index.val]⟩
  | ⟨_, _, @Op.cat s dim sizes e⟩ =>
      ⟨formatVersion, "cat", [.shape s, .nat dim.val, .nats sizes, .element e]⟩
  | ⟨_, _, @Op.scatter s t rule dims _ e⟩ =>
      ⟨formatVersion, "scatter", [.shape s, .shape t, .nat (scatterOpCode rule),
        .nats (dims.map (·.val)), .element e]⟩
  | ⟨_, _, @Op.topkMask s dim k⟩ => ⟨formatVersion, "topkMask", [.shape s, .nat dim.val, .nat k]⟩
  | ⟨_, _, @Op.bernoulli s key⟩ =>
      ⟨formatVersion, "bernoulli", [.shape s, .nat key.toNat]⟩
  | ⟨_, _, @Op.rfft s dim n _⟩ => ⟨formatVersion, "rfft", [.shape s, .nat dim.val, .nat n]⟩
  | ⟨_, _, @Op.irfft s dim n _⟩ => ⟨formatVersion, "irfft", [.shape s, .nat dim.val, .nat n]⟩
  | ⟨_, _, @Op.selectiveScan s dim sharedA sharedB⟩ =>
      ⟨formatVersion, "selectiveScan", [.shape s, .nat dim.val, .bool sharedA, .bool sharedB]⟩
  | ⟨_, _, @Op.custom name inputs output⟩ =>
      ⟨formatVersion, "custom", [.name name, .shapes inputs, .shape output]⟩

/-- The tag of the wire record of `op`, the name of its constructor, read from the constructor
without building the record (`Op.encode_tag`). -/
def Op.tag {ins outs : List Port} (op : Op ins outs) : String := (ctor_name% Op) ins outs op

/-- The tag of every operator's wire record is `Op.tag`: for every constructor and every value of
its shapes and attributes. -/
theorem Op.encode_tag {ins outs : List Port} (op : Op ins outs) :
    (Op.encode ⟨ins, outs, op⟩).tag = op.tag := by
  cases op <;> (try cases ‹Op.Weighting›) <;> rfl

open Op.Wire in
/-- The erased operator of a wire record of version `Op.Wire.formatVersion` whose tag is known and
whose fields are the tag's, in order. The fields must meet the restrictions of the typed operator
(an axis below the rank, a positive extent, a numeric element on an arithmetic operator), and
`Op.check` checks further attributes, such as the positive width of an index adapter. -/
def Op.decode (wire : Op.Wire) : Option (Σ ins outs, Op ins outs) :=
  if wire.version = Op.Wire.formatVersion then
    match wire.tag, wire.fields with
    | "relu", [.shape s] => some ⟨_, _, Op.relu (s := s)⟩
    | "sigmoid", [.shape s] => some ⟨_, _, Op.sigmoid (s := s)⟩
    | "tanh", [.shape s] => some ⟨_, _, Op.tanh (s := s)⟩
    | "exp", [.shape s] => some ⟨_, _, Op.exp (s := s)⟩
    | "abs", [.shape s] => some ⟨_, _, Op.abs (s := s)⟩
    | "sqrt", [.shape s, .nat code] => do
        let policy ← sqrtPolicy? code
        pure ⟨_, _, Op.sqrt (s := s) policy⟩
    | "sin", [.shape s] => some ⟨_, _, Op.sin (s := s)⟩
    | "cos", [.shape s] => some ⟨_, _, Op.cos (s := s)⟩
    | "neg", [.shape s, .element e'] => do
        let e ← e'.numeric?
        pure ⟨_, _, Op.neg (s := s) e⟩
    | "add", [.shape s, .element e'] => do
        let e ← e'.numeric?
        pure ⟨_, _, Op.add (s := s) e⟩
    | "mul", [.shape s, .element e'] => do
        let e ← e'.numeric?
        pure ⟨_, _, Op.mul (s := s) e⟩
    | "maximum", [.shape s, .element e'] => do
        let e ← e'.numeric?
        pure ⟨_, _, Op.maximum (s := s) e⟩
    | "log", [.shape s] => some ⟨_, _, Op.log (s := s)⟩
    | "detach", [.shape s] => some ⟨_, _, Op.detach (s := s)⟩
    | "straightThrough", [.shape s] => some ⟨_, _, Op.straightThrough (s := s)⟩
    | "softplus", [.shape s, .bool tail] =>
        some ⟨_, _, Op.softplus (s := s) (if tail then .linear else .smooth)⟩
    | "silu", [.shape s] => some ⟨_, _, Op.silu (s := s)⟩
    | "square", [.shape s] => some ⟨_, _, Op.square (s := s)⟩
    | "reciprocal", [.shape s] => some ⟨_, _, Op.reciprocal (s := s)⟩
    | "sub", [.shape s, .element e'] => do
        let e ← e'.numeric?
        pure ⟨_, _, Op.sub (s := s) e⟩
    | "div", [.shape s, .nat code, .element e'] => do
        let rounding ← divRounding? code
        let e ← e'.numeric?
        pure ⟨_, _, Op.div (s := s) rounding e⟩
    | "minimum", [.shape s, .element e'] => do
        let e ← e'.numeric?
        pure ⟨_, _, Op.minimum (s := s) e⟩
    | "cumsum", [.shape s, .nat dim', .order order] => do
        let dim ← fin? (s.rank) dim'
        pure ⟨_, _, Op.cumsum (s := s) (dim := dim) (order := order)⟩
    | "safeLogSoftplus", [.shape s] => some ⟨_, _, Op.safeLogSoftplus (s := s)⟩
    | "clamp", [.shape s, .nat code, .bool tensor, ties] => do
        let bounds ← clampBounds? code
        let ties ← clampTies? ties
        pure ⟨_, _, Op.clamp (s := s) bounds (if tensor then .tensor else .frozen) ties⟩
    | "scale", [.shape s] => some ⟨_, _, Op.scale (s := s)⟩
    | "elu", [.shape s] => some ⟨_, _, Op.elu (s := s)⟩
    | "leakyReLU", [.shape s] => some ⟨_, _, Op.leakyReLU (s := s)⟩
    | "softmax", [.shape s, .nat dim'] => do
        let dim ← fin? (s.rank) dim'
        pure ⟨_, _, Op.softmax (s := s) (dim := dim)⟩
    | "logSoftmax", [.shape s, .nat dim'] => do
        let dim ← fin? (s.rank) dim'
        pure ⟨_, _, Op.logSoftmax (s := s) (dim := dim)⟩
    | "linear", [.shape lead, .nat inDim, .nat outDim] => some ⟨_, _, Op.linear (lead := lead)
        (inDim := inDim) (outDim := outDim)⟩
    | "attentionFromScores", [.shape batch, .nat rows, .nat keys, .nat width, .bool masked] =>
        some ⟨_, _, Op.attentionFromScores (batch := batch) (rows := rows) (keys := keys)
          (width := width) (if masked then .masked else .unmasked)⟩
    | "attentionFromScores", [.shape batch, .nat rows, .nat keys, .nat width, .bool masked,
        .bool weighted] =>
        some ⟨_, _, Op.attentionFromScores (batch := batch) (rows := rows) (keys := keys)
          (width := width) (if masked then .masked else .unmasked)
          (if weighted then .weighted else .unweighted)⟩
    | "sort", [.shape s, .nat dim', .bool descending, .element e] => do
        let dim ← fin? (s.rank) dim'
        pure ⟨_, _, Op.sort (s := s) (dim := dim) (descending := descending) e⟩
    | "topk", [.shape s, .nat dim', .nat k, .bool largest] => do
        let dim ← fin? (s.rank) dim'
        let ⟨h⟩ ← prop? (k ≤ s.extent dim)
        pure ⟨_, _, Op.topk (s := s) (dim := dim) (k := k) (largest := largest) (h := h)⟩
    | "gather", [.shape s, .shape t, .nats dims', .pairs batchDims', .element e] => do
        let dims ← finList? (s.rank) dims'
        let batchDims ← finPairs? (s.rank) (t.rank) batchDims'
        let ⟨h⟩ ← prop? (Shape.GatherValid s t dims batchDims)
        pure ⟨_, _, Op.gather (s := s) (t := t) (dims := dims) (batchDims := batchDims) (h := h) e⟩
    | "rand", [.shape s, .nat key'] => do
        let key ← uint64? key'
        pure ⟨_, _, Op.rand (s := s) (key := key)⟩
    | "randn", [.shape s, .nat key'] => do
        let key ← uint64? key'
        pure ⟨_, _, Op.randn (s := s) (key := key)⟩
    | "sign", [.shape s] => some ⟨_, _, Op.sign (s := s)⟩
    | "floor", [.shape s] => some ⟨_, _, Op.floor (s := s)⟩
    | "ceil", [.shape s] => some ⟨_, _, Op.ceil (s := s)⟩
    | "round", [.shape s] => some ⟨_, _, Op.round (s := s)⟩
    | "trunc", [.shape s] => some ⟨_, _, Op.trunc (s := s)⟩
    | "frac", [.shape s] => some ⟨_, _, Op.frac (s := s)⟩
    | "rsqrt", [.shape s] => some ⟨_, _, Op.rsqrt (s := s)⟩
    | "exp2", [.shape s] => some ⟨_, _, Op.exp2 (s := s)⟩
    | "expm1", [.shape s] => some ⟨_, _, Op.expm1 (s := s)⟩
    | "log2", [.shape s] => some ⟨_, _, Op.log2 (s := s)⟩
    | "log10", [.shape s] => some ⟨_, _, Op.log10 (s := s)⟩
    | "log1p", [.shape s] => some ⟨_, _, Op.log1p (s := s)⟩
    | "tan", [.shape s] => some ⟨_, _, Op.tan (s := s)⟩
    | "asinh", [.shape s] => some ⟨_, _, Op.asinh (s := s)⟩
    | "acosh", [.shape s] => some ⟨_, _, Op.acosh (s := s)⟩
    | "atanh", [.shape s] => some ⟨_, _, Op.atanh (s := s)⟩
    | "atan", [.shape s] => some ⟨_, _, Op.atan (s := s)⟩
    | "asin", [.shape s] => some ⟨_, _, Op.asin (s := s)⟩
    | "acos", [.shape s] => some ⟨_, _, Op.acos (s := s)⟩
    | "erf", [.shape s] => some ⟨_, _, Op.erf (s := s)⟩
    | "atan2", [.shape s] => some ⟨_, _, Op.atan2 (s := s)⟩
    | "fmod", [.shape s] => some ⟨_, _, Op.fmod (s := s)⟩
    | "remainder", [.shape s, .element e'] => do
        let e ← e'.numeric?
        pure ⟨_, _, Op.remainder (s := s) e⟩
    | "hypot", [.shape s] => some ⟨_, _, Op.hypot (s := s)⟩
    | "copysign", [.shape s] => some ⟨_, _, Op.copysign (s := s)⟩
    | "fmax", [.shape s] => some ⟨_, _, Op.fmax (s := s)⟩
    | "fmin", [.shape s] => some ⟨_, _, Op.fmin (s := s)⟩
    | "nanToNum", [.shape s] => some ⟨_, _, Op.nanToNum (s := s)⟩
    | "select", [.shape s, .element e] => some ⟨_, _, Op.select (s := s) e⟩
    | "lerp", [.shape s] => some ⟨_, _, Op.lerp (s := s)⟩
    | "addcmul", [.shape s] => some ⟨_, _, Op.addcmul (s := s)⟩
    | "addcdiv", [.shape s] => some ⟨_, _, Op.addcdiv (s := s)⟩
    | "mulDiv", [.shape s] => some ⟨_, _, Op.mulDiv (s := s)⟩
    | "mulDivTangent", [.shape s] => some ⟨_, _, Op.mulDivTangent (s := s)⟩
    | "mulDivJet", [.shape s, .nat k] => do
        let ⟨hk⟩ ← prop? (2 ≤ k)
        pure ⟨_, _, Op.mulDivJet (s := s) k hk⟩
    | "gelu", [.shape s, .nat code] => do
        let approximate ← geluApproximation? code
        pure ⟨_, _, Op.gelu (s := s) approximate⟩
    | "sinh", [.shape s] => some ⟨_, _, Op.sinh (s := s)⟩
    | "cosh", [.shape s] => some ⟨_, _, Op.cosh (s := s)⟩
    | "safeInv", [.shape s] => some ⟨_, _, Op.safeInv (s := s)⟩
    | "smoothAbs", [.shape s] => some ⟨_, _, Op.smoothAbs (s := s)⟩
    | "safeDiv", [.shape s] => some ⟨_, _, Op.safeDiv (s := s)⟩
    | "pow", [.shape s, .element e', .bool live] => do
        let e ← e'.numeric?
        pure ⟨_, _, Op.pow (s := s) e (if live then .live else .frozen)⟩
    | "cumprod", [.shape s, .nat dim', .order order] => do
        let dim ← fin? (s.rank) dim'
        pure ⟨_, _, Op.cumprod (s := s) (dim := dim) (order := order)⟩
    | "cummax", [.shape s, .nat dim', .order order] => do
        let dim ← fin? (s.rank) dim'
        pure ⟨_, _, Op.cummax (s := s) (dim := dim) (order := order)⟩
    | "cummin", [.shape s, .nat dim', .order order] => do
        let dim ← fin? (s.rank) dim'
        pure ⟨_, _, Op.cummin (s := s) (dim := dim) (order := order)⟩
    | "mseLoss", [.shape s, .bool isMean] =>
        some ⟨_, _, Op.mseLoss (s := s) (if isMean then .mean else .sum)⟩
    | "l1Loss", [.shape s, .bool isMean] =>
        some ⟨_, _, Op.l1Loss (s := s) (if isMean then .mean else .sum)⟩
    | "huberLoss", [.shape s, .bool isMean] =>
        some ⟨_, _, Op.huberLoss (s := s) (if isMean then .mean else .sum)⟩
    | "hingeLoss", [.shape s, .bool isMean] =>
        some ⟨_, _, Op.hingeLoss (s := s) (if isMean then .mean else .sum)⟩
    | "poissonNLLLoss", [.shape s, .bool isMean] =>
        some ⟨_, _, Op.poissonNLLLoss (s := s) (if isMean then .mean else .sum)⟩
    | "logCoshLoss", [.shape s, .bool isMean] =>
        some ⟨_, _, Op.logCoshLoss (s := s) (if isMean then .mean else .sum)⟩
    | "binaryCrossEntropy", [.shape s, .bool isMean] =>
        some ⟨_, _, Op.binaryCrossEntropy (s := s) (if isMean then .mean else .sum)⟩
    | "binaryCrossEntropyWithLogits", [.shape s] =>
        some ⟨_, _, Op.binaryCrossEntropyWithLogits (s := s)⟩
    | "cosineLoss", [.shape s, .nats dims', .bool keepdim] => do
        let dims ← finList? (s.rank) dims'
        pure ⟨_, _, Op.cosineLoss (s := s) dims keepdim⟩
    | "crossEntropy", [.shape s, .nat dim', .bool isMean, .bool probabilities] => do
        let dim ← fin? (s.rank) dim'
        pure ⟨_, _, Op.crossEntropy (s := s) (dim := dim)
          (reduction := if isMean then .mean else .sum)
          (input := if probabilities then .probabilities else .logits)⟩
    | "distillLoss", [.shape s, .nat dim', .bool isMean] => do
        let dim ← fin? (s.rank) dim'
        pure ⟨_, _, Op.distillLoss (s := s) (dim := dim)
          (reduction := if isMean then .mean else .sum)⟩
    | "reshape", [.shape s, .shape t, .element e] => do
        let ⟨h⟩ ← prop? (s.size = t.size)
        pure ⟨_, _, Op.reshape (s := s) (t := t) (h := h) e⟩
    | "permute", [.shape s, .nats perm', .shape out, .element e] => do
        let perm ← equiv? (s.rank) (s.rank) perm'
        let ⟨hout⟩ ← prop? (out = s.permute perm)
        pure ⟨_, _, Op.permute (s := s) (perm := perm) (out := out) (hout := hout) e⟩
    | "broadcast", [.shape s, .shape t, .nats dims', .element e] => do
        let dims ← finFun? s.rank t.rank dims'
        let ⟨h⟩ ← prop? (Shape.BroadcastDims s t dims)
        pure ⟨_, _, Op.broadcast (s := s) (t := t) dims h e⟩
    | "fullLike", [.shape s] => some ⟨_, _, Op.fullLike (s := s)⟩
    | "dropout", [.shape s] => some ⟨_, _, Op.dropout (s := s)⟩
    | "embedding", [.nat num, .nat dim, .shape t] => some ⟨_, _, Op.embedding (num := num)
        (dim := dim) (t := t)⟩
    | "matmul", [.shape batchA, .shape batchB, .shape batch, .nat m, .nat n, .nat p, .bool lv,
        .bool rv, .order order] => do
        let ⟨hl⟩ ← prop? (lv = true → m = 1)
        let ⟨hr⟩ ← prop? (rv = true → p = 1)
        let ⟨broadcastA⟩ ← prop? (Shape.CanBroadcastTo batchA batch)
        let ⟨broadcastB⟩ ← prop? (Shape.CanBroadcastTo batchB batch)
        pure ⟨_, _, Op.matmul (batchA := batchA) (batchB := batchB) (batch := batch) (m := m)
            (n := n) (p := p) lv rv hl hr broadcastA broadcastB order⟩
    | "scaledMatmul", [.shape batchA, .shape batchB, .shape batch, .nat m, .nat n, .nat p,
        .bool lv, .bool rv, .order order] => do
        let ⟨hl⟩ ← prop? (lv = true → m = 1)
        let ⟨hr⟩ ← prop? (rv = true → p = 1)
        let ⟨broadcastA⟩ ← prop? (Shape.CanBroadcastTo batchA batch)
        let ⟨broadcastB⟩ ← prop? (Shape.CanBroadcastTo batchB batch)
        pure ⟨_, _, Op.scaledMatmul (batchA := batchA) (batchB := batchB) (batch := batch)
            (m := m) (n := n) (p := p) lv rv hl hr broadcastA broadcastB order⟩
    | "conv", [.shape s, .shape k, .nat r, .nats dimsInput, .nats dimsKernel, .nats stride',
        .nats padLow', .nats padHigh', .nats dilation', .nat groups, .shape lead] => do
        let dimsIn ← equiv? (r + 2) s.rank dimsInput
        let dimsKer ← equiv? (r + 2) k.rank dimsKernel
        let dims : Shape.ConvDims s k r := ⟨dimsIn, dimsKer⟩
        let stride ← fun? r stride'
        let padLow ← fun? r padLow'
        let padHigh ← fun? r padHigh'
        let dilation ← fun? r dilation'
        let ⟨hlead⟩ ← prop? (s.extent (dims.input ⟨0, Nat.zero_lt_succ _⟩) = lead.size)
        let ⟨valid⟩ ← prop? (dims.Valid stride (fun _ => 1) dilation groups 1)
        pure ⟨_, _, Op.conv (s := s) (k := k) (r := r) (dims := dims) (stride := stride)
            (padLow := padLow) (padHigh := padHigh) (dilation := dilation) (groups := groups)
            (lead := lead) hlead rfl rfl valid⟩
    | "pool", [.shape s, .nat op', .nats kernel, .nats stride, .nats padLow, .nats padHigh,
        .nats dilation, .bool ceilMode, .order order] => do
        let op ← poolOp? op'
        let window ← window? s.rank kernel stride padLow padHigh dilation
        pure ⟨_, _, Op.pool (s := s) (op := op) (window := window) (ceilMode := ceilMode)
            (order := order)⟩
    | "smoothMaxPool", [.shape s, .nats kernel, .nats stride, .nats padLow, .nats padHigh,
        .nats dilation, .bool ceilMode] => do
        let window ← window? s.rank kernel stride padLow padHigh dilation
        pure ⟨_, _, Op.smoothMaxPool (s := s) (window := window) (ceilMode := ceilMode)⟩
    | "layerNorm", [.nat seqLen, .nat embedDim, .shape lead, .shape normalized] => do
        let ⟨hlead⟩ ← prop? (seqLen = lead.size)
        let ⟨hnormalized⟩ ← prop? (embedDim = normalized.size)
        pure ⟨_, _, Op.layerNorm (seqLen := seqLen) (embedDim := embedDim) (lead := lead)
            (normalized := normalized) hlead hnormalized rfl⟩
    | "batchNorm", [.shape s, .nat dim'] => do
        let dim ← fin? (s.rank) dim'
        pure ⟨_, _, Op.batchNorm (s := s) dim⟩
    | "batchNormRunning", [.shape s, .nat dim'] => do
        let dim ← fin? (s.rank) dim'
        pure ⟨_, _, Op.batchNormRunning (s := s) dim⟩
    | "multiheadAttention", [.shape batch, .nat n, .nat numHeads, .nat dModel, .nat headDim,
        .bool masked] => do
        let ⟨h1⟩ ← prop? (n ≠ 0)
        pure ⟨_, _, Op.multiheadAttention (batch := batch) (n := n) (numHeads := numHeads)
            (dModel := dModel) (headDim := headDim) (h1 := h1)
            (masking := if masked then .masked else .unmasked)⟩
    | "convTranspose", [.shape s, .shape k, .nat r, .nats dimsInput, .nats dimsKernel,
        .nats stride',
        .nats padLow', .nats padHigh', .nats outputPadding', .nats dilation', .nat groups] => do
        let dimsIn ← equiv? (r + 2) s.rank dimsInput
        let dimsKer ← equiv? (r + 2) k.rank dimsKernel
        let dims : Shape.ConvDims s k r := ⟨dimsIn, dimsKer⟩
        let stride ← fun? r stride'
        let padLow ← fun? r padLow'
        let padHigh ← fun? r padHigh'
        let outputPadding ← fun? r outputPadding'
        let dilation ← fun? r dilation'
        pure ⟨_, _, Op.convTranspose (s := s) (k := k) (r := r) (dims := dims) (stride := stride)
            (padLow := padLow)
              (padHigh := padHigh) (outputPadding := outputPadding) (dilation := dilation)
              (groups := groups)⟩
    | "eq", [.shape s, .element e'] => do
        let e ← e'.numeric?
        pure ⟨_, _, Op.eq (s := s) e⟩
    | "ne", [.shape s, .element e'] => do
        let e ← e'.numeric?
        pure ⟨_, _, Op.ne (s := s) e⟩
    | "lt", [.shape s, .element e'] => do
        let e ← e'.numeric?
        pure ⟨_, _, Op.lt (s := s) e⟩
    | "le", [.shape s, .element e'] => do
        let e ← e'.numeric?
        pure ⟨_, _, Op.le (s := s) e⟩
    | "gt", [.shape s, .element e'] => do
        let e ← e'.numeric?
        pure ⟨_, _, Op.gt (s := s) e⟩
    | "ge", [.shape s, .element e'] => do
        let e ← e'.numeric?
        pure ⟨_, _, Op.ge (s := s) e⟩
    | "isNaN", [.shape s] => some ⟨_, _, Op.isNaN (s := s)⟩
    | "isInf", [.shape s] => some ⟨_, _, Op.isInf (s := s)⟩
    | "isFinite", [.shape s] => some ⟨_, _, Op.isFinite (s := s)⟩
    | "logicalNot", [.shape s] => some ⟨_, _, Op.logicalNot (s := s)⟩
    | "logicalAnd", [.shape s] => some ⟨_, _, Op.logicalAnd (s := s)⟩
    | "logicalOr", [.shape s] => some ⟨_, _, Op.logicalOr (s := s)⟩
    | "logicalXor", [.shape s] => some ⟨_, _, Op.logicalXor (s := s)⟩
    | "bitwiseAnd", [.bool signed, .nat width, .shape s] =>
        some ⟨_, _, Op.bitwiseAnd (signed := signed) (width := width) (s := s)⟩
    | "bitwiseOr", [.bool signed, .nat width, .shape s] =>
        some ⟨_, _, Op.bitwiseOr (signed := signed) (width := width) (s := s)⟩
    | "bitwiseXor", [.bool signed, .nat width, .shape s] =>
        some ⟨_, _, Op.bitwiseXor (signed := signed) (width := width) (s := s)⟩
    | "bitwiseNot", [.bool signed, .nat width, .shape s] =>
        some ⟨_, _, Op.bitwiseNot (signed := signed) (width := width) (s := s)⟩
    | "bitwiseLeftShift", [.bool signed, .nat width, .shape s] =>
        some ⟨_, _, Op.bitwiseLeftShift (signed := signed) (width := width) (s := s)⟩
    | "shiftRight", [.bool signed, .nat width, .shape s, .bool arithmetic] =>
        some ⟨_, _, Op.shiftRight (signed := signed) (width := width) (s := s) arithmetic⟩
    | "populationCount", [.bool signed, .nat width, .shape s] =>
        some ⟨_, _, Op.populationCount (signed := signed) (width := width) (s := s)⟩
    | "countLeadingZeros", [.bool signed, .nat width, .shape s] =>
        some ⟨_, _, Op.countLeadingZeros (signed := signed) (width := width) (s := s)⟩
    | "mulhi", [.bool signed, .nat width, .shape s] =>
        some ⟨_, _, Op.mulhi (signed := signed) (width := width) (s := s)⟩
    | "bitcast", [.shape s, .nat width, .nat source', .nat target'] => do
        let source ← bitcastSide? source'
        let target ← bitcastSide? target'
        pure ⟨_, _, Op.bitcast (s := s) width source target⟩
    | "cbrt", [.shape s] => some ⟨_, _, Op.cbrt (s := s)⟩
    | "special", [.name f', .nats orders, .shape s] => do
        let f ← SpecialFn.ofTorchName? orders.length f'
        pure ⟨_, _, Op.special orders f (s := s)⟩
    | "nextafter", [.shape s] => some ⟨_, _, Op.nextafter (s := s)⟩
    | "frexp", [.shape s] => some ⟨_, _, Op.frexp (s := s)⟩
    | "fma", [.shape s] => some ⟨_, _, Op.fma (s := s)⟩
    | "complexUnary", [.name f', .shape s] => do
        let f ← ComplexFn.ofJaxName? f'
        pure ⟨_, _, Op.complexUnary f (s := s)⟩
    | "complexPow", [.shape s] => some ⟨_, _, Op.complexPow (s := s)⟩
    | "argmax", [.shape s, .nat dim', .bool keepdim] => do
        let dim ← fin? (s.rank) dim'
        let ⟨h⟩ ← prop? (0 < s.extent dim)
        pure ⟨_, _, Op.argmax (s := s) (dim := dim) (keepdim := keepdim) (h := h)⟩
    | "argmin", [.shape s, .nat dim', .bool keepdim] => do
        let dim ← fin? (s.rank) dim'
        let ⟨h⟩ ← prop? (0 < s.extent dim)
        pure ⟨_, _, Op.argmin (s := s) (dim := dim) (keepdim := keepdim) (h := h)⟩
    | "flip", [.shape s, .nats dims', .element e] => do
        let dims ← finList? (s.rank) dims'
        pure ⟨_, _, Op.flip (s := s) (dims := dims) e⟩
    | "broadcastedIota", [.shape s, .nat dim'] => do
        let dim ← fin? (s.rank) dim'
        pure ⟨_, _, Op.broadcastedIota (s := s) (dim := dim)⟩
    | "cast", [.shape s, source'] => do
        let source ← castSource? source'
        pure ⟨_, _, Op.cast (s := s) source⟩
    | "encodeIndex", [.shape s, .nats bounds, .bool signed, .nat width] =>
        some ⟨_, _, Op.encodeIndex (s := s) bounds signed width⟩
    | "decodeIndex", [.shape s, .nats bounds, .bool signed, .nat width] => do
        let ⟨h⟩ ← prop? ((∀ b ∈ bounds, 0 < b) ∨ s.size = 0)
        pure ⟨_, _, Op.decodeIndex (s := s) bounds signed width h⟩
    | "scaledDotProductAttention", [.shape batch, .nat rows, .nat keys, .nat depth, .nat width,
        .bool masked, .nat schedule'] => do
        let schedule := scheduleOfCode schedule'
        pure ⟨_, _, Op.scaledDotProductAttention (batch := batch) (rows := rows) (keys := keys)
          (depth := depth) (width := width) (masking := if masked then .masked else .unmasked)
          (schedule := schedule)⟩
    | "reduce", [.shape s, .nat op', .nats dims', .bool keepdim, .order order] => do
        let op ← reduceOp? op'
        let dims ← finList? (s.rank) dims'
        let ⟨h⟩ ← prop? (op = .max ∨ op = .min → ∀ d ∈ dims, 0 < s.extent d)
        pure ⟨_, _, Op.reduce (s := s) op dims keepdim h order⟩
    | "mean", [.shape s, .nats dims', .bool keepdim, .order order] => do
        let dims ← finList? (s.rank) dims'
        pure ⟨_, _, Op.mean (s := s) dims keepdim order⟩
    | "contract", [.shape s, .shape t, .pairs dims', .pairs batchDims', .order order] => do
        let dims ← finPairs? s.rank t.rank dims'
        let batchDims ← finPairs? s.rank t.rank batchDims'
        let ⟨h⟩ ← prop? (Shape.ContractValid s t dims batchDims)
        pure ⟨_, _, Op.contract (s := s) (t := t) dims batchDims h order⟩
    | "maskedSoftmax", [.shape s, .nat dim'] => do
        let dim ← fin? (s.rank) dim'
        pure ⟨_, _, Op.maskedSoftmax (s := s) dim⟩
    | "slice", [.shape s, .nats dims', .nats starts, .nats stops, .nats steps, .element e] => do
        let dims ← finList? (s.rank) dims'
        let ⟨h⟩ ← prop? (Shape.SliceValid s dims starts stops steps)
        pure ⟨_, _, Op.slice (s := s) dims starts stops steps h e⟩
    | "pad", [.shape s, .nats low', .nats high', .nats interior', .element e] => do
        let low ← fun? s.rank low'
        let high ← fun? s.rank high'
        let interior ← fun? s.rank interior'
        pure ⟨_, _, Op.pad (s := s) low high interior e⟩
    | "indexAt", [.shape s, .nat dim', .nat index'] => do
        let dim ← fin? (s.rank) dim'
        let index ← fin? (s.extent dim) index'
        pure ⟨_, _, Op.indexAt (s := s) dim index⟩
    | "cat", [.shape s, .nat dim', .nats sizes, .element e] => do
        let dim ← fin? (s.rank) dim'
        pure ⟨_, _, Op.cat (s := s) dim sizes e⟩
    | "scatter", [.shape s, .shape t, .nat rule', .nats dims', .element e] => do
        let rule ← scatterOp? rule'
        let dims ← finList? (s.rank) dims'
        let ⟨h⟩ ← prop? dims.Nodup
        pure ⟨_, _, Op.scatter (s := s) (t := t) rule dims h e⟩
    | "topkMask", [.shape s, .nat dim', .nat k] => do
        let dim ← fin? (s.rank) dim'
        pure ⟨_, _, Op.topkMask (s := s) dim k⟩
    | "bernoulli", [.shape s, .nat key'] => do
        let key ← uint64? key'
        pure ⟨_, _, Op.bernoulli (s := s) key⟩
    | "rfft", [.shape s, .nat dim', .nat n] => do
        let dim ← fin? (s.rank) dim'
        let ⟨hn⟩ ← prop? (0 < n)
        pure ⟨_, _, Op.rfft (s := s) dim n hn⟩
    | "irfft", [.shape s, .nat dim', .nat n] => do
        let dim ← fin? (s.rank) dim'
        let ⟨hn⟩ ← prop? (0 < n)
        pure ⟨_, _, Op.irfft (s := s) dim n hn⟩
    | "selectiveScan", [.shape s, .nat dim', .bool sharedA, .bool sharedB] => do
        let dim ← fin? (s.rank) dim'
        pure ⟨_, _, Op.selectiveScan (s := s) dim sharedA sharedB⟩
    | "custom", [.name name, .shapes inputs, .shape output] => some ⟨_, _, Op.custom
        (name := name) (inputs := inputs) (output := output)⟩
    | _, _ => none
  else none

end TorchLean
