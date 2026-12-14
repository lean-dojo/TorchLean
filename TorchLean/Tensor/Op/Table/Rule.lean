/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Table

/-!
# The rules of the registered operators

`Op.rule?` gives each operator its executable rule (`Op.Rule`): the tensor operator, its pullback
and, where they differ from the defaults, its prepared pullback, contribution order, alias rule,
value-domain check and forward-mode rule. An operator that needs a capability the scalar lacks
(`Rounding`, `Erf`, `InverseTrig`, `Cbrt`, `NextAfter`, `Bits` of the operator's width,
`SpecialFunctions`, `Frexp`, `FMA` or `ComplexFunctions`) has no rule there. Every operator but
`custom` has an equation lemma for one or more of its arms (`Op.rule?_relu`, ...), so a proof about
one operator rewrites with that lemma or reduces that one arm, never the whole table. `Op.ruleAt?`
is the same rule, neither inlined nor specialized, for code that asks for a rule at a concrete
scalar type.

A forward-mode rule that rounds terms separately and then adds them (`mul`'s `dx y + x dy`,
`div`'s) is a NaN where two terms overflow with opposite signs, though the exact tangent is finite:
in binary64 the `div` rule at `x = y = 2^-20` along `dx = dy = 2^1023` gives `∞ - ∞`, where the
tangent `(dx y - x dy) / y²` is `0`.

The definitions before `Op.rule?` are the pieces its arms share: the gradient blocks of `cat`
(`Op.catGrads`; its inputs by position are `List.TProd.parts` of the tuple, and the units of its
Boolean or integer inputs `List.TProd.ofParts`; those of `mulDivJet`, a replicated list, are
`List.TProd.replicateParts` and its gradients `List.TProd.ofReplicateParts`), the index tuples of
`gather` and `scatter` (`Port.IndexTuple.toAxisTuple`, `Op.gatherSources`, `Op.scatterForward`),
the index words of `encodeIndex` and `decodeIndex` (`Op.indexWords`, `Op.wordIndices`; their
checked entries build the node from the words that `Op.checkedIndexWords` returns and the tuples
that `Op.wordIndices` decodes, so the components are listed and the words decoded once) and the
zero-divisor check of the integer division and remainder (`Op.checkDivisors`).

The equation lemmas of the arms are in one module per operator family:
`TorchLean.Tensor.Op.Table.Elementwise`, `TorchLean.Tensor.Op.Table.Compare`,
`TorchLean.Tensor.Op.Table.Word`, `TorchLean.Tensor.Op.Table.Reduce`,
`TorchLean.Tensor.Op.Table.Movement`, `TorchLean.Tensor.Op.Table.Linear`,
`TorchLean.Tensor.Op.Table.Conv`, `TorchLean.Tensor.Op.Table.Normalization`,
`TorchLean.Tensor.Op.Table.Attention`, `TorchLean.Tensor.Op.Table.Loss` and
`TorchLean.Tensor.Op.Table.Random`.
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)
open TorchLean.Shape (size size_nil)

namespace TorchLean

open TorchLean.Tensor

namespace Op

/-- The gradients of the inputs of `cat`: the consecutive blocks of `g` along `dim`, from
`offset`, each `Tensor.narrow` of `g` cast to the shape of its input. -/
def catGrads {α : Type} [Storage α] {s : Shape} {total : Nat} (dim : Fin s.rank)
    (g : Tensor α (s.set dim total)) :
    (offset : Nat) → (sizes : List Nat) → offset + sizes.sum ≤ total →
    Port.Tangents α (sizes.map fun n => Port.value (s.set dim n))
  | _, [], _ => ()
  | offset, n :: rest, h =>
      (castShape (Tensor.narrow g (dim.cast Shape.rank_set.symm) offset n
          (by simp [Shape.extent] at h ⊢; omega)) (List.set_set ..),
        catGrads dim g (offset + n) rest (by simp at h; omega))

end Op

namespace Port.IndexTuple

/-- The index tuples `Tensor.gather` and `Tensor.scatter` read, from the entries of an index port:
one index below the extent of each axis of `dims`, in order. -/
def toAxisTuple {r : Nat} (extent : Fin r → Nat) :
    (dims : List (Fin r)) → Port.IndexTuple (dims.map extent) → Einops.AxisTuple extent dims
  | [], _ => fun k => k.elim0
  | [_], index => fun k => Fin.cast (by rw [Fin.fin_one_eq_zero k]; rfl) index
  | _ :: _ :: _, tuple => fun k =>
    Fin.cast (List.getElem_map ..) (tuple ⟨k.val, by simpa using k.isLt⟩)

/-- The entry of an index port holding the index tuple `tuple` along `dims`: one index for one
axis and the tuple otherwise. `toAxisTuple` reads it back. -/
def ofAxisTuple {r : Nat} (extent : Fin r → Nat) :
    (dims : List (Fin r)) → Einops.AxisTuple extent dims → Port.IndexTuple (dims.map extent)
  | [], _ => fun k => k.elim0
  | [_], tuple => tuple ⟨0, Nat.one_pos⟩
  | _ :: _ :: _, tuple => fun k =>
    Fin.cast (List.getElem_map ..).symm (tuple ⟨k.val, by simpa using k.isLt⟩)

/-- `toAxisTuple` reads back the tuple `ofAxisTuple` stores. -/
theorem toAxisTuple_ofAxisTuple {r : Nat} (extent : Fin r → Nat) :
    (dims : List (Fin r)) → (tuple : Einops.AxisTuple extent dims) →
      toAxisTuple extent dims (ofAxisTuple extent dims tuple) = tuple
  | [], _ => funext fun k => k.elim0
  | [_], tuple => by
      funext k
      rw [Fin.fin_one_eq_zero k]
      rfl
  | _ :: _ :: _, tuple => by
      funext k
      apply Fin.ext
      rfl

end Port.IndexTuple

namespace Op

/-- The scatter indices of `gather`'s pullback: at a coordinate `c` of the index tensor, the
gathered index along each axis of `dims`, then the index of `c` along the paired axis of each
batch pair. -/
def gatherSources {s t : Shape} {dims : List (Fin s.rank)}
    {batchDims : List (Fin s.rank × Fin t.rank)} (h : Shape.GatherValid s t dims batchDims)
    (tuples : Tensor (Einops.AxisTuple s.extent dims) t) :
    Tensor (Option (Einops.AxisTuple s.extent (dims ++ batchDims.map Prod.fst))) t :=
  Tensor.ofCoordFn fun c => some fun k =>
    if hk : k.val < dims.length then
      Fin.cast (by simp [List.getElem_append_left hk]) (tuples c ⟨k.val, hk⟩)
    else
      have hj : k.val - dims.length < batchDims.length := by
        have := k.isLt; simp at this; omega
      Fin.cast (by
          rw [← h.extent_eq _ (List.getElem_mem hj)]
          simp [List.getElem_append_right (Nat.le_of_not_lt hk)])
        (Shape.Coord.get c (batchDims[k.val - dims.length]'hj).2)

/-- The forward map of `scatter` at the element `β`: the updates written into `base` at the index
tuples of `index` along `dims` by `reduce` (`Tensor.scatter`), a sum, product, maximum or minimum
combining by the given steps, with or without the base entries. -/
def scatterForward {β : Type} [Storage β]
    [∀ includeSelf, Tensor.ScatterOp.Scalar (.reduce .sum includeSelf) β]
    [∀ includeSelf, Tensor.ScatterOp.Scalar (.reduce .prod includeSelf) β]
    [maxStep : ∀ includeSelf, Tensor.ScatterOp.Scalar (.reduce .max includeSelf) β]
    [minStep : ∀ includeSelf, Tensor.ScatterOp.Scalar (.reduce .min includeSelf) β] {s t : Shape}
    (reduce : Tensor.ScatterOp) (dims : List (Fin s.rank)) (base : Tensor β s)
    (index : Tensor (Port.IndexTuple (dims.map s.extent)) t)
    (updates : Tensor β (t ++ s.eraseAxes dims)) : Tensor β s :=
  let positions := Tensor.map (fun i => some (Port.IndexTuple.toAxisTuple _ dims i)) index
  match reduce with
  | .reduce .sum includeSelf =>
      Tensor.scatter (.reduce .sum includeSelf) base dims positions updates
  | .replace => Tensor.scatter .replace base dims positions updates
  | .reduce .prod includeSelf =>
      Tensor.scatter (.reduce .prod includeSelf) base dims positions updates
  | .reduce .max includeSelf =>
      Tensor.scatter (.reduce .max includeSelf) base dims positions updates
  | .reduce .min includeSelf =>
      Tensor.scatter (.reduce .min includeSelf) base dims positions updates

/-- The components of the index tuples of `x`, tuple after tuple in row-major order. -/
def indexComponents {bounds : List Nat} {s : Shape} (x : Tensor (Port.IndexTuple bounds) s) :
    List Nat :=
  (Tensor.toArray x).toList.flatMap (Port.IndexTuple.components bounds)

/-- The words of `width` bits of the components of the index tuples of `x`, in the layout of
`Port.irShape`, each component `c` as `BitVec.ofNat width c`. The components are listed once, into
an array: listed at each word, they took time quadratic in the number of tuples. -/
def indexWords {bounds : List Nat} {s : Shape} (width : Nat)
    (x : Tensor (Port.IndexTuple bounds) s) :
    Tensor (BitVec width) (Port.irShape ⟨.index bounds, s⟩) :=
  let components := (indexComponents x).toArray
  Tensor.ofFlatFn fun j => BitVec.ofNat width (components.getD j.val 0)

/-- The words `indexWords` gives where every component of the index tuples of `x` is a value of the
integer type of `width` bits, signed when `signed`, and an error at the first that is not. The
components are listed once, for the check and the words. -/
def checkedIndexWords {bounds : List Nat} {s : Shape} (signed : Bool) (width : Nat)
    (x : Tensor (Port.IndexTuple bounds) s) :
    Except String (Tensor (BitVec width) (Port.irShape ⟨.index bounds, s⟩)) :=
  let components := indexComponents x
  match components.find? fun c => !Word.isRepresentable signed width c with
  | some c => .error s!"index {c} does not fit {if signed then "a signed" else "an unsigned"} \
      {width}-bit integer"
  | none =>
    let words := components.toArray
    .ok (Tensor.ofFlatFn fun j => BitVec.ofNat width (words.getD j.val 0))

/-- Whether every component of the index tuples of `x` is a value of the integer type of `width`
bits, signed when `signed`: an error at the first that is not. -/
def checkIndexWords {bounds : List Nat} {s : Shape} (signed : Bool) (width : Nat)
    (x : Tensor (Port.IndexTuple bounds) s) : Except String Unit :=
  (checkedIndexWords signed width x).map fun _ => ()

/-- The checked words are the check, then the words. -/
theorem checkedIndexWords_map {β : Type} {bounds : List Nat} {s : Shape} (signed : Bool)
    (width : Nat) (x : Tensor (Port.IndexTuple bounds) s)
    (f : Tensor (BitVec width) (Port.irShape ⟨.index bounds, s⟩) → β) :
    (checkedIndexWords signed width x).map f =
      (checkIndexWords signed width x >>= fun _ => pure (f (indexWords width x))) := by
  unfold checkIndexWords checkedIndexWords indexWords
  dsimp only
  cases (indexComponents x).find? fun c => !Word.isRepresentable signed width c <;> rfl

/-- Whether every word of the divisor `y` is nonzero: an error at the first zero word, with the
reference interpreter's message under `label`. -/
def checkDivisors {w : Nat} {s : Shape} (label : String) (y : Tensor (BitVec w) s) :
    Except String Unit :=
  if (Tensor.toArray y).toList.any (· == 0) then
    .error s!"{label}: integer division by zero (PyTorch raises ZeroDivisionError)"
  else .ok ()

/-- The index tuple at flat position `j` of the words `x`: component `k` the value of the word at
`j * bounds.length + k`, read as a signed integer when `signed`, an error where a component lies
outside its bound. -/
def wordIndex {bounds : List Nat} {s : Shape} {width : Nat} (signed : Bool)
    (x : Tensor (BitVec width) (Port.irShape ⟨.index bounds, s⟩)) (j : Nat) :
    Except String (Port.IndexTuple bounds) :=
  Port.IndexTuple.ofComponents bounds fun k =>
    Word.toInteger signed ((Tensor.toArray x).getD (j * bounds.length + k) 0)

/-- The index tuples held by the words `x`, an error at the first component outside its bound. -/
def wordIndices {bounds : List Nat} {s : Shape} {width : Nat} (signed : Bool)
    (x : Tensor (BitVec width) (Port.irShape ⟨.index bounds, s⟩)) :
    Except String (Tensor (Port.IndexTuple bounds) s) :=
  Tensor.generateFlatM s fun j => wordIndex signed x j.val

/-- The index tuples held by the words `x`, or where a component lies outside its bound the zero
tuples (every bound positive), or the empty tensor (`s` has no entry). -/
def wordIndicesOr {bounds : List Nat} {s : Shape} {width : Nat}
    (h : (∀ b ∈ bounds, 0 < b) ∨ s.size = 0) (signed : Bool)
    (x : Tensor (BitVec width) (Port.irShape ⟨.index bounds, s⟩)) :
    Tensor (Port.IndexTuple bounds) s :=
  match wordIndices signed x with
  | .ok y => y
  | .error _ => Tensor.ofFlatFn fun j =>
      if hb : ∀ b ∈ bounds, 0 < b then Port.IndexTuple.zero bounds hb
      else (Nat.not_lt_zero j.val (by
        have hj : j.val < Shape.size s := j.isLt
        have hz : Shape.size s = 0 := by
          exact h.resolve_left hb
        omega)).elim

/-- The decoded index tuples are the check of the words, then `wordIndicesOr`. -/
theorem wordIndices_map {β : Type} {bounds : List Nat} {s : Shape} {width : Nat}
    (h : (∀ b ∈ bounds, 0 < b) ∨ s.size = 0) (signed : Bool)
    (x : Tensor (BitVec width) (Port.irShape ⟨.index bounds, s⟩))
    (f : Tensor (Port.IndexTuple bounds) s → β) :
    (wordIndices signed x).map f =
      ((wordIndices signed x).map (fun _ => ()) >>= fun _ =>
        pure (f (wordIndicesOr h signed x))) := by
  unfold wordIndicesOr
  cases wordIndices signed x <;> rfl

/-- Decoding fails on every tensor of words when a bound is zero and the output has an entry, the
case `wordIndicesOr` excludes: no component lies below a zero bound. -/
theorem wordIndices_isOk_eq_false {bounds : List Nat} {s : Shape} {width : Nat} (signed : Bool)
    (h : ¬((∀ b ∈ bounds, 0 < b) ∨ s.size = 0))
    (x : Tensor (BitVec width) (Port.irShape ⟨.index bounds, s⟩)) :
    (wordIndices (s := s) signed x).isOk = false := by
  simp only [not_or, not_forall, Nat.not_lt, Nat.le_zero] at h
  obtain ⟨⟨b, hb, hzero⟩, hsize⟩ := h
  obtain ⟨k, hk⟩ := List.mem_iff_get.mp hb
  exact Tensor.generateFlatM_isOk ⟨0, Nat.pos_of_ne_zero hsize⟩
    (Port.IndexTuple.ofComponents_isOk _ k (by rw [hk, hzero]; omega))

end Op

variable {α : Type} [Storage α] [Context α]

/-- The executable rule of each operator, or `none`. The result is `none` for `custom`, whose rule
is the checked program of its node, and where the scalar lacks a capability the operator reads. It
is also `none` for a `bitcast` with a scalar side whose words do not have `width` bits, an integer
true division and a Boolean scatter other than a replacement. -/
def Op.rule? [Op.Capabilities α] :
    {ins outs : List Port} → Op ins outs → Option (Op.Rule α ins outs)
  | _, _, .relu => some
      { forward := fun xs => (Tensor.map Activation.relu xs.1, ())
        backward := fun xs g =>
          (Tensor.map Activation.reluDeriv xs.1 * g.1, ())
        jvp? := some fun xs dxs =>
          (Tensor.map Activation.reluDeriv xs.1 * dxs.1, ()) }
  | _, _, .sigmoid => some
      { forward := fun xs => (Tensor.map Context.sigmoid xs.1, ())
        backward := fun xs g => (Tensor.sigmoidBackward xs.1 g.1, ())
        jvp? := some fun xs dxs => (Tensor.sigmoidBackward xs.1 dxs.1, ()) }
  | _, _, .tanh => some
      { forward := fun xs => (Tensor.map MathFunctions.tanh xs.1, ())
        backward := fun xs g => (Tensor.tanhBackward xs.1 g.1, ())
        jvp? := some fun xs dxs => (Tensor.tanhBackward xs.1 dxs.1, ()) }
  | _, _, .exp => some
      { forward := fun xs => (Tensor.exp xs.1, ())
        backward := fun xs g => (Tensor.zipWith Context.expMul xs.1 g.1, ())
        jvp? := some fun xs dxs => (Tensor.zipWith Context.expMul xs.1 dxs.1, ()) }
  | _, _, .abs => some
      { forward := fun xs => (Tensor.abs xs.1, ())
        backward := fun xs g => (Tensor.sign xs.1 * g.1, ())
        jvp? := some fun xs dxs => (Tensor.sign xs.1 * dxs.1, ()) }
  | _, _, .sqrt .unclamped => some
      { forward := fun xs => (Tensor.sqrt xs.1, ())
        backward := fun xs g => (Tensor.zipWith (fun value seed =>
          Numeric.sqrtBackward (Algebraic.abs (MathFunctions.sqrt value))
            seed) xs.1 g.1, ())
        jvp? := some fun xs dxs => (Tensor.zipWith (fun value seed =>
          Numeric.sqrtBackward (Algebraic.abs (MathFunctions.sqrt value))
            seed) xs.1 dxs.1, ()) }
  | _, _, .sqrt .clampNegative => some
      { forward := fun xs => (Tensor.sqrt xs.1 .clampNegative, ())
        backward := fun xs g => (Tensor.zipWith (fun value seed =>
          if value > 0 then
            Numeric.sqrtBackward (MathFunctions.sqrt value) seed
          else (0 : α) * seed) xs.1 g.1, ())
        jvp? := some fun xs dxs => (Tensor.zipWith (fun value seed =>
          if value > 0 then
            Numeric.sqrtBackward (MathFunctions.sqrt value) seed
          else (0 : α) * seed) xs.1 dxs.1, ()) }
  | _, _, .sin => some
      { forward := fun xs => (Tensor.sin xs.1, ())
        backward := fun xs g => (Tensor.cos xs.1 * g.1, ())
        jvp? := some fun xs dxs => (Tensor.cos xs.1 * dxs.1, ()) }
  | _, _, .cos => some
      { forward := fun xs => (Tensor.cos xs.1, ())
        backward := fun xs g => (Tensor.neg (Tensor.sin xs.1) * g.1, ())
        jvp? := some fun xs dxs => (Tensor.neg (Tensor.sin xs.1) * dxs.1, ()) }
  | _, _, .neg => some
      { forward := fun xs => (Tensor.neg xs.1, ())
        backward := fun _ g => (Tensor.neg g.1, ())
        jvp? := some fun _ dxs => (Tensor.neg dxs.1, ()) }
  | _, _, .neg (.integer _ _) => some
      { forward := fun xs => (Tensor.map (- ·) xs.1, ())
        backward := fun _ _ => ((), ()) }
  | _, _, .add => some
      { forward := fun xs => (xs.1 + xs.2.1, ())
        backward := fun _ g => (g.1, g.1, ())
        jvp? := some fun _ dxs => (dxs.1 + dxs.2.1, ()) }
  | _, _, .add (.integer _ _) => some
      { forward := fun xs => (Tensor.zipWith (· + ·) xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ()) }
  | _, _, .mul => some
      { forward := fun xs => (xs.1 * xs.2.1, ())
        backward := fun xs g => (g.1 * xs.2.1, g.1 * xs.1, ())
        jvp? := some fun xs dxs => ((dxs.1 * xs.2.1) + (xs.1 * dxs.2.1), ()) }
  | _, _, .mul (.integer _ _) => some
      { forward := fun xs => (Tensor.zipWith (· * ·) xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ()) }
  | _, _, .maximum => some
      { forward := fun xs => (Tensor.maximum xs.1 xs.2.1, ())
        backward := fun xs g =>
          let half : α := Rat.cast (1 / 2 : Rat)
          (Tensor.zipWith3 (fun a b seed =>
              if a > b then seed else if b > a then (0 : α) else half * seed) xs.1 xs.2.1 g.1,
            Tensor.zipWith3 (fun a b seed =>
              if a > b then seed else if b > a then (0 : α) else half * seed) xs.2.1 xs.1 g.1, ())
        jvp? := some fun xs dxs =>
          (Tensor.ofCoordFn fun c =>
            if xs.1 c > xs.2.1 c then dxs.1 c else if xs.2.1 c > xs.1 c then dxs.2.1 c
            else Numeric.average (dxs.1 c) (dxs.2.1 c), ())
        alias? := some
          { first := ⟨0, by simp⟩
            second := ⟨1, by simp⟩
            distinct := by simp
            same := rfl
            enabled := (inferInstance : Numeric.QuotientArithmetic α).supported
            prepare := fun xs flags => ⟨(Tensor.maximum xs.1 xs.2.1, ()), fun g =>
              (if flags.1 then some (Tensor.map (fun gradient =>
                Numeric.average gradient gradient) g.1)
              else none, none, ())⟩
            prepare_eq := by intro _ ⟨_, b, _⟩ _; cases b <;> rfl } }
  | _, _, .maximum (.integer signed _) => some
      { forward := fun xs => (Tensor.zipWith (Word.maximum signed) xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ()) }
  | _, _, .log => some
      { forward := fun xs => (Tensor.log xs.1, ())
        backward := fun xs g => (g.1 / xs.1, ())
        jvp? := some fun xs dxs => (dxs.1 / xs.1, ()) }
  | _, _, .detach => some
      { forward := fun xs => (Tensor.detach xs.1, ())
        backward := fun _ _ => ((), ())
        jvp? := some fun _ _ => (Tensor.full _ 0, ()) }
  | _, _, .straightThrough => some
      { forward := fun xs => (Tensor.straightThrough xs.1 xs.2.1, ())
        backward := fun _ g => (g.1, (), ())
        jvp? := some fun _ dxs => (dxs.1, ())
        surrogate := true }
  | _, _, .softplus .smooth => some
      { forward := fun xs => (Tensor.map (Activation.softplusWith · xs.2.1.item) xs.1, ())
        backward := fun xs g =>
          (Tensor.map (Activation.softplusWithDeriv · xs.2.1.item) xs.1 * g.1, (), ())
        jvp? := some fun xs dxs =>
          (Tensor.map (Activation.softplusWithDeriv · xs.2.1.item) xs.1 * dxs.1, ()) }
  | _, _, .softplus .linear => some
      { forward := fun xs =>
          (Tensor.map (Activation.softplusThreshold · xs.2.1.item xs.2.2.1.item) xs.1, ())
        backward := fun xs g =>
          (Tensor.map (Activation.softplusThresholdDeriv · xs.2.1.item xs.2.2.1.item) xs.1 * g.1,
            (), (), ())
        jvp? := some fun xs dxs =>
          (Tensor.map (Activation.softplusThresholdDeriv · xs.2.1.item xs.2.2.1.item) xs.1 * dxs.1,
            ()) }
  | _, _, .silu => some
      { forward := fun xs => (Tensor.map Activation.silu xs.1, ())
        backward := fun xs g =>
          (Tensor.map Activation.siluDeriv xs.1 * g.1, ())
        jvp? := some fun xs dxs =>
          (Tensor.map Activation.siluDeriv xs.1 * dxs.1, ()) }
  | _, _, .square => some
      { forward := fun xs => (Tensor.map Algebraic.square xs.1, ())
        backward := fun xs g => (Tensor.squareBackward xs.1 g.1, ())
        jvp? := some fun xs dxs => (Tensor.squareBackward xs.1 dxs.1, ()) }
  | _, _, .reciprocal => some
      { forward := fun xs => (Tensor.reciprocal xs.1, ())
        backward := fun xs g =>
          ((Tensor.neg g.1 / xs.1) / xs.1, ())
        jvp? := some fun xs dxs => ((Tensor.neg dxs.1 / xs.1) / xs.1, ()) }
  | _, _, .sub => some
      { forward := fun xs => (xs.1 - xs.2.1, ())
        backward := fun _ g => (g.1, Tensor.neg g.1, ())
        jvp? := some fun _ dxs => (dxs.1 - dxs.2.1, ()) }
  | _, _, .sub (.integer _ _) => some
      { forward := fun xs => (Tensor.zipWith (· - ·) xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ()) }
  | _, _, .div .none => some
      { forward := fun xs => (xs.1 / xs.2.1, ())
        -- The pullback to the divisor is `Op.mulDiv`'s at `(x, 1, y)`, formed from `g`, `x` and
        -- `y` without the rounded `x / y`, which can over- or underflow where `-g x / y²` is
        -- normal.
        backward := fun xs g =>
          (g.1 / xs.2.1, Tensor.neg (Tensor.mulDivSquare g.1 xs.1 (Tensor.full _ 1) xs.2.1), ())
        jvp? := some fun xs dxs =>
          (dxs.1 / xs.2.1 - Tensor.mulDivSquare dxs.2.1 xs.1 (Tensor.full _ 1) xs.2.1, ()) }
  | _, _, .div .trunc => match Op.Capabilities.rounding? (α := α) with
    | some instance_ => haveI := instance_; some
      -- The flooring division of the magnitudes corrects the rounded quotient with the exact
      -- remainder: `9` at `(1, 0.1)`, where the rounded quotient truncates to `10`.
      { forward := fun xs =>
          (Tensor.copysign (Tensor.floorDivide (Tensor.abs xs.1) (Tensor.abs xs.2.1))
            (xs.1 / xs.2.1), ())
        backward := fun _ g =>
          (Tensor.map (fun _ => (0 : α)) g.1, Tensor.map (fun _ => (0 : α)) g.1, ())
        jvp? := some fun _ dxs => (Tensor.map (fun _ => (0 : α)) dxs.1, ()) }
    | none => none
  | _, _, .div .floor => match Op.Capabilities.rounding? (α := α) with
    | some instance_ => haveI := instance_; some
      { forward := fun xs => (Tensor.floorDivide xs.1 xs.2.1, ())
        backward := fun _ g =>
          (Tensor.map (fun _ => (0 : α)) g.1, Tensor.map (fun _ => (0 : α)) g.1, ())
        jvp? := some fun _ dxs => (Tensor.map (fun _ => (0 : α)) dxs.1, ()) }
    | none => none
  | _, _, .div .none (.integer _ _) => none
  | _, _, .div roundingMode (.integer signed _) => some
      { forward := fun xs => (Tensor.zipWith (Word.div roundingMode signed) xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ())
        validate := fun xs => Op.checkDivisors "div" xs.2.1 }
  | _, _, .minimum => some
      { forward := fun xs => (Tensor.minimum xs.1 xs.2.1, ())
        backward := fun xs g =>
          let half : α := Rat.cast (1 / 2 : Rat)
          (Tensor.zipWith3 (fun a b seed =>
              if b > a then seed else if a > b then (0 : α) else half * seed) xs.1 xs.2.1 g.1,
            Tensor.zipWith3 (fun a b seed =>
              if b > a then seed else if a > b then (0 : α) else half * seed) xs.2.1 xs.1 g.1, ())
        jvp? := some fun xs dxs =>
          (Tensor.ofCoordFn fun c =>
            if xs.1 c < xs.2.1 c then dxs.1 c else if xs.2.1 c < xs.1 c then dxs.2.1 c
            else Numeric.average (dxs.1 c) (dxs.2.1 c), ())
        alias? := some
          { first := ⟨0, by simp⟩
            second := ⟨1, by simp⟩
            distinct := by simp
            same := rfl
            enabled := (inferInstance : Numeric.QuotientArithmetic α).supported
            prepare := fun xs flags => ⟨(Tensor.minimum xs.1 xs.2.1, ()), fun g =>
              (if flags.1 then some (Tensor.map (fun gradient =>
                Numeric.average gradient gradient) g.1)
              else none, none, ())⟩
            prepare_eq := by intro _ ⟨_, b, _⟩ _; cases b <;> rfl } }
  | _, _, .minimum (.integer signed _) => some
      { forward := fun xs => (Tensor.zipWith (Word.minimum signed) xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ()) }
  | _, _, .cumsum dim order => some
      { forward := fun xs => (Tensor.cumsum xs.1 dim order, ())
        backward := fun _ g => (Tensor.cumsumBackward g.1 dim, ())
        jvp? := some fun _ dxs => (Tensor.cumsum dxs.1 dim order, ()) }
  | _, _, .safeLogSoftplus => some
      { forward := fun xs =>
          (Tensor.map (fun x => Activation.safeLogSoftplus x xs.2.1.item) xs.1, ())
        backward := fun xs g =>
          ((Tensor.map (fun x => Activation.safeLogSoftplusDeriv x xs.2.1.item)
            xs.1) * g.1, (), ())
        jvp? := some fun xs dxs =>
          ((Tensor.map (fun x => Activation.safeLogSoftplusDeriv x xs.2.1.item)
            xs.1) * dxs.1, ()) }
  | _, _, .clamp .both .frozen ties => some
      { forward := fun xs =>
          (Tensor.clampSelect xs.1 (Tensor.full _ xs.2.1.item) (Tensor.full _ xs.2.2.1.item) ties,
            ())
        backward := fun xs g =>
          (Tensor.clampDerivative xs.1 (Tensor.full _ xs.2.1.item)
              (Tensor.full _ xs.2.2.1.item) ties * g.1, (), (),
            ())
        jvp? := some fun xs dxs =>
          (Tensor.clampDerivative xs.1 (Tensor.full _ xs.2.1.item)
              (Tensor.full _ xs.2.2.1.item) ties * dxs.1, ()) }
  | _, _, .clamp .below .frozen ties => some
      { forward := fun xs => (Tensor.clampBelowSelect xs.1 (Tensor.full _ xs.2.1.item) ties, ())
        backward := fun xs g =>
          (Tensor.clampBelowDerivative xs.1 (Tensor.full _ xs.2.1.item) ties * g.1, (), ())
        jvp? := some fun xs dxs =>
          (Tensor.clampBelowDerivative xs.1 (Tensor.full _ xs.2.1.item) ties * dxs.1, ()) }
  | _, _, .clamp .above .frozen ties => some
      { forward := fun xs => (Tensor.clampAboveSelect xs.1 (Tensor.full _ xs.2.1.item) ties, ())
        backward := fun xs g =>
          (Tensor.clampAboveDerivative xs.1 (Tensor.full _ xs.2.1.item) ties * g.1, (), ())
        jvp? := some fun xs dxs =>
          (Tensor.clampAboveDerivative xs.1 (Tensor.full _ xs.2.1.item) ties * dxs.1, ()) }
  | _, _, .clamp .both .tensor ties => some
      { forward := fun xs => (Tensor.clampSelect xs.1 xs.2.1 xs.2.2.1 ties, ())
        backward := fun xs g =>
          (Tensor.clampDerivative xs.1 xs.2.1 xs.2.2.1 ties * g.1,
            Tensor.clampLowerDerivative xs.1 xs.2.1 xs.2.2.1 ties * g.1,
            Tensor.clampUpperDerivative xs.1 xs.2.1 xs.2.2.1 ties * g.1, ())
        jvp? := some fun xs dxs =>
          (Tensor.clampDerivative xs.1 xs.2.1 xs.2.2.1 ties * dxs.1 +
            (Tensor.clampLowerDerivative xs.1 xs.2.1 xs.2.2.1 ties * dxs.2.1 +
              Tensor.clampUpperDerivative xs.1 xs.2.1 xs.2.2.1 ties * dxs.2.2.1), ()) }
  | _, _, .clamp .below .tensor ties => some
      { forward := fun xs => (Tensor.clampBelowSelect xs.1 xs.2.1 ties, ())
        backward := fun xs g =>
          (Tensor.clampBelowDerivative xs.1 xs.2.1 ties * g.1,
            Tensor.clampAboveDerivative xs.1 xs.2.1 ties.swap * g.1, ())
        jvp? := some fun xs dxs =>
          (Tensor.clampBelowDerivative xs.1 xs.2.1 ties * dxs.1 +
            Tensor.clampAboveDerivative xs.1 xs.2.1 ties.swap * dxs.2.1, ()) }
  | _, _, .clamp .above .tensor ties => some
      { forward := fun xs => (Tensor.clampAboveSelect xs.1 xs.2.1 ties, ())
        backward := fun xs g =>
          (Tensor.clampAboveDerivative xs.1 xs.2.1 ties * g.1,
            Tensor.clampBelowDerivative xs.1 xs.2.1 ties.swap * g.1, ())
        jvp? := some fun xs dxs =>
          (Tensor.clampAboveDerivative xs.1 xs.2.1 ties * dxs.1 +
            Tensor.clampBelowDerivative xs.1 xs.2.1 ties.swap * dxs.2.1, ()) }
  | _, _, .scale => some
      { forward := fun xs => (Tensor.scale xs.1 xs.2.1.item, ())
        backward := fun xs g => (Tensor.scale g.1 xs.2.1.item, (), ())
        jvp? := some fun xs dxs => (Tensor.scale dxs.1 xs.2.1.item, ()) }
  | _, _, .elu => some
      { forward := fun xs =>
          (Tensor.map (fun x => Activation.elu x xs.2.1.item xs.2.2.1.item xs.2.2.2.1.item)
            xs.1, ())
        backward := fun xs g =>
          (Tensor.map (fun x => Activation.eluDeriv x xs.2.1.item xs.2.2.1.item xs.2.2.2.1.item)
            xs.1 * g.1, (), (), (), ())
        jvp? := some fun xs dxs =>
          (Tensor.map (fun x => Activation.eluDeriv x xs.2.1.item xs.2.2.1.item xs.2.2.2.1.item)
            xs.1 * dxs.1, ()) }
  | _, _, .leakyReLU => some
      { forward := fun xs =>
          let slope := xs.2.1.item
          (Tensor.map (fun x => Activation.leakyReLU x slope) xs.1, ())
        backward := fun xs g =>
          let slope := xs.2.1.item
          (Tensor.map (fun x => Activation.leakyReLUDeriv x slope) xs.1 * g.1, (), ())
        jvp? := some fun xs dxs =>
          let slope := xs.2.1.item
          (Tensor.map (fun x => Activation.leakyReLUDeriv x slope) xs.1 * dxs.1, ()) }
  | _, _, .softmax dim => some
      { forward := fun xs => (Tensor.softmax xs.1 dim, ())
        backward := fun xs g => (Tensor.softmaxBackward xs.1 g.1 dim, ())
        jvp? := some fun xs dxs => (Tensor.softmaxBackward xs.1 dxs.1 dim, ()) }
  | _, _, .logSoftmax dim => some
      { forward := fun xs => (Tensor.logSoftmax xs.1 dim, ())
        backward := fun xs g =>
          (Tensor.logSoftmaxBackward (Tensor.logSoftmax xs.1 dim) g.1 dim, ())
        prepare := fun xs flags =>
          let y := Tensor.logSoftmax xs.1 dim
          ⟨(y, ()), fun g =>
            (if flags.1 then some (Tensor.logSoftmaxBackward y g.1 dim) else none, ())⟩
        prepare_eq := by intros; rfl
        jvp? := some fun xs dxs =>
          (Tensor.logSoftmaxJVP (Tensor.logSoftmax xs.1 dim) dxs.1 dim, ()) }
  | _, _, @Op.linear lead _ _ => some
      { forward := fun xs =>
          (Linear.batchForward lead { weight := xs.1, bias := xs.2.1 } xs.2.2.1, ())
        backward := fun xs g =>
          (Linear.batchBackwardWeight lead xs.2.2.1 g.1, Linear.batchBackwardBias lead g.1,
            Linear.batchBackwardInput lead xs.1 g.1, ())
        prepare := fun xs flags =>
          ⟨(Linear.batchForward lead { weight := xs.1, bias := xs.2.1 } xs.2.2.1, ()), fun g =>
          (if flags.1 then some (Linear.batchBackwardWeight lead xs.2.2.1 g.1) else none,
            if flags.2.1 then some (Linear.batchBackwardBias lead g.1) else none,
            if flags.2.2.1 then some (Linear.batchBackwardInput lead xs.1 g.1) else none, ())⟩
        prepare_eq := by intros; rfl
        jvp? := some fun xs dxs =>
          (Linear.batchForward lead { weight := dxs.1, bias := dxs.2.1 } xs.2.2.1 +
            Linear.batchForward lead { weight := xs.1, bias := Tensor.full _ (0 : α) } dxs.2.2.1,
            ()) }
  | _, _, .attentionFromScores masking .unweighted => some
      { forward := fun xs =>
          (Attention.weightedValues (Attention.weights xs.1 (Op.maskOf masking xs.2.2)) xs.2.1
            none, ())
        backward := fun xs g =>
          let gradients := Attention.weightedValuesBackward
            (Attention.weights xs.1 (Op.maskOf masking xs.2.2)) xs.2.1 (Tensor.full _ 1) g.1
          (gradients.1, gradients.2.1, Op.maskTangents masking)
        jvp? := some fun xs dxs =>
          (Attention.weightedValuesJVP (Attention.weights xs.1 (Op.maskOf masking xs.2.2)) xs.2.1
            (Tensor.full _ 1) dxs.1 dxs.2.1 (Tensor.zeros _), ()) }
  | _, _, .attentionFromScores masking .weighted => some
      { forward := fun xs =>
          (Attention.weightedValues (Attention.weights xs.1 (Op.maskOf masking xs.2.2.2)) xs.2.1
            (some xs.2.2.1), ())
        backward := fun xs g =>
          let weights := Attention.weights xs.1 (Op.maskOf masking xs.2.2.2)
          let (ds, dv, dm) := Attention.weightedValuesBackward weights xs.2.1 xs.2.2.1 g.1
          (ds, dv, dm, Op.maskTangents masking)
        prepare := fun xs flags =>
          let weights := Attention.weights xs.1 (Op.maskOf masking xs.2.2.2)
          ⟨(Attention.weightedValues weights xs.2.1 (some xs.2.2.1), ()), fun g =>
            let (ds, dv, dm) := Attention.weightedValuesBackward weights xs.2.1 xs.2.2.1 g.1
            Port.Tangents.select _ flags (ds, dv, dm, Op.maskTangents masking)⟩
        prepare_eq := by intros; rfl
        jvp? := some fun xs dxs =>
          (Attention.weightedValuesJVP (Attention.weights xs.1 (Op.maskOf masking xs.2.2.2)) xs.2.1
            xs.2.2.1 dxs.1 dxs.2.1 dxs.2.2.1, ()) }
  | _, _, .sort dim descending => some
      { forward := fun xs =>
          let sorted := Tensor.sort xs.1 dim descending
          (sorted.1, sorted.2, ())
        backward := fun xs g => (Tensor.sortBackward xs.1 g.1 dim descending, ())
        jvp? := some fun xs dxs =>
          (Tensor.ofCoordFn fun c =>
            dxs.1 (Shape.Coord.update c dim ((Tensor.sort xs.1 dim descending).2 c)), (), ()) }
  | _, _, .sort dim descending .bool => some
      { forward := fun xs =>
          let sorted := Tensor.sort xs.1 dim descending
          (sorted.1, sorted.2, ())
        backward := fun _ _ => ((), ()) }
  | _, _, .sort dim descending (.integer signed _) => some
      { forward := fun xs =>
          let indices := (Tensor.sort (Tensor.map (Word.toInteger signed) xs.1) dim descending).2
          (Tensor.ofCoordFn fun c => xs.1 (Shape.Coord.update c dim (indices c)), indices, ())
        backward := fun _ _ => ((), ()) }
  | _, _, .topk (s := s) k dim h largest => some
      { forward := fun xs =>
          let top := Tensor.topk xs.1 k dim h largest
          (top.1, top.2, ())
        backward := fun xs g => (Tensor.topkBackward xs.1 k dim h g.1 largest, ())
        jvp? := some fun xs dxs =>
          (Tensor.slice (Tensor.ofCoordFn fun c =>
              dxs.1 (Shape.Coord.update c dim ((Tensor.sort xs.1 dim largest).2 c)))
            [dim] [0] [k] [1]
            (by simpa using Shape.sliceValid_singleton s dim 0 k (by simpa using h)), (), ()) }
  | _, _, .gather dims batchDims h => some
      { forward := fun xs =>
          (Tensor.gather xs.1 dims batchDims
              (Tensor.map (Port.IndexTuple.toAxisTuple _ dims) xs.2.1) _ h, ())
        backward := fun xs g =>
          (Tensor.scatter (.reduce .sum) (Tensor.full _ 0) (dims ++ batchDims.map Prod.fst)
            (Op.gatherSources h (Tensor.map (Port.IndexTuple.toAxisTuple _ dims) xs.2.1)) g.1, (),
                ())
        jvp? := some fun xs dxs =>
          (Tensor.gather dxs.1 dims batchDims
              (Tensor.map (Port.IndexTuple.toAxisTuple _ dims) xs.2.1) _ h,
            ()) }
  | _, _, .gather dims batchDims h .bool
  | _, _, .gather dims batchDims h (.integer _ _) => some
      { forward := fun xs =>
          (Tensor.gather xs.1 dims batchDims
              (Tensor.map (Port.IndexTuple.toAxisTuple _ dims) xs.2.1) _ h, ())
        backward := fun _ _ => ((), (), ()) }
  | _, _, .rand key => some
      { forward := fun _ => (Random.uniform key, ())
        backward := fun _ _ => ()
        jvp? := some fun _ _ => (Tensor.full _ 0, ()) }
  | _, _, .randn key => some
      { forward := fun _ => (Random.normal key, ())
        backward := fun _ _ => ()
        jvp? := some fun _ _ => (Tensor.full _ 0, ()) }
  | _, _, .sign => some
      { forward := fun xs => (Tensor.sign xs.1, ())
        backward := fun _ g => (Tensor.map (fun _ => (0 : α)) g.1, ())
        jvp? := some fun _ dxs => (Tensor.map (fun _ => (0 : α)) dxs.1, ()) }
  | _, _, .floor => match Op.Capabilities.rounding? (α := α) with
    | some instance_ => haveI := instance_; some
      { forward := fun xs => (Tensor.floor xs.1, ())
        backward := fun _ g => (Tensor.map (fun _ => (0 : α)) g.1, ())
        jvp? := some fun _ dxs => (Tensor.map (fun _ => (0 : α)) dxs.1, ()) }
    | none => none
  | _, _, .ceil => match Op.Capabilities.rounding? (α := α) with
    | some instance_ => haveI := instance_; some
      { forward := fun xs => (Tensor.ceil xs.1, ())
        backward := fun _ g => (Tensor.map (fun _ => (0 : α)) g.1, ())
        jvp? := some fun _ dxs => (Tensor.map (fun _ => (0 : α)) dxs.1, ()) }
    | none => none
  | _, _, .round => match Op.Capabilities.rounding? (α := α) with
    | some instance_ => haveI := instance_; some
      { forward := fun xs => (Tensor.round xs.1, ())
        backward := fun _ g => (Tensor.map (fun _ => (0 : α)) g.1, ())
        jvp? := some fun _ dxs => (Tensor.map (fun _ => (0 : α)) dxs.1, ()) }
    | none => none
  | _, _, .trunc => match Op.Capabilities.rounding? (α := α) with
    | some instance_ => haveI := instance_; some
      { forward := fun xs => (Tensor.trunc xs.1, ())
        backward := fun _ g => (Tensor.map (fun _ => (0 : α)) g.1, ())
        jvp? := some fun _ dxs => (Tensor.map (fun _ => (0 : α)) dxs.1, ()) }
    | none => none
  | _, _, .frac => match Op.Capabilities.rounding? (α := α) with
    | some instance_ => haveI := instance_; some
      { forward := fun xs => (Tensor.frac xs.1, ())
        backward := fun _ g => (g.1, ())
        jvp? := some fun _ dxs => (dxs.1, ()) }
    | none => none
  | _, _, .rsqrt => some
      { forward := fun xs => (Tensor.rsqrt xs.1, ())
        backward := fun xs g => (Tensor.rsqrtBackward xs.1 g.1, ())
        jvp? := some fun xs dxs => (Tensor.rsqrtBackward xs.1 dxs.1, ()) }
  | _, _, .exp2 => some
      { forward := fun xs => (Tensor.exp2 xs.1, ())
        backward := fun xs g => (Tensor.exp2Backward xs.1 g.1, ())
        jvp? := some fun xs dxs => (Tensor.exp2Backward xs.1 dxs.1, ()) }
  | _, _, .expm1 => some
      { forward := fun xs => (Tensor.expm1 xs.1, ())
        backward := fun xs g => (Tensor.zipWith Context.expMul xs.1 g.1, ())
        jvp? := some fun xs dxs => (Tensor.zipWith Context.expMul xs.1 dxs.1, ()) }
  | _, _, .log2 => some
      { forward := fun xs => (Tensor.log2 xs.1, ())
        backward := fun xs g => (Tensor.log2Backward xs.1 g.1, ())
        jvp? := some fun xs dxs => (Tensor.log2Backward xs.1 dxs.1, ()) }
  | _, _, .log10 => some
      { forward := fun xs => (Tensor.log10 xs.1, ())
        backward := fun xs g => (Tensor.log10Backward xs.1 g.1, ())
        jvp? := some fun xs dxs => (Tensor.log10Backward xs.1 dxs.1, ()) }
  | _, _, .log1p => some
      { forward := fun xs => (Tensor.log1p xs.1, ())
        backward := fun xs g => (Tensor.log1pBackward xs.1 g.1, ())
        jvp? := some fun xs dxs => (Tensor.log1pBackward xs.1 dxs.1, ()) }
  | _, _, .tan => some
      { forward := fun xs => (Tensor.tan xs.1, ())
        backward := fun xs g => (Tensor.tanBackward xs.1 g.1, ())
        jvp? := some fun xs dxs => (Tensor.tanBackward xs.1 dxs.1, ()) }
  | _, _, .asinh => some
      { forward := fun xs => (Tensor.asinh xs.1, ())
        backward := fun xs g => (Tensor.asinhBackward xs.1 g.1, ())
        jvp? := some fun xs dxs => (Tensor.asinhBackward xs.1 dxs.1, ()) }
  | _, _, .acosh => some
      { forward := fun xs => (Tensor.acosh xs.1, ())
        backward := fun xs g => (Tensor.acoshBackward xs.1 g.1, ())
        jvp? := some fun xs dxs => (Tensor.acoshBackward xs.1 dxs.1, ()) }
  | _, _, .atanh => some
      { forward := fun xs => (Tensor.atanh xs.1, ())
        backward := fun xs g => (Tensor.atanhBackward xs.1 g.1, ())
        jvp? := some fun xs dxs => (Tensor.atanhBackward xs.1 dxs.1, ()) }
  | _, _, .atan => match Op.Capabilities.inverseTrig? (α := α) with
    | some instance_ => haveI := instance_; some
      { forward := fun xs => (Tensor.atan xs.1, ())
        backward := fun xs g => (Tensor.atanBackward xs.1 g.1, ())
        jvp? := some fun xs dxs => (Tensor.atanBackward xs.1 dxs.1, ()) }
    | none => none
  | _, _, .asin => match Op.Capabilities.inverseTrig? (α := α) with
    | some instance_ => haveI := instance_; some
      { forward := fun xs => (Tensor.asin xs.1, ())
        backward := fun xs g => (Tensor.asinBackward xs.1 g.1, ())
        jvp? := some fun xs dxs => (Tensor.asinBackward xs.1 dxs.1, ()) }
    | none => none
  | _, _, .acos => match Op.Capabilities.inverseTrig? (α := α) with
    | some instance_ => haveI := instance_; some
      { forward := fun xs => (Tensor.acos xs.1, ())
        backward := fun xs g => (Tensor.acosBackward xs.1 g.1, ())
        jvp? := some fun xs dxs => (Tensor.acosBackward xs.1 dxs.1, ()) }
    | none => none
  | _, _, .erf => match Op.Capabilities.erf? (α := α) with
    | some instance_ => haveI := instance_; some
      { forward := fun xs => (Tensor.erf xs.1, ())
        backward := fun xs g => (Tensor.erfBackward xs.1 g.1, ())
        jvp? := some fun xs dxs => (Tensor.erfBackward xs.1 dxs.1, ()) }
    | none => none
  | _, _, .atan2 => match Op.Capabilities.inverseTrig? (α := α) with
    | some instance_ => haveI := instance_; some
      { forward := fun xs => (Tensor.atan2 xs.1 xs.2.1, ())
        backward := fun xs g =>
          let (da, db) := Tensor.atan2Backward xs.1 xs.2.1 g.1
          (da, db, ())
        -- One joint `atan2JVP`: each partial term can overflow where the sum is finite.
        jvp? := some fun xs dxs =>
          (Tensor.ofCoordFn fun c =>
            Numeric.atan2JVP (xs.2.1 c) (xs.1 c) (dxs.2.1 c) (dxs.1 c), ()) }
    | none => none
  | _, _, .fmod => match Op.Capabilities.rounding? (α := α) with
    | some instance_ => haveI := instance_; some
      { forward := fun xs => (Tensor.fmod xs.1 xs.2.1, ())
        backward := fun xs g =>
          let (da, db) := Tensor.fmodBackward xs.1 xs.2.1 g.1
          (da, db, ())
        jvp? := some fun xs dxs =>
          ((Tensor.fmodBackward xs.1 xs.2.1 dxs.1).1 +
            (Tensor.fmodBackward xs.1 xs.2.1 dxs.2.1).2, ()) }
    | none => none
  | _, _, .remainder => match Op.Capabilities.rounding? (α := α) with
    | some instance_ => haveI := instance_; some
      { forward := fun xs => (Tensor.remainder xs.1 xs.2.1, ())
        backward := fun xs g =>
          let (da, db) := Tensor.remainderBackward xs.1 xs.2.1 g.1
          (da, db, ())
        jvp? := some fun xs dxs =>
          ((Tensor.remainderBackward xs.1 xs.2.1 dxs.1).1 +
            (Tensor.remainderBackward xs.1 xs.2.1 dxs.2.1).2, ()) }
    | none => none
  | _, _, .remainder (.integer signed _) => some
      { forward := fun xs => (Tensor.zipWith (Word.remainder signed) xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ())
        validate := fun xs => Op.checkDivisors "remainder" xs.2.1 }
  | _, _, .hypot => some
      { forward := fun xs => (Tensor.hypot xs.1 xs.2.1, ())
        backward := fun xs g =>
          let (da, db) := Tensor.hypotBackward xs.1 xs.2.1 g.1
          (da, db, ())
        jvp? := some fun xs dxs =>
          ((Tensor.hypotBackward xs.1 xs.2.1 dxs.1).1 +
            (Tensor.hypotBackward xs.1 xs.2.1 dxs.2.1).2, ()) }
  | _, _, .copysign => some
      { forward := fun xs => (Tensor.copysign xs.1 xs.2.1, ())
        backward := fun xs g =>
          let (da, db) := Tensor.copysignBackward xs.1 xs.2.1 g.1
          (da, db, ())
        jvp? := some fun xs dxs =>
          ((Tensor.copysignBackward xs.1 xs.2.1 dxs.1).1 +
            (Tensor.copysignBackward xs.1 xs.2.1 dxs.2.1).2, ()) }
  | _, _, .fmax => some
      { forward := fun xs => (Tensor.fmax xs.1 xs.2.1, ())
        backward := fun xs g =>
          let (da, db) := Tensor.fmaxBackward xs.1 xs.2.1 g.1
          (da, db, ())
        jvp? := some fun xs dxs =>
          ((Tensor.fmaxBackward xs.1 xs.2.1 dxs.1).1 +
            (Tensor.fmaxBackward xs.1 xs.2.1 dxs.2.1).2, ()) }
  | _, _, .fmin => some
      { forward := fun xs => (Tensor.fmin xs.1 xs.2.1, ())
        backward := fun xs g =>
          let (da, db) := Tensor.fminBackward xs.1 xs.2.1 g.1
          (da, db, ())
        jvp? := some fun xs dxs =>
          ((Tensor.fminBackward xs.1 xs.2.1 dxs.1).1 +
            (Tensor.fminBackward xs.1 xs.2.1 dxs.2.1).2, ()) }
  | _, _, .nanToNum => some
      { forward := fun xs =>
          (Tensor.nanToNum xs.1 xs.2.1.item xs.2.2.1.item xs.2.2.2.1.item, ())
        backward := fun xs g => (Tensor.nanToNumBackward xs.1 g.1, (), (), (), ())
        jvp? := some fun xs dxs => (Tensor.nanToNumBackward xs.1 dxs.1, ()) }
  | _, _, .select => some
      { forward := fun xs => (Tensor.select xs.1 xs.2.1 xs.2.2.1, ())
        backward := fun xs g =>
          let (dx, dy) := Tensor.selectBackward xs.1 g.1
          ((), dx, dy, ())
        jvp? := some fun xs dxs => (Tensor.select xs.1 dxs.2.1 dxs.2.2.1, ()) }
  | _, _, .select .bool | _, _, .select (.integer _ _) => some
      { forward := fun xs => (Tensor.select xs.1 xs.2.1 xs.2.2.1, ())
        backward := fun _ _ => ((), (), (), ()) }
  | _, _, .lerp => some
      { forward := fun xs => (Tensor.lerp xs.1 xs.2.1 xs.2.2.1, ())
        backward := fun xs g =>
          let (da, db, dw) := Tensor.lerpBackward xs.1 xs.2.1 xs.2.2.1 g.1
          (da, db, dw, ())
        jvp? := some fun xs dxs =>
          let pullback := Tensor.lerpBackward xs.1 xs.2.1 xs.2.2.1
          (((pullback dxs.1).1 + (pullback dxs.2.1).2.1) + (pullback dxs.2.2.1).2.2, ()) }
  | _, _, .addcmul => some
      { forward := fun xs => (Tensor.addcmul xs.1 xs.2.1 xs.2.2.1 xs.2.2.2.1.item, ())
        backward := fun xs g =>
          let (dx, da, db) := Tensor.addcmulBackward xs.2.1 xs.2.2.1 xs.2.2.2.1.item g.1
          (dx, da, db, (), ())
        jvp? := some fun xs dxs =>
          let pullback := Tensor.addcmulBackward xs.2.1 xs.2.2.1 xs.2.2.2.1.item
          (((pullback dxs.1).1 + (pullback dxs.2.1).2.1) + (pullback dxs.2.2.1).2.2, ()) }
  | _, _, .addcdiv => some
      { forward := fun xs => (Tensor.addcdiv xs.1 xs.2.1 xs.2.2.1 xs.2.2.2.1.item, ())
        backward := fun xs g =>
          let (dx, da, db) := Tensor.addcdivBackward xs.2.1 xs.2.2.1 xs.2.2.2.1.item g.1
          (dx, da, db, (), ())
        jvp? := some fun xs dxs =>
          let pullback := Tensor.addcdivBackward xs.2.1 xs.2.2.1 xs.2.2.2.1.item
          (((pullback dxs.1).1 + (pullback dxs.2.1).2.1) + (pullback dxs.2.2.1).2.2, ()) }
  | _, _, .mulDiv => some
      { forward := fun xs => (Tensor.zipWith3 Algebraic.mulDiv xs.1 xs.2.1 xs.2.2.1, ())
        backward := fun xs g =>
          (Tensor.zipWith3 Algebraic.mulDiv g.1 xs.2.1 xs.2.2.1,
            Tensor.zipWith3 Algebraic.mulDiv g.1 xs.1 xs.2.2.1,
            Tensor.neg (Tensor.mulDivSquare g.1 xs.1 xs.2.1 xs.2.2.1), ())
        jvp? := some fun xs dxs =>
          (Tensor.mulDivTangent xs.1 xs.2.1 xs.2.2.1 dxs.1 dxs.2.1 dxs.2.2.1, ()) }
  | _, _, .mulDivTangent => some
      { forward := fun xs =>
          (Tensor.mulDivTangent xs.1 xs.2.1 xs.2.2.1 xs.2.2.2.1 xs.2.2.2.2.1 xs.2.2.2.2.2.1, ())
        backward := fun xs g =>
          let a := xs.1; let b := xs.2.1; let c := xs.2.2.1
          let da := xs.2.2.2.1; let db := xs.2.2.2.2.1; let dc := xs.2.2.2.2.2.1
          (Tensor.mulDivTangent g.1 b c 0 db dc, Tensor.mulDivTangent g.1 a c 0 da dc,
            Tensor.mulDivTangentBackwardDivisor g.1 a b c da db dc,
            Tensor.zipWith3 Algebraic.mulDiv g.1 b c, Tensor.zipWith3 Algebraic.mulDiv g.1 a c,
            Tensor.neg (Tensor.mulDivSquare g.1 a b c), ())
        jvp? := some fun xs dxs =>
          (Tensor.mulDivTangentJVP xs.1 xs.2.1 xs.2.2.1 xs.2.2.2.1 xs.2.2.2.2.1 xs.2.2.2.2.2.1
            dxs.1 dxs.2.1 dxs.2.2.1 dxs.2.2.2.1 dxs.2.2.2.2.1 dxs.2.2.2.2.2.1, ()) }
  | _, _, .mulDivJet k _ => some
      { forward := fun xs =>
          (Tensor.mulDivJet k (List.TProd.replicateParts (β := Port.Carrier α) _ _ xs), ())
        backward := fun xs g => List.TProd.ofReplicateParts _ _ fun i =>
          Tensor.mulDivJet (k + 1)
            (Context.mulDivJetInputs (List.TProd.replicateParts (β := Port.Carrier α) _ _ xs)
              fun j => if j = i then g.1 else 0)
        jvp? := some fun xs dxs =>
          (Tensor.mulDivJet (k + 1)
            (Context.mulDivJetInputs (List.TProd.replicateParts (β := Port.Carrier α) _ _ xs)
              (List.TProd.replicateParts (β := Port.Tangent α) _ _ dxs)), ()) }
  | _, _, .gelu .tanh => some
      { forward := fun xs => (Tensor.gelu xs.1 .tanh, ())
        backward := fun xs g => (Tensor.geluBackward xs.1 g.1 .tanh, ())
        jvp? := some fun xs dxs => (Tensor.geluBackward xs.1 dxs.1 .tanh, ()) }
  | _, _, .gelu .none => match Op.Capabilities.erf? (α := α) with
    | some instance_ => haveI := instance_; some
      { forward := fun xs => (Tensor.gelu xs.1, ())
        backward := fun xs g => (Tensor.geluBackward xs.1 g.1, ())
        jvp? := some fun xs dxs => (Tensor.geluBackward xs.1 dxs.1, ()) }
    | none => none
  | _, _, .sinh => some
      { forward := fun xs => (Tensor.sinh xs.1, ())
        backward := fun xs g => (Tensor.map MathFunctions.cosh xs.1 * g.1, ())
        jvp? := some fun xs dxs => (Tensor.map MathFunctions.cosh xs.1 * dxs.1, ()) }
  | _, _, .cosh => some
      { forward := fun xs => (Tensor.cosh xs.1, ())
        backward := fun xs g => (Tensor.map MathFunctions.sinh xs.1 * g.1, ())
        jvp? := some fun xs dxs => (Tensor.map MathFunctions.sinh xs.1 * dxs.1, ()) }
  | _, _, .safeInv => some
      { forward := fun xs =>
          (Tensor.zipWith (fun x y => x / (y + Algebraic.defaultEpsilon)) (Tensor.full _ (1 : α))
            xs.1, ())
        -- As `reciprocal`'s: the first quotient lies between the seed and the result, where the
        -- square of `1 / (x + ε)` over- or underflows at some normal shifted inputs.
        backward := fun xs g =>
          ((Tensor.neg g.1 / Tensor.map (fun y => y + Algebraic.defaultEpsilon) xs.1) /
            Tensor.map (fun y => y + Algebraic.defaultEpsilon) xs.1, ())
        jvp? := some fun xs dxs =>
          ((Tensor.neg dxs.1 / Tensor.map (fun y => y + Algebraic.defaultEpsilon) xs.1) /
            Tensor.map (fun y => y + Algebraic.defaultEpsilon) xs.1, ()) }
  | _, _, .smoothAbs => some
      { forward := fun xs =>
          (Tensor.map (fun x => Activation.smoothAbs x xs.2.1.item) xs.1, ())
        backward := fun xs g =>
          (Tensor.map (fun x => Activation.smoothAbsDeriv x xs.2.1.item) xs.1 *
            g.1, (), ())
        jvp? := some fun xs dxs =>
          (Tensor.map (fun x => Activation.smoothAbsDeriv x xs.2.1.item) xs.1 *
            dxs.1, ()) }
  | _, _, .safeDiv => some
      { forward := fun xs =>
          (Tensor.zipWith (fun x y => x / (y + Algebraic.defaultEpsilon)) xs.1 xs.2.1, ())
        backward := fun xs g =>
          (Tensor.zipWith (fun x y => x / (y + Algebraic.defaultEpsilon)) g.1 xs.2.1, (), ())
        jvp? := some fun xs dxs =>
          (Tensor.zipWith (fun x y => x / (y + Algebraic.defaultEpsilon)) dxs.1 xs.2.1, ()) }
  | _, _, .pow .scalar .frozen => some
      { forward := fun xs => (Tensor.pow xs.1 xs.2.1, ())
        backward := fun xs g =>
          (Tensor.ofFlatFn fun index =>
            Numeric.powBackwardBase Algebraic.isZero
              (Tensor.getFlat xs.1 index) (Tensor.getFlat xs.2.1 index)
              (Tensor.getFlat g.1 index), (), ())
        jvp? := some fun xs dxs =>
          (Tensor.ofFlatFn fun index =>
            Numeric.powBackwardBase Algebraic.isZero
              (Tensor.getFlat xs.1 index) (Tensor.getFlat xs.2.1 index)
              (Tensor.getFlat dxs.1 index), ()) }
  | _, _, .pow .scalar .live => some
      { forward := fun xs => (Tensor.pow xs.1 xs.2.1, ())
        backward := fun xs g =>
          let y := Tensor.pow xs.1 xs.2.1
          (Tensor.ofFlatFn fun index =>
            Numeric.powBackwardBase Algebraic.isZero
              (Tensor.getFlat xs.1 index) (Tensor.getFlat xs.2.1 index)
              (Tensor.getFlat g.1 index),
            Tensor.ofFlatFn fun index =>
              Numeric.powerExponentBackward Algebraic.isZero
                (Tensor.getFlat xs.1 index) (Tensor.getFlat xs.2.1 index)
                (Tensor.getFlat y index) (Tensor.getFlat g.1 index), ())
        prepare := fun xs flags =>
          let y := Tensor.pow xs.1 xs.2.1
          ⟨(y, ()), fun g =>
            (if flags.1 then
                some (Tensor.ofFlatFn fun index =>
                  Numeric.powBackwardBase Algebraic.isZero
                    (Tensor.getFlat xs.1 index) (Tensor.getFlat xs.2.1 index)
                    (Tensor.getFlat g.1 index))
              else none,
              if flags.2.1 then
                some (Tensor.ofFlatFn fun index =>
                  Numeric.powerExponentBackward Algebraic.isZero
                    (Tensor.getFlat xs.1 index) (Tensor.getFlat xs.2.1 index)
                    (Tensor.getFlat y index) (Tensor.getFlat g.1 index))
              else none, ())⟩
        prepare_eq := by intros; rfl
        jvp? := some fun xs dxs =>
          let y := Tensor.pow xs.1 xs.2.1
          (Tensor.ofFlatFn fun index =>
            let tangent := Numeric.powBackwardBase Algebraic.isZero
              (Tensor.getFlat xs.1 index) (Tensor.getFlat xs.2.1 index)
              (Tensor.getFlat dxs.1 index)
            let direction := Tensor.getFlat dxs.2.1 index
            if Algebraic.isZero direction then tangent
            else tangent + Numeric.powerExponentBackward Algebraic.isZero
              (Tensor.getFlat xs.1 index) (Tensor.getFlat xs.2.1 index)
              (Tensor.getFlat y index) direction, ()) }
  | _, _, .pow (.integer signed _) _ => some
      { forward := fun xs => (Tensor.zipWith (Word.pow signed) xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ()) }
  | _, _, .cumprod dim order => some
      { forward := fun xs => (Tensor.cumprod xs.1 dim order, ())
        backward := fun xs g => (Tensor.cumprodBackward xs.1 g.1 dim, ())
        jvp? := some fun xs dxs => (Tensor.cumprodJVP xs.1 dxs.1 dim, ()) }
  | _, _, .cummax dim order => some
      { forward := fun xs =>
          let running := Tensor.cummax xs.1 dim order
          (running.1, running.2, ())
        backward := fun xs g => (Tensor.cummaxBackward xs.1 g.1 dim order, ())
        jvp? := some fun xs dxs =>
          (Tensor.ofCoordFn fun c =>
            dxs.1 (Shape.Coord.update c dim ((Tensor.cummax xs.1 dim order).2 c)), (), ()) }
  | _, _, .cummin dim order => some
      { forward := fun xs =>
          let running := Tensor.cummin xs.1 dim order
          (running.1, running.2, ())
        backward := fun xs g => (Tensor.cumminBackward xs.1 g.1 dim order, ())
        jvp? := some fun xs dxs =>
          (Tensor.ofCoordFn fun c =>
            dxs.1 (Shape.Coord.update c dim ((Tensor.cummin xs.1 dim order).2 c)), (), ()) }
  | _, _, .mseLoss (s := s) reduction => some
      { forward := fun xs => (Tensor.scalar (Tensor.mseLoss xs.1 xs.2.1 reduction), ())
        backward := fun xs g =>
          let gradient := Tensor.scale (Tensor.mseLossBackward xs.1 xs.2.1 reduction)
            (Tensor.item g.1)
          (gradient, Tensor.neg gradient, ())
        jvp? := some fun xs dxs =>
          (Tensor.scalar (Tensor.sum
            (Tensor.mseLossBackward xs.1 xs.2.1 reduction * (dxs.1 - dxs.2.1))), ()) }
  | _, _, .l1Loss reduction => some
      { forward := fun xs => (Tensor.scalar (Tensor.l1Loss xs.1 xs.2.1 reduction), ())
        backward := fun xs g =>
          (Tensor.scale (Tensor.l1LossBackward xs.1 xs.2.1 reduction) g.1.item, (), ())
        jvp? := some fun xs dxs =>
          (Tensor.scalar (Tensor.dot (Tensor.l1LossBackward xs.1 xs.2.1 reduction) dxs.1), ()) }
  | _, _, .huberLoss reduction => some
      { forward := fun xs =>
          (Tensor.scalar (Tensor.huberLoss xs.1 xs.2.1 xs.2.2.1.item reduction), ())
        backward := fun xs g =>
            (Tensor.scale (Tensor.huberLossBackward xs.1 xs.2.1 xs.2.2.1.item reduction) g.1.item,
              (), (), ())
        jvp? := some fun xs dxs =>
          (Tensor.scalar (Tensor.dot
            (Tensor.huberLossBackward xs.1 xs.2.1 xs.2.2.1.item reduction) dxs.1), ()) }
  | _, _, .hingeLoss reduction => some
      { forward := fun xs => (Tensor.scalar (Tensor.hingeLoss xs.1 xs.2.1 reduction), ())
        backward := fun xs g =>
          (Tensor.scale (Tensor.hingeLossBackward xs.1 xs.2.1 reduction) g.1.item, (), ())
        jvp? := some fun xs dxs =>
          (Tensor.scalar (Tensor.dot (Tensor.hingeLossBackward xs.1 xs.2.1 reduction) dxs.1), ()) }
  | _, _, .poissonNLLLoss reduction => some
      { forward := fun xs => (Tensor.scalar (Tensor.poissonNLLLoss xs.1 xs.2.1 reduction), ())
        backward := fun xs g =>
          (Tensor.poissonNLLLossBackwardSeeded xs.1 xs.2.1 (Tensor.full _ g.1.item) reduction,
            (), ())
        jvp? := some fun xs dxs =>
          (Tensor.scalar
            (Tensor.sum (Tensor.poissonNLLLossBackwardSeeded xs.1 xs.2.1 dxs.1 reduction)), ()) }
  | _, _, .logCoshLoss reduction => some
      { forward := fun xs => (Tensor.scalar (Tensor.logCoshLoss xs.1 xs.2.1 reduction), ())
        backward := fun xs g =>
          (Tensor.scale (Tensor.logCoshLossBackward xs.1 xs.2.1 reduction) g.1.item, (), ())
        jvp? := some fun xs dxs =>
          (Tensor.scalar
            (Tensor.dot (Tensor.logCoshLossBackward xs.1 xs.2.1 reduction) dxs.1), ()) }
  | _, _, .binaryCrossEntropy reduction => some
      { forward := fun xs =>
          (Tensor.scalar (Tensor.binaryCrossEntropy xs.1 xs.2.1 xs.2.2.1.item reduction), ())
        backward := fun xs g =>
          (Tensor.binaryCrossEntropyBackwardSeeded xs.1 xs.2.1 (Tensor.full _ g.1.item)
              xs.2.2.1.item reduction, (), (), ())
        jvp? := some fun xs dxs =>
          (Tensor.scalar (Tensor.sum
            (Tensor.binaryCrossEntropyBackwardSeeded xs.1 xs.2.1 dxs.1 xs.2.2.1.item reduction)),
            ()) }
  | _, _, .binaryCrossEntropyWithLogits => some
      { forward := fun xs => (Tensor.binaryCrossEntropyWithLogits xs.1 xs.2.1, ())
        backward := fun xs g =>
          let (dx, dy) := Tensor.binaryCrossEntropyWithLogitsBackward xs.1 xs.2.1 g.1
          (dx, dy, ())
        jvp? := some fun xs dxs =>
          (Tensor.binaryCrossEntropyWithLogitsJvp xs.1 xs.2.1 dxs.1 dxs.2.1, ()) }
  | _, _, .cosineLoss dims keepdim => some
      { forward := fun xs => (Tensor.cosineLoss xs.1 xs.2.1 dims keepdim xs.2.2.1.item, ())
        backward := fun xs g =>
          (Tensor.cosineLossBackward xs.1 xs.2.1 dims keepdim xs.2.2.1.item g.1, (), (), ())
        jvp? := some fun xs dxs =>
          (Tensor.cosineLossJvp xs.1 xs.2.1 dxs.1 dims keepdim xs.2.2.1.item, ()) }
  | _, _, .crossEntropy dim reduction .logits => some
      { forward := fun xs =>
          (Tensor.scalar (Tensor.crossEntropy .logits xs.1 xs.2.1 dim reduction), ())
        backward := fun xs g =>
          (Tensor.scale (Tensor.crossEntropyBackwardInput .logits xs.1 xs.2.1 dim reduction)
              g.1.item,
            Tensor.crossEntropyBackwardTarget .logits xs.1 dim g.1.item reduction, ())
        jvp? := some fun xs dxs =>
          (Tensor.scalar (Tensor.dot
              (Tensor.crossEntropyBackwardInput .logits xs.1 xs.2.1 dim reduction) dxs.1 +
            Tensor.crossEntropy .logits xs.1 dxs.2.1 dim reduction), ()) }
  | _, _, .crossEntropy dim reduction .probabilities => some
      { forward := fun xs =>
          (Tensor.scalar
            (Tensor.crossEntropy (.probabilities xs.2.2.1.item) xs.1 xs.2.1 dim reduction), ())
        backward := fun xs g =>
          (Tensor.crossEntropyBackwardInputSeeded xs.2.2.1.item xs.1 xs.2.1
              (Tensor.full _ g.1.item) dim reduction,
            Tensor.crossEntropyBackwardTarget (.probabilities xs.2.2.1.item) xs.1 dim g.1.item
              reduction,
            (), ())
        jvp? := some fun xs dxs =>
          (Tensor.scalar (Tensor.sum
              (Tensor.crossEntropyBackwardInputSeeded xs.2.2.1.item xs.1 xs.2.1 dxs.1 dim
                reduction) +
            Tensor.crossEntropy (.probabilities xs.2.2.1.item) xs.1 dxs.2.1 dim reduction),
            ()) }
  | _, _, .distillLoss dim reduction => some
      { forward := fun xs => (Tensor.scalar (Tensor.distillLoss dim xs.1 xs.2.1 reduction), ())
        backward := fun xs g =>
          (Tensor.scale (Tensor.distillLossBackward dim xs.1 xs.2.1 reduction) g.1.item, (), ())
        jvp? := some fun xs dxs =>
          (Tensor.scalar
            (Tensor.dot (Tensor.distillLossBackward dim xs.1 xs.2.1 reduction) dxs.1), ()) }
  | _, _, .reshape (s := s) (t := t) h => some
      { forward := fun xs => (Tensor.reshape (source := s) xs.1 t h, ())
        backward := fun _ g => (Tensor.reshape (source := t) g.1 s h.symm, ())
        jvp? := some fun _ dxs => (Tensor.reshape (source := s) dxs.1 t h, ()) }
  | _, _, .reshape (s := s) (t := t) h .bool
  | _, _, .reshape (s := s) (t := t) h (.integer _ _) => some
      { forward := fun xs => (Tensor.reshape (source := s) xs.1 t h, ())
        backward := fun _ _ => ((), ()) }
  | _, _, .permute (s := s) perm out hout => some
      { forward := fun xs => (Tensor.permute xs.1 perm out hout, ())
        backward := fun _ g =>
          (Tensor.permute g.1 (s.unpermute perm hout) s (s.permute_unpermute perm hout).symm, ())
        jvp? := some fun _ dxs => (Tensor.permute dxs.1 perm out hout, ()) }
  | _, _, .permute perm out hout .bool | _, _, .permute perm out hout (.integer _ _) => some
      { forward := fun xs => (Tensor.permute xs.1 perm out hout, ())
        backward := fun _ _ => ((), ()) }
  | _, _, .broadcast dims h => some
      { forward := fun xs => (Tensor.broadcast xs.1 _ dims h, ())
        backward := fun _ g => (Tensor.broadcastBackward dims h g.1, ())
        jvp? := some fun _ dxs => (Tensor.broadcast dxs.1 _ dims h, ()) }
  | _, _, .broadcast dims h .bool | _, _, .broadcast dims h (.integer _ _) => some
      { forward := fun xs => (Tensor.broadcast xs.1 _ dims h, ())
        backward := fun _ _ => ((), ()) }
  | _, _, .fullLike (s := s) => some
      { forward := fun xs => (Tensor.full s xs.2.1.item, ())
        backward := fun xs _ => (Tensor.map (fun _ => 0) xs.1, (), ())
        jvp? := some fun _ _ => (Tensor.full _ 0, ()) }
  | _, _, .dropout => some
      { forward := fun xs =>
          (Dropout.masked xs.2.2.1.item (Tensor.ge xs.2.1 (Tensor.full _ xs.2.2.1.item))
            xs.1, ())
        backward := fun xs g =>
          (Dropout.masked xs.2.2.1.item
            (Tensor.ge xs.2.1 (Tensor.full _ xs.2.2.1.item)) g.1, (), (), ())
        jvp? := some fun xs dxs =>
          (Dropout.masked xs.2.2.1.item (Tensor.ge xs.2.1 (Tensor.full _ xs.2.2.1.item))
            dxs.1, ()) }
  | _, _, .embedding => some
      { forward := fun xs => (Tensor.embedding xs.1 xs.2.1, ())
        backward := fun xs g => (Tensor.embeddingBackward xs.2.1 g.1, (), ())
        jvp? := some fun xs dxs => (Tensor.embedding dxs.1 xs.2.1, ()) }
  | _, _, .matmul _ _ hl hr broadcastA broadcastB order => some
      { forward := fun xs =>
          (Tensor.reshape (Tensor.batchMatmul broadcastA broadcastB
              (Tensor.reshape xs.1 _ (Shape.size_matmulLeft hl _ _))
              (Tensor.reshape xs.2.1 _ (Shape.size_matmulRight hr _ _)) order)
            _ (Shape.size_matmulOut hl hr _).symm, ())
        backward := fun xs g =>
          let gradients := Tensor.batchMatmulBackward broadcastA broadcastB
            (Tensor.reshape xs.1 _ (Shape.size_matmulLeft hl _ _))
            (Tensor.reshape xs.2.1 _ (Shape.size_matmulRight hr _ _))
            (Tensor.reshape g.1 _ (Shape.size_matmulOut hl hr _))
          (Tensor.reshape gradients.1 _ (Shape.size_matmulLeft hl _ _).symm,
            Tensor.reshape gradients.2 _ (Shape.size_matmulRight hr _ _).symm, ())
        jvp? := some fun xs dxs =>
          (Tensor.reshape (Tensor.batchMatmul broadcastA broadcastB
                (Tensor.reshape dxs.1 _ (Shape.size_matmulLeft hl _ _))
                (Tensor.reshape xs.2.1 _ (Shape.size_matmulRight hr _ _)) order +
              Tensor.batchMatmul broadcastA broadcastB
                (Tensor.reshape xs.1 _ (Shape.size_matmulLeft hl _ _))
                (Tensor.reshape dxs.2.1 _ (Shape.size_matmulRight hr _ _)) order)
            _ (Shape.size_matmulOut hl hr _).symm, ()) }
  | _, _, .scaledMatmul _ _ hl hr broadcastA broadcastB order => some
      { forward := fun xs =>
          (Tensor.reshape (Attention.scaledMatmul broadcastA broadcastB
              (Tensor.reshape xs.1 _ (Shape.size_matmulLeft hl _ _))
              (Tensor.reshape xs.2.1 _ (Shape.size_matmulRight hr _ _)) xs.2.2.1.item order)
            _ (Shape.size_matmulOut hl hr _).symm, ())
        backward := fun xs g =>
          let gradients := Attention.scaledMatmulBackward broadcastA broadcastB
            (Tensor.reshape xs.1 _ (Shape.size_matmulLeft hl _ _))
            (Tensor.reshape xs.2.1 _ (Shape.size_matmulRight hr _ _))
            (Tensor.reshape g.1 _ (Shape.size_matmulOut hl hr _)) xs.2.2.1.item
          (Tensor.reshape gradients.1 _ (Shape.size_matmulLeft hl _ _).symm,
            Tensor.reshape gradients.2 _ (Shape.size_matmulRight hr _ _).symm, (), ())
        jvp? := some fun xs dxs =>
          (Tensor.reshape (Attention.scaledMatmulJVP broadcastA broadcastB
              (Tensor.reshape xs.1 _ (Shape.size_matmulLeft hl _ _))
              (Tensor.reshape dxs.1 _ (Shape.size_matmulLeft hl _ _))
              (Tensor.reshape xs.2.1 _ (Shape.size_matmulRight hr _ _))
              (Tensor.reshape dxs.2.1 _ (Shape.size_matmulRight hr _ _)) xs.2.2.1.item)
            _ (Shape.size_matmulOut hl hr _).symm, ()) }
  | _, _, .conv (s := s) (k := k) dims stride padLow padHigh dilation groups hlead hx hy valid =>
    some
      { forward := fun xs =>
          (Tensor.reshape
            (Tensor.conv (Tensor.reshape xs.2.2.1 _ (Shape.size_eq_of_expandAxis hlead hx)) xs.1
                dims stride padLow padHigh (fun _ => 1) dilation groups 1 valid +
              Tensor.broadcast xs.2.1
                (s.conv k dims stride padLow padHigh (fun _ => 1) dilation 1) (fun _ =>
                  dims.output stride padLow padHigh (fun _ => 1) dilation 1 ⟨1, by omega⟩)
                (dims.broadcastDims_conv stride padLow padHigh (fun _ => 1) dilation 1))
            _ (Shape.size_conv_expandAxis hlead hy), ())
        backward := fun xs g =>
          (Tensor.convBackwardWeight (Tensor.reshape xs.2.2.1 _
              (Shape.size_eq_of_expandAxis hlead hx)) dims stride padLow padHigh (fun _ => 1)
              dilation groups 1 valid
              (Tensor.reshape g.1 _ (Shape.size_conv_expandAxis hlead hy).symm),
            Tensor.castShape
                (Tensor.reduce .sum
                  (Tensor.reshape g.1 _ (Shape.size_conv_expandAxis hlead hy).symm)
                (Shape.otherAxes (s.conv k dims stride padLow padHigh (fun _ =>
                1) dilation 1) [dims.output stride padLow padHigh (fun _ =>
                1) dilation 1 ⟨1, by omega⟩]) false)
              (Shape.reduce_conv_otherAxes dims stride padLow padHigh (fun _ => 1) dilation 1),
            Tensor.reshape (Tensor.convBackwardInput xs.1 dims stride padLow padHigh (fun _ => 1)
              dilation groups 1 valid
              (Tensor.reshape g.1 _ (Shape.size_conv_expandAxis hlead hy).symm)) _
              (Shape.size_eq_of_expandAxis hlead hx).symm, ())
        prepare := fun xs flags =>
          ⟨(Tensor.reshape
            (Tensor.conv (Tensor.reshape xs.2.2.1 _ (Shape.size_eq_of_expandAxis hlead hx)) xs.1
                dims stride padLow padHigh (fun _ => 1) dilation groups 1 valid +
              Tensor.broadcast xs.2.1
                (s.conv k dims stride padLow padHigh (fun _ => 1) dilation 1) (fun _ =>
                  dims.output stride padLow padHigh (fun _ => 1) dilation 1 ⟨1, by omega⟩)
                (dims.broadcastDims_conv stride padLow padHigh (fun _ => 1) dilation 1))
            _ (Shape.size_conv_expandAxis hlead hy), ()), fun g =>
          (if flags.1 then some (
              Tensor.convBackwardWeight (Tensor.reshape xs.2.2.1 _
                (Shape.size_eq_of_expandAxis hlead hx)) dims stride padLow padHigh (fun _ => 1)
                dilation groups 1 valid
                (Tensor.reshape g.1 _ (Shape.size_conv_expandAxis hlead hy).symm))
              else none,
            if flags.2.1 then some (
              Tensor.castShape
                  (Tensor.reduce .sum
                    (Tensor.reshape g.1 _ (Shape.size_conv_expandAxis hlead hy).symm)
                  (Shape.otherAxes (s.conv k dims stride padLow padHigh (fun _ =>
                  1) dilation 1) [dims.output stride padLow padHigh (fun _ =>
                  1) dilation 1 ⟨1, by omega⟩]) false)
                (Shape.reduce_conv_otherAxes dims stride padLow padHigh (fun _ => 1) dilation 1))
              else none,
            if flags.2.2.1 then some (
              Tensor.reshape (Tensor.convBackwardInput xs.1 dims stride padLow padHigh (fun _ => 1)
                dilation groups 1 valid
                (Tensor.reshape g.1 _ (Shape.size_conv_expandAxis hlead hy).symm)) _
                (Shape.size_eq_of_expandAxis hlead hx).symm)
              else none,
            ())⟩
        prepare_eq := by intros; rfl
        jvp? := some fun xs dxs =>
          let bias (b : Tensor α [k.extent (dims.kernel ⟨0, by omega⟩)]) :=
            Tensor.broadcast b (s.conv k dims stride padLow padHigh (fun _ => 1) dilation 1)
              (fun _ => dims.output stride padLow padHigh (fun _ => 1) dilation 1 ⟨1, by omega⟩)
              (dims.broadcastDims_conv stride padLow padHigh (fun _ => 1) dilation 1)
          (Tensor.reshape
            ((Tensor.conv (Tensor.reshape dxs.2.2.1 _ (Shape.size_eq_of_expandAxis hlead hx)) xs.1
                  dims stride padLow padHigh (fun _ => 1) dilation groups 1 valid +
                bias (Tensor.full _ (0 : α))) +
              (Tensor.conv (Tensor.reshape xs.2.2.1 _ (Shape.size_eq_of_expandAxis hlead hx))
                  dxs.1 dims stride padLow padHigh (fun _ => 1) dilation groups 1 valid +
                bias dxs.2.1))
            _ (Shape.size_conv_expandAxis hlead hy), ()) }
  | _, _, .pool op window ceilMode order => some
      { forward := fun xs =>
          (Tensor.pool op xs.1 window ceilMode order, ())
        backward := fun xs g =>
          (Tensor.poolBackward op xs.1 window ceilMode g.1, ())
        jvp? := some fun xs dxs =>
          (Tensor.poolJVP op xs.1 dxs.1 window ceilMode, ()) }
  | _, _, .smoothMaxPool window ceilMode =>
    some
      { forward := fun xs =>
          (Tensor.smoothMaxPool xs.2.1.item xs.1 window ceilMode, ())
        backward := fun xs g =>
          (Tensor.smoothMaxPoolBackward xs.2.1.item xs.1 window ceilMode g.1, (), ())
        validate := fun xs =>
          if xs.2.1.item == 0 || !(xs.2.1.item - xs.2.1.item == 0) then
            .error "autograd: smooth_max_pool requires finite nonzero beta"
          else .ok ()
        jvp? := some fun xs dxs =>
          (Tensor.smoothMaxPoolJVP xs.2.1.item xs.1 dxs.1 window ceilMode, ()) }
  | _, _, .layerNorm (seqLen := seqLen) (embedDim := embedDim) (normalized := normalized) (x := x)
      hlead hnormalized hx =>
    some
      { forward := fun xs =>
          (Tensor.reshape (Tensor.layerNorm (Tensor.reshape xs.1 [seqLen, embedDim]
              (Shape.size_eq_of_append hlead hnormalized hx)) [⟨1, Nat.one_lt_two⟩]
              (Tensor.reshape xs.2.1 [embedDim] (Shape.size_eq_vector hnormalized))
              (Tensor.reshape xs.2.2.1 [embedDim] (Shape.size_eq_vector hnormalized))
              xs.2.2.2.1.item) x (Shape.size_eq_of_append hlead hnormalized hx).symm, ())
        backward := fun xs g =>
          let gradients := LayerNorm.backward
            (input := Tensor.reshape xs.1 [seqLen, embedDim]
              (Shape.size_eq_of_append hlead hnormalized hx))
            (scale := Tensor.reshape xs.2.1 [embedDim] (Shape.size_eq_vector hnormalized))
            (outputGradient := Tensor.reshape g.1 [seqLen, embedDim]
              (Shape.size_eq_of_append hlead hnormalized hx)) (epsilon := xs.2.2.2.1.item)
          (Tensor.reshape gradients.input x (Shape.size_eq_of_append hlead hnormalized hx).symm,
            Tensor.reshape gradients.scale normalized (Shape.size_eq_vector hnormalized).symm,
            Tensor.reshape gradients.bias normalized (Shape.size_eq_vector hnormalized).symm, (),
            ())
        jvp? := some fun xs dxs =>
          (Tensor.reshape (LayerNorm.jvp
            (x := Tensor.reshape xs.1 [seqLen, embedDim]
              (Shape.size_eq_of_append hlead hnormalized hx))
            (tangent := Tensor.reshape dxs.1 [seqLen, embedDim]
              (Shape.size_eq_of_append hlead hnormalized hx))
            (gamma := Tensor.reshape xs.2.1 [embedDim] (Shape.size_eq_vector hnormalized))
            (dgamma := Tensor.reshape dxs.2.1 [embedDim] (Shape.size_eq_vector hnormalized))
            (_beta := Tensor.reshape xs.2.2.1 [embedDim] (Shape.size_eq_vector hnormalized))
            (dbeta := Tensor.reshape dxs.2.2.1 [embedDim] (Shape.size_eq_vector hnormalized))
            (epsilon := xs.2.2.2.1.item)) x (Shape.size_eq_of_append hlead hnormalized hx).symm,
            ()) }
  | _, _, .batchNorm dim => some
      { forward := fun xs =>
          (BatchNorm.ofChannelFirst dim (Tensor.batchNorm (BatchNorm.toChannelFirst xs.1 dim)
            ⟨0, Nat.succ_pos _⟩ xs.2.1 xs.2.2.1 .batch xs.2.2.2.1.item), ())
        backward := fun xs g =>
          let gradients := BatchNorm.backward (x := BatchNorm.toChannelFirst xs.1 dim)
            (gamma := xs.2.1) (gradOutput := BatchNorm.toChannelFirst g.1 dim)
            (epsilon := xs.2.2.2.1.item)
          (BatchNorm.ofChannelFirst dim gradients.input, gradients.scale, gradients.bias, (), ())
        jvp? := some fun xs dxs =>
          (BatchNorm.ofChannelFirst dim (BatchNorm.jvp (x := BatchNorm.toChannelFirst xs.1 dim)
            (tangent := BatchNorm.toChannelFirst dxs.1 dim) (gamma := xs.2.1) (dgamma := dxs.2.1)
            (_beta := xs.2.2.1) (dbeta := dxs.2.2.1) (epsilon := xs.2.2.2.1.item)), ()) }
  | _, _, .batchNormRunning (s := s) dim => some
      { forward := fun xs =>
          (Tensor.batchNorm xs.1 dim xs.2.1 xs.2.2.1 (.running xs.2.2.2.1 xs.2.2.2.2.1)
            xs.2.2.2.2.2.1.item, ())
        backward := fun xs g =>
          let gradients := BatchNorm.runningBackward xs.1 dim xs.2.1 xs.2.2.2.1 xs.2.2.2.2.1
            xs.2.2.2.2.2.1.item g.1
          (gradients.input, gradients.scale, gradients.bias, (), (), (),
            ())
        jvp? := some fun xs dxs =>
          let spread := fun t : Tensor α [s.extent dim] =>
            Tensor.broadcast t s _ (s.broadcastDims_axis dim)
          let epsilon := xs.2.2.2.2.2.1.item
          let std := spread (Tensor.map (BatchNorm.runningStd · epsilon) xs.2.2.2.2.1)
          (((dxs.1 * spread xs.2.1) / std +
              BatchNorm.runningNormalized xs.1 dim xs.2.2.2.1 xs.2.2.2.2.1 epsilon *
                spread dxs.2.1) + spread dxs.2.2.1, ()) }
  | _, _, .multiheadAttention (batch := batch) (n := n) (numHeads := numHeads)
      (dModel := dModel) (headDim := headDim) _ masking => some
      { forward := fun xs =>
          (Tensor.mapLeading batch (fun x => MultiheadAttention.forward
            (mha := ⟨xs.1, xs.2.1, xs.2.2.1, xs.2.2.2.1⟩) (query := x) (keyValue := x)
            (mask := Op.maskOf masking xs.2.2.2.2.2))
            xs.2.2.2.2.1, ())
        backward := fun xs g =>
          let mha : MultiheadAttention α numHeads dModel headDim :=
            ⟨xs.1, xs.2.1, xs.2.2.1, xs.2.2.2.1⟩
          let gradients := MultiheadAttention.batchBackward mha (Op.maskOf masking xs.2.2.2.2.2)
            batch xs.2.2.2.2.1 g.1
          let parameters := MultiheadAttention.sum mha gradients.2
          (parameters.queryWeight, parameters.keyWeight, parameters.valueWeight,
            parameters.outputWeight, gradients.1, Op.maskTangents masking)
        order := match masking with
          | .masked => [4, 0, 1, 2, 3, 5]
          | .unmasked => [4, 0, 1, 2, 3]
        order_perm := by
          cases masking
          · exact (by decide : ([4, 0, 1, 2, 3] : List (Fin 5)).Perm (List.finRange 5))
          · exact (by decide : ([4, 0, 1, 2, 3, 5] : List (Fin 6)).Perm (List.finRange 6))
        jvp? := some fun xs dxs =>
          (Tensor.zipEach batch [n, dModel] (fun (x dx : Tensor α [n, dModel]) =>
            MultiheadAttention.jvp (mha := ⟨xs.1, xs.2.1, xs.2.2.1, xs.2.2.2.1⟩)
              (dmha := ⟨dxs.1, dxs.2.1, dxs.2.2.1, dxs.2.2.2.1⟩) (x := x) (dx := dx)
              (mask := Op.maskOf masking xs.2.2.2.2.2)) xs.2.2.2.2.1 dxs.2.2.2.2.1, ()) }
  | _, _, .convTranspose (s := s) (k :=
      k) dims stride padLow padHigh outputPadding dilation groups => some
      { forward := fun xs =>
          ((Tensor.convTranspose xs.2.2.1 xs.1 dims stride padLow padHigh outputPadding
              dilation groups) +
            (Tensor.broadcast xs.2.1
                (s.convTranspose k dims stride padLow padHigh outputPadding dilation groups)
                (fun _ =>
                dims.transposeOutput stride padLow padHigh outputPadding dilation groups ⟨1,
                by omega⟩)
              (dims.broadcastDims_convTranspose stride padLow padHigh outputPadding dilation
                  groups)), ())
        backward := fun xs g =>
          (Tensor.convTransposeBackwardWeight xs.2.2.1 dims stride padLow padHigh outputPadding
              dilation groups g.1,
            Tensor.castShape
                (Tensor.reduce .sum g.1
                (Shape.otherAxes
                (s.convTranspose k dims stride padLow padHigh outputPadding dilation
                groups) [dims.transposeOutput stride padLow padHigh outputPadding dilation groups
                ⟨1, by omega⟩]) false)
              (Shape.reduce_convTranspose_otherAxes dims stride padLow padHigh outputPadding
                  dilation
                groups),
            Tensor.convTransposeBackwardInput xs.1 dims stride padLow padHigh outputPadding dilation
              groups g.1, ())
        prepare := fun xs flags =>
          ⟨((Tensor.convTranspose xs.2.2.1 xs.1 dims stride padLow padHigh outputPadding
              dilation groups) +
            (Tensor.broadcast xs.2.1
                (s.convTranspose k dims stride padLow padHigh outputPadding dilation groups)
                (fun _ =>
                dims.transposeOutput stride padLow padHigh outputPadding dilation groups ⟨1,
                by omega⟩)
              (dims.broadcastDims_convTranspose stride padLow padHigh outputPadding dilation
                  groups)), ()), fun g =>
          (if flags.1 then some (
              Tensor.convTransposeBackwardWeight xs.2.2.1 dims stride padLow padHigh outputPadding
                dilation groups g.1)
              else none,
            if flags.2.1 then some (
              Tensor.castShape
                  (Tensor.reduce .sum g.1
                  (Shape.otherAxes
                  (s.convTranspose k dims stride padLow padHigh outputPadding dilation
                  groups) [dims.transposeOutput stride padLow padHigh outputPadding dilation groups
                  ⟨1, by omega⟩]) false)
                (Shape.reduce_convTranspose_otherAxes dims stride padLow padHigh outputPadding
                    dilation
                  groups))
              else none,
            if flags.2.2.1 then some (
              Tensor.convTransposeBackwardInput xs.1 dims stride padLow padHigh outputPadding
                dilation
                groups g.1)
              else none,
            ())⟩
        prepare_eq := by intros; rfl
        jvp? := some fun xs dxs =>
          let bias (b : Tensor α [groups * k.extent (dims.kernel ⟨0, by omega⟩)]) :=
            Tensor.broadcast b
              (s.convTranspose k dims stride padLow padHigh outputPadding dilation groups)
              (fun _ =>
                dims.transposeOutput stride padLow padHigh outputPadding dilation groups ⟨1,
                by omega⟩)
              (dims.broadcastDims_convTranspose stride padLow padHigh outputPadding dilation groups)
          (((Tensor.convTranspose dxs.2.2.1 xs.1 dims stride padLow padHigh outputPadding
                dilation groups) +
              bias (Tensor.full _ (0 : α))) +
            ((Tensor.convTranspose xs.2.2.1 dxs.1 dims stride padLow padHigh outputPadding
                dilation groups) +
              bias dxs.2.1), ()) }
  | _, _, .eq => some
      { forward := fun xs => (Tensor.eq xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ()) }
  | _, _, .eq (.integer _ _) => some
      { forward := fun xs => (Tensor.zipWith (fun x y => decide (x = y)) xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ()) }
  | _, _, .ne => some
      { forward := fun xs => (Tensor.ne xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ()) }
  | _, _, .ne (.integer _ _) => some
      { forward := fun xs => (Tensor.zipWith (fun x y => decide (x ≠ y)) xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ()) }
  | _, _, .lt => some
      { forward := fun xs => (Tensor.lt xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ()) }
  | _, _, .lt (.integer signed _) => some
      { forward := fun xs => (Tensor.zipWith (Word.isLess signed) xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ()) }
  | _, _, .le => some
      { forward := fun xs => (Tensor.le xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ()) }
  | _, _, .le (.integer signed _) => some
      { forward := fun xs => (Tensor.zipWith (Word.isAtMost signed) xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ()) }
  | _, _, .gt => some
      { forward := fun xs => (Tensor.gt xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ()) }
  | _, _, .gt (.integer signed _) => some
      { forward := fun xs => (Tensor.zipWith (fun x y => Word.isLess signed y x) xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ()) }
  | _, _, .ge => some
      { forward := fun xs => (Tensor.ge xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ()) }
  | _, _, .ge (.integer signed _) => some
      { forward := fun xs => (Tensor.zipWith (fun x y => Word.isAtMost signed y x) xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ()) }
  | _, _, .isNaN => some
      { forward := fun xs => (Tensor.isNaN xs.1, ())
        backward := fun _ _ => ((), ()) }
  | _, _, .isInf => some
      { forward := fun xs => (Tensor.isInf xs.1, ())
        backward := fun _ _ => ((), ()) }
  | _, _, .isFinite => some
      { forward := fun xs => (Tensor.isFinite xs.1, ())
        backward := fun _ _ => ((), ()) }
  | _, _, .logicalNot => some
      { forward := fun xs => (Tensor.logicalNot xs.1, ())
        backward := fun _ _ => ((), ()) }
  | _, _, .logicalAnd => some
      { forward := fun xs => (Tensor.logicalAnd xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ()) }
  | _, _, .logicalOr => some
      { forward := fun xs => (Tensor.logicalOr xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ()) }
  | _, _, .logicalXor => some
      { forward := fun xs => (Tensor.logicalXor xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ()) }
  | _, _, .bitwiseAnd => some
      { forward := fun xs => (Tensor.zipWith (· &&& ·) xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ()) }
  | _, _, .bitwiseOr => some
      { forward := fun xs => (Tensor.zipWith (· ||| ·) xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ()) }
  | _, _, .bitwiseXor => some
      { forward := fun xs => (Tensor.zipWith (· ^^^ ·) xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ()) }
  | _, _, .bitwiseLeftShift => some
      { forward := fun xs => (Tensor.zipWith Word.shiftLeft xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ()) }
  | _, _, .shiftRight arithmetic => some
      { forward := fun xs => (Tensor.zipWith (Word.shiftRight arithmetic) xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ()) }
  | _, _, .bitwiseNot => some
      { forward := fun xs => (Tensor.map (~~~ ·) xs.1, ())
        backward := fun _ _ => ((), ()) }
  | _, _, .populationCount => some
      { forward := fun xs => (Tensor.map BitVec.cpop xs.1, ())
        backward := fun _ _ => ((), ()) }
  | _, _, .countLeadingZeros => some
      { forward := fun xs => (Tensor.map BitVec.clz xs.1, ())
        backward := fun _ _ => ((), ()) }
  | _, _, @Op.mulhi signed _ _ => some
      { forward := fun xs => (Tensor.zipWith (Word.mulhi signed) xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ()) }
  | _, _, .bitcast _ (.integer _) (.integer _) => some
      { forward := fun xs => (xs.1, ())
        backward := fun _ _ => ((), ())
        numerical := false }
  | _, _, .bitcast width .scalar (.integer _) => match Op.Capabilities.bits? (α := α) with
    | some instance_ => haveI := instance_
      if h : Numeric.Word.width α = width then some
        { forward := fun xs => (Tensor.map (fun (x : α) => (Numeric.Word.toBits x).cast h) xs.1, ())
          backward := fun _ _ => ((), ())
          numerical := false }
      else none
    | none => none
  | _, _, .bitcast width (.integer _) .scalar => match Op.Capabilities.bits? (α := α) with
    | some instance_ => haveI := instance_
      if h : Numeric.Word.width α = width then some
        { forward := fun xs =>
            (Tensor.map (fun (b : BitVec width) => Numeric.Word.ofBits (α := α) (b.cast h.symm))
              xs.1, ())
          backward := fun _ _ => ((), ())
          jvp? := some fun _ _ => (Tensor.full _ 0, ())
          numerical := false }
      else none
    | none => none
  | _, _, .bitcast width .scalar .scalar => match Op.Capabilities.bits? (α := α) with
    | some instance_ => haveI := instance_
      if Numeric.Word.width α = width then some
        { forward := fun xs => (xs.1, ())
          backward := fun _ _ => ((), ())
          jvp? := some fun _ _ => (Tensor.full _ 0, ())
          numerical := false }
      else none
    | none => none
  | _, _, .cbrt => match Op.Capabilities.cbrt? (α := α) with
    | some instance_ => haveI := instance_; some
      { forward := fun xs => (Tensor.map Cbrt.cbrt xs.1, ())
        backward := fun xs g => (Tensor.zipWith (fun x seed =>
          let y := Cbrt.cbrt x
          seed * (((1 / 3 : Rat) : α) * (1 / (y * y)))) xs.1 g.1, ())
        jvp? := some fun xs dxs => (Tensor.zipWith (fun x dx =>
          let y := Cbrt.cbrt x
          dx * (((1 / 3 : Rat) : α) * (1 / (y * y)))) xs.1 dxs.1, ()) }
    | none => none
  | _, _, @Op.special orders f s => match Op.Capabilities.special? (α := α) with
    | some instance_ => haveI := instance_; some
      { forward := fun xs =>
          (Tensor.special f orders.get (List.TProd.parts (fun _ => Port.value s) orders xs), ())
        backward := fun xs g => List.TProd.ofParts (fun _ => Port.value s) orders fun i =>
          Tensor.ofCoordFn fun c =>
              g.1 c * SpecialFunctions.deriv f (orders.get + Pi.single i 1)
            fun j => List.TProd.parts (fun _ => Port.value s) orders xs j c
        jvp? := some fun xs dxs => (Tensor.ofCoordFn fun c => SpecialFunctions.leftSum fun i =>
          List.TProd.parts (fun _ => Port.value s) orders dxs i c *
            SpecialFunctions.deriv f (orders.get + Pi.single i 1)
              fun j => List.TProd.parts (fun _ => Port.value s) orders xs j c, ()) }
    | none => none
  | _, _, .nextafter => match Op.Capabilities.nextafter? (α := α) with
    | some instance_ => haveI := instance_; some
      { forward := fun xs => (Tensor.zipWith NextAfter.nextafter xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ())
        jvp? := some fun _ _ => (Tensor.full _ 0, ()) }
    | none => none
  | _, _, .argmax dim keepdim h => some
      { forward := fun xs => (Tensor.argmax xs.1 dim keepdim h, ())
        backward := fun _ _ => ((), ()) }
  | _, _, .argmin dim keepdim h => some
      { forward := fun xs => (Tensor.argmin xs.1 dim keepdim h, ())
        backward := fun _ _ => ((), ()) }
  | _, _, .flip dims => some
      { forward := fun xs => (Tensor.flip xs.1 dims, ())
        backward := fun _ g => (Tensor.flip g.1 dims, ())
        jvp? := some fun _ dxs => (Tensor.flip dxs.1 dims, ()) }
  | _, _, .flip dims .bool | _, _, .flip dims (.integer _ _) => some
      { forward := fun xs => (Tensor.flip xs.1 dims, ())
        backward := fun _ _ => ((), ()) }
  | _, _, .broadcastedIota s dim => some
      { forward := fun _ => (Tensor.broadcastedIota s dim, ())
        backward := fun _ _ => () }
  | _, _, .cast .bool => some
      { forward := fun xs => (Tensor.map (fun b => if b then (1 : α) else 0) xs.1, ())
        backward := fun _ _ => ((), ())
        jvp? := some fun _ _ => (Tensor.full _ 0, ()) }
  | _, _, .cast (.index _) => some
      { forward := fun xs => (Tensor.map (fun j => ((j.val : Nat) : α)) xs.1, ())
        backward := fun _ _ => ((), ())
        jvp? := some fun _ _ => (Tensor.full _ 0, ()) }
  | _, _, .cast (.integer signed _) => some
      { forward := fun xs => (Tensor.map (fun w =>
          let v := Word.toInteger signed w
          if v < 0 then -((v.natAbs : Nat) : α) else ((v.toNat : Nat) : α)) xs.1, ())
        backward := fun _ _ => ((), ())
        jvp? := some fun _ _ => (Tensor.full _ 0, ()) }
  | _, _, @Op.encodeIndex _ _ signed width => some
      { forward := fun xs => (Op.indexWords width xs.1, ())
        backward := fun _ _ => ((), ())
        validate := fun xs => Op.checkIndexWords signed width xs.1
        check := fun xs flags => (Op.checkedIndexWords signed width xs.1).map fun y =>
          ⟨(y, ()), fun _ => Port.Tangents.select _ flags ((), ())⟩
        check_eq := fun xs _ => Op.checkedIndexWords_map signed width xs.1 _ }
  | _, _, .decodeIndex _ signed _ h => some
      { forward := fun xs => (Op.wordIndicesOr h signed xs.1, ())
        backward := fun _ _ => ((), ())
        validate := fun xs => (Op.wordIndices signed xs.1).map fun _ => ()
        check := fun xs flags => (Op.wordIndices signed xs.1).map fun y =>
          ⟨(y, ()), fun _ => Port.Tangents.select _ flags ((), ())⟩
        check_eq := fun xs _ => Op.wordIndices_map h signed xs.1 _ }
  | _, _, .scaledDotProductAttention masking schedule => some
      { forward := fun xs =>
          (Tensor.scaledDotProductAttention xs.1 xs.2.1 xs.2.2.1 xs.2.2.2.1.item
              (Op.maskOf masking xs.2.2.2.2) none schedule, ())
        backward := fun xs g =>
          let gradients :=
              Tensor.scaledDotProductAttentionBackward xs.1 xs.2.1 xs.2.2.1
                  xs.2.2.2.1.item (Op.maskOf masking xs.2.2.2.2) none g.1
          (gradients.1, gradients.2.1, gradients.2.2.1, (), Op.maskTangents masking)
        jvp? := some fun xs dxs =>
          (Tensor.scaledDotProductAttentionJVP xs.1 xs.2.1 xs.2.2.1 xs.2.2.2.1.item
              (Op.maskOf masking xs.2.2.2.2) none dxs.1 dxs.2.1
            dxs.2.2.1 none, ()) }
  | _, _, .reduce op dims keepdim h order => some
      { forward := fun xs => (match op, h with
          | .sum, _ => Tensor.reduce .sum xs.1 dims keepdim (order := order)
          | .prod, _ => Tensor.reduce .prod xs.1 dims keepdim (order := order)
          | .max, h => Tensor.reduce .max xs.1 dims keepdim (fun _ => h (Or.inl rfl)) order
          | .min, h => Tensor.reduce .min xs.1 dims keepdim (fun _ => h (Or.inr rfl)) order, ())
        backward := fun xs g => (Tensor.reduceBackward op xs.1 dims keepdim h g.1, ())
        jvp? := match op with
          | .sum => some fun _ dxs => (Tensor.reduce .sum dxs.1 dims keepdim (order := order), ())
          | _ => some fun xs dxs => (Tensor.reduceJVP _ xs.1 dims keepdim h dxs.1, ()) }
  | _, _, .mean dims keepdim order => some
      { forward := fun xs => (Tensor.mean xs.1 dims keepdim order, ())
        backward := fun _ g => (Tensor.meanBackward dims keepdim g.1, ())
        jvp? := some fun _ dxs => (Tensor.mean dxs.1 dims keepdim order, ()) }
  | _, _, .contract dims batchDims h order => some
      { forward := fun xs => (Tensor.contract xs.1 xs.2.1 dims batchDims _ h rfl order, ())
        backward := fun xs g =>
          (Tensor.contractBackwardLeft dims batchDims h g.1 xs.2.1,
            Tensor.contractBackwardRight dims batchDims h xs.1 g.1, ())
        jvp? := some fun xs dxs =>
          (Tensor.contract dxs.1 xs.2.1 dims batchDims _ h rfl order +
            Tensor.contract xs.1 dxs.2.1 dims batchDims _ h rfl order, ()) }
  | _, _, .maskedSoftmax dim => some
      { forward := fun xs => (Tensor.softmax xs.1 dim (some xs.2.1), ())
        backward := fun xs g => (Tensor.maskedSoftmaxBackward xs.1 xs.2.1 g.1 dim, (), ())
        jvp? := some fun xs dxs => (Tensor.maskedSoftmaxBackward xs.1 xs.2.1 dxs.1 dim, ()) }
  | _, _, .slice dims starts stops steps h => some
      { forward := fun xs => (Tensor.slice xs.1 dims starts stops steps h, ())
        backward := fun _ g => (Tensor.sliceBackward dims starts stops steps g.1, ())
        jvp? := some fun _ dxs => (Tensor.slice dxs.1 dims starts stops steps h, ()) }
  | _, _, .slice dims starts stops steps h .bool
  | _, _, .slice dims starts stops steps h (.integer _ _) => some
      { forward := fun xs => (Tensor.slice xs.1 dims starts stops steps h, ())
        backward := fun _ _ => ((), ()) }
  | _, _, .pad (s := s) low high interior => some
      { forward := fun xs => (Tensor.pad xs.1 low high interior xs.2.1.item, ())
        backward := fun _ g =>
          (Tensor.padBackward low high interior g.1,
            Tensor.scalar (Tensor.sum (Tensor.select
              (Tensor.pad (Tensor.full s false) low high interior true) g.1 (Tensor.full _ 0))),
            ())
        jvp? := some fun _ dxs => (Tensor.pad dxs.1 low high interior dxs.2.1.item, ()) }
  | _, _, .pad low high interior .bool | _, _, .pad low high interior (.integer _ _) => some
      { forward := fun xs => (Tensor.pad xs.1 low high interior xs.2.1.item, ())
        backward := fun _ _ => ((), (), ()) }
  | _, _, .indexAt dim index => some
      { forward := fun xs => (Tensor.reshape
            (Tensor.slice xs.1 [dim] [index.val] [index.val + 1] [1]
              (Shape.sliceValid_singleton _ dim index.val 1 index.isLt)) _
            (by rw [Shape.slice_singleton]; exact Shape.size_keepAxis _ dim), ())
        backward := fun _ g => (Tensor.sliceBackward [dim] [index.val] [index.val + 1] [1]
            (Tensor.reshape g.1 _ (by
              rw [Shape.slice_singleton]
              exact (Shape.size_keepAxis _ dim).symm)), ())
        jvp? := some fun _ dxs => (Tensor.reshape
            (Tensor.slice dxs.1 [dim] [index.val] [index.val + 1] [1]
              (Shape.sliceValid_singleton _ dim index.val 1 index.isLt)) _
            (by rw [Shape.slice_singleton]; exact Shape.size_keepAxis _ dim), ()) }
  | _, _, .cat dim sizes => some
      { forward := fun xs =>
          (Tensor.cat dim sizes.get (List.TProd.parts _ sizes xs) _ (by simp), ())
        backward := fun _ g => Op.catGrads dim g.1 0 sizes (by simp)
        jvp? := some fun _ dxs =>
          (Tensor.cat dim sizes.get (List.TProd.parts _ sizes dxs) _ (by simp), ()) }
  | _, _, .cat dim sizes .bool | _, _, .cat dim sizes (.integer _ _) => some
      { forward := fun xs =>
          (Tensor.cat dim sizes.get (List.TProd.parts _ sizes xs) _ (by simp), ())
        backward := fun _ _ => List.TProd.ofParts _ sizes fun _ => () }
  | _, _, .scatter rule dims h => some
      { forward := fun xs => (Op.scatterForward rule dims xs.1 xs.2.1 xs.2.2.1, ())
        backward := fun xs g =>
          let positions := Tensor.map (fun i => some (Port.IndexTuple.toAxisTuple _ dims i)) xs.2.1
          match rule with
          | .reduce .sum includeSelf =>
              (if includeSelf then g.1 else Tensor.scatter .replace g.1 dims positions
                  (Tensor.full _ 0), (),
                Tensor.scatterBackwardUpdates (.reduce .sum) dims h positions g.1, ())
          | .replace => (Tensor.scatter .replace g.1 dims positions (Tensor.full _ 0), (),
              Tensor.scatterBackwardUpdates .replace dims h positions g.1, ())
          | .reduce .prod includeSelf =>
              let gradients := Tensor.scatterProdBackward
                (if includeSelf then xs.1 else Tensor.scatter .replace xs.1 dims positions
                  (Tensor.full _ 1)) dims h positions xs.2.2.1 g.1
              (if includeSelf then gradients.1 else Tensor.scatter .replace gradients.1 dims
                  positions (Tensor.full _ 0), (), gradients.2, ())
          | .reduce .max includeSelf =>
              let gradients := Tensor.scatterExtremumBackward includeSelf
                (Tensor.scatter (.reduce .max includeSelf) xs.1 dims positions xs.2.2.1) xs.1 dims
                h positions xs.2.2.1 g.1
              (gradients.1, (), gradients.2, ())
          | .reduce .min includeSelf =>
              let gradients := Tensor.scatterExtremumBackward includeSelf
                (Tensor.scatter (.reduce .min includeSelf) xs.1 dims positions xs.2.2.1) xs.1 dims
                h positions xs.2.2.1 g.1
              (gradients.1, (), gradients.2, ())
        jvp? := match rule with
          | .reduce .sum includeSelf => some fun xs dxs =>
              let positions := Tensor.map
                  (fun i => some (Port.IndexTuple.toAxisTuple _ dims i)) xs.2.1
              (Tensor.scatter (.reduce .sum includeSelf) dxs.1 dims positions dxs.2.2.1, ())
          | .replace => some fun xs dxs =>
              let positions := Tensor.map
                  (fun i => some (Port.IndexTuple.toAxisTuple _ dims i)) xs.2.1
              (Tensor.scatter .replace dxs.1 dims positions dxs.2.2.1, ())
          | _ => none }
  | _, _, .scatter .replace dims _ .bool => some
      { forward := fun xs => (Tensor.scatter .replace xs.1 dims
          (Tensor.map (fun i => some (Port.IndexTuple.toAxisTuple _ dims i)) xs.2.1) xs.2.2.1, ())
        backward := fun _ _ => ((), (), (), ()) }
  | _, _, .scatter (.reduce _ _) _ _ .bool => none
  | _, _, .scatter rule dims _ (.integer signed _) => some
      { forward := fun xs => (Op.scatterForward
          (maxStep := fun _ => ⟨Word.maximum signed, fun update => update⟩)
          (minStep := fun _ => ⟨Word.minimum signed, fun update => update⟩) rule dims xs.1 xs.2.1
          xs.2.2.1, ())
        backward := fun _ _ => ((), (), (), ()) }
  | _, _, .topkMask dim k => some
      { forward := fun xs => (MoE.topkMask k xs.1 dim, ())
        backward := fun _ _ => ((), ())
        jvp? := some fun _ _ => (Tensor.full _ 0, ()) }
  | _, _, .bernoulli key => some
      { forward := fun xs => (Random.bernoulli key xs.1.item, ())
        backward := fun _ _ => ((), ())
        jvp? := some fun _ _ => (Tensor.full _ 0, ()) }
  | _, _, .rfft dim n _ => some
      { forward := fun xs => (Tensor.rfft xs.1 dim n, ())
        backward := fun _ g => (Tensor.rfftBackward dim n g.1, ())
        jvp? := some fun _ dxs => (Tensor.rfft dxs.1 dim n, ()) }
  | _, _, .irfft dim n _ => some
      { forward := fun xs => (Tensor.irfft xs.1 dim n, ())
        backward := fun _ g => (Tensor.irfftBackward dim n g.1, ())
        jvp? := some fun _ dxs => (Tensor.irfft dxs.1 dim n, ()) }
  | _, _, .selectiveScan dim sharedA sharedB => some
      { forward := fun xs =>
          (Tensor.selectiveScan dim sharedA sharedB xs.1 xs.2.1 xs.2.2.1 xs.2.2.2.1, ())
        backward := fun xs g =>
          let gradients :=
            Tensor.selectiveScanBackward dim sharedA sharedB xs.1 xs.2.1 xs.2.2.1 xs.2.2.2.1 g.1
          (gradients.1, gradients.2.1, gradients.2.2.1, gradients.2.2.2, ())
        jvp? := some fun xs dxs =>
          (Tensor.selectiveScanJVP dim sharedA sharedB xs.1 xs.2.1 xs.2.2.1 xs.2.2.2.1 dxs.1
            dxs.2.1 dxs.2.2.1 dxs.2.2.2.1, ()) }
  | _, _, .frexp => match Op.Capabilities.frexp? (α := α) with
    | some instance_ => haveI := instance_; some
      { forward := fun xs => (Tensor.map (fun x => (Frexp.frexp x).1) xs.1,
          Tensor.map (fun x => BitVec.ofInt 32 (Frexp.frexp x).2) xs.1, ())
        backward := fun xs g => (Tensor.zipWith (fun x seed =>
          Frexp.ldexp seed (-(Frexp.frexp x).2)) xs.1 g.1, ())
        jvp? := some fun xs dxs => (Tensor.zipWith (fun x dx =>
          Frexp.ldexp dx (-(Frexp.frexp x).2)) xs.1 dxs.1, (), ()) }
    | none => none
  | _, _, .fma => match Op.Capabilities.fma? (α := α) with
    | some instance_ => haveI := instance_; some
      { forward := fun xs => (Tensor.zipWith3 FMA.fma xs.1 xs.2.1 xs.2.2.1, ())
        backward := fun xs g => (g.1 * xs.2.1, g.1 * xs.1, g.1, ())
        jvp? := some fun xs dxs => ((dxs.1 * xs.2.1 + xs.1 * dxs.2.1) + dxs.2.2.1, ()) }
    | none => none
  | _, _, .complexUnary f => match Op.Capabilities.complex? (α := α) with
    | some instance_ => haveI := instance_; some
      { forward := fun xs => (Tensor.ofPairs fun c => ComplexFunctions.apply f (xs.1.pairAt c), ())
        backward := fun xs g => (Tensor.ofPairs (fun c =>
          let d := ComplexFunctions.deriv f (xs.1.pairAt c)
          let w := g.1.pairAt c
          (d.1 * w.1 + d.2 * w.2, d.1 * w.2 - d.2 * w.1)), ())
        jvp? := some fun xs dxs => (Tensor.ofPairs (fun c =>
          let d := ComplexFunctions.deriv f (xs.1.pairAt c)
          let w := dxs.1.pairAt c
          (d.1 * w.1 - d.2 * w.2, d.2 * w.1 + d.1 * w.2)), ()) }
    | none => none
  | _, _, .complexPow => match Op.Capabilities.complex? (α := α) with
    | some instance_ => haveI := instance_; some
      { forward := fun xs => (Tensor.ofPairs fun c =>
          ComplexFunctions.pow (xs.1.pairAt c) (xs.2.1.pairAt c), ())
        backward := fun xs g =>
          let d := fun c => ComplexFunctions.powDeriv (xs.1.pairAt c) (xs.2.1.pairAt c)
          (Tensor.ofPairs (fun c =>
            let a := (d c).1
            let w := g.1.pairAt c
            (a.1 * w.1 + a.2 * w.2, a.1 * w.2 - a.2 * w.1)),
          Tensor.ofPairs (fun c =>
            let b := (d c).2
            let w := g.1.pairAt c
            (b.1 * w.1 + b.2 * w.2, b.1 * w.2 - b.2 * w.1)), ())
        jvp? := some fun xs dxs => (Tensor.ofPairs (fun c =>
          let d := ComplexFunctions.powDeriv (xs.1.pairAt c) (xs.2.1.pairAt c)
          let u := dxs.1.pairAt c
          let v := dxs.2.1.pairAt c
          (d.1.1 * u.1 - d.1.2 * u.2 + (d.2.1 * v.1 - d.2.2 * v.2),
            d.1.2 * u.1 + d.1.1 * u.2 + (d.2.2 * v.1 + d.2.1 * v.2))), ()) }
    | none => none
  | _, _, .custom .. => none

/-- The rule of `op` at `α`, compiled once for every scalar type: it is neither inlined nor
specialized, so code that asks for a rule at a concrete scalar type, as `Op.storageForward?` does at
`Float`, calls the generic table instead of compiling a copy of its arms for that type. -/
@[noinline, nospecialize]
def Op.ruleAt? [Op.Capabilities α] {ins outs : List Port} (op : Op ins outs) :
    Option (Op.Rule α ins outs) :=
  op.rule?

end TorchLean
