/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.DType
public import TorchLean.NN.IR.Graph

/-!
# The pointwise operators of the op table

`entries` lists the pointwise operators of core ATen and `jax.lax` that the op table of the Python
captures (`TorchLean.IR.opTable`) reads, each with the static attribute PyTorch passes it, such as
the rounding mode of `torch.div`. Their operands and result share one shape, so one part of the
table, keyed by an entry's `name` and `keyword`, describes them all. A primitive entry is one
registered operator (`TorchLean.Op`, `Entry.primitive`), its arity the number of the operator's
inputs. A composite entry lists the fragment of registered operators that computes it: `where`,
`addcmul`, `addcdiv`, `nan_to_num`, at the scalar the comparisons, class predicates and logical
operators, and `clamp_min` and `clamp_max`, a clamp at one bound at the scalar and the maximum and
minimum at an integer type. In a graph over one scalar type, a comparison or a predicate returns `1`
or `0`, and `where` and the logical operators read a nonzero operand, NaN included, as true, as
PyTorch does with a floating-point condition.

A fragment's nodes come in evaluation order, each reading operands, the zero tensor or an earlier
node (`Arg`), and its value is the first output of the last node. `Fragment.nodes` places a fragment
in a graph of registered operators. Where an operator of a fragment needs a capability the scalar
type lacks (`Op.Capabilities`), such as the integral roundings or `erf`, the entry has no
implementation at that type. The word operators (`Entry.word`) act on the bit representation of
integer types, and `cbrt` and `nextafter` (`Entry.binaryFormat`) have registered operators only at
binary formats.

`Entry.form? op operand d s` is the fragment of a pointwise node with operands of element type
`operand` and a result of element type `d`, its steps at the element of their type (`element?`,
`TorchLean.Op.atElement`). The op table lists its forms.

`map_broadcastedIota_eq_forward`, `pad_eq_forward` and `contract_eq_forward` state that
`Tensor.broadcastedIota` read at the scalar, `Tensor.pad` and `Tensor.contract` are the forwards
(`fwd`) of `cast` after `broadcastedIota`, of `pad` and of `contract`. No theorem here relates a
fragment to the PyTorch operator it stands for: `TorchLeanTest.IR.Pointwise` checks typed artifacts
with one pointwise node against reference words, most from eager PyTorch.

## References

- PyTorch Core ATen IR (PyTorch 2.8 docs):
  `https://docs.pytorch.org/docs/2.8/torch.compiler_ir.html`
- `torch.remainder` (PyTorch 2.8 docs):
  `https://docs.pytorch.org/docs/2.8/generated/torch.remainder.html`
- PyTorch 2.8.0, `aten/src/ATen/native/cpu/BinaryOpsKernel.cpp`, `remainder_kernel`:
  `https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/cpu/BinaryOpsKernel.cpp`
-/

@[expose] public section

namespace TorchLean.IR.Pointwise

/-! ## The forwards of `broadcastedIota`, `pad` and `contract` -/

section Forwards

variable {α : Type} [Storage α] [Context α] [Op.Capabilities α] {s : Shape}

/-- The forward of an operator whose rule exists at every scalar with `Context`. -/
abbrev forward {ins outs : List Port} (op : Op ins outs) (xs : Port.Values α ins)
    (h : (op.rule? (α := α)).isSome := by rfl) : Port.Values α outs :=
  ((op.rule? (α := α)).get h).forward xs

/-- `Tensor.broadcastedIota` read at the scalar is the forward of `Op.cast` after
`Op.broadcastedIota`. -/
theorem map_broadcastedIota_eq_forward (shape : Shape) (d : Fin shape.rank) :
    Tensor.map (fun j => ((j.val : Nat) : α)) (Tensor.broadcastedIota shape d) =
      (forward (Op.cast (s := shape) (.index (shape.extent d)))
        ((forward (α := α) (Op.broadcastedIota shape d) ()).1, ())).1 :=
  rfl

/-- `Tensor.pad` padding with the entry of `value` is the forward of `Op.pad`. -/
theorem pad_eq_forward (x : Tensor α s) (low high interior : Fin s.rank → Nat)
    (value : Tensor α []) :
    Tensor.pad x low high interior value.item =
    (forward (Op.pad low high interior) (x, value, ())).1 :=
  rfl

/-- `Tensor.contract` is the forward of `Op.contract`. -/
theorem contract_eq_forward {t : Shape} (x : Tensor α s) (y : Tensor α t)
    (dims batchDims : List (Fin s.rank × Fin t.rank)) (h : Shape.ContractValid s t dims batchDims) :
    Tensor.contract x y dims batchDims _ h rfl =
      (forward (Op.contract dims batchDims h) (x, y, ())).1 :=
  rfl

end Forwards

/-! ## Fragments -/

/-- Where an input of a fragment's node reads from: operand `k` of the pointwise operator, the
zero tensor at the operands' shape, or the first output of node `j` of the fragment. -/
inductive Arg where
  /-- Operand `k` of the pointwise operator. -/
  | operand (k : Nat)
  /-- The zero tensor at the operands' shape. -/
  | zero
  /-- The first output of node `j` of the fragment. -/
  | node (j : Nat)
  deriving DecidableEq, Repr, Inhabited

/-- A fragment lists registered operators in evaluation order, each with one argument per input
port, and its value is the first output of the last one. -/
abbrev Fragment := List (Operator × List Arg)

/-- The operands `0` to `n - 1`. -/
def operands (n : Nat) : List Arg :=
  (List.range n).map Arg.operand

/-- Whether a node of the fragment reads the zero tensor. -/
def Fragment.isZeroOperandUsed (f : Fragment) : Bool :=
  f.any fun (_, args) => args.contains .zero

/-- The nodes of fragment `f` with its first node at position `base`, operand `k` read at
`operands[k]` and the zero tensor at `zero`, or `none` if an operand is missing. -/
def Fragment.nodes (f : Fragment) (operands : List Ref) (zero : Ref) (base : Nat) :
    Option (List Node) :=
  f.mapM fun (o, args) => do
    let refs ← args.mapM fun
      | .operand k => operands[k]?
      | .zero => some zero
      | .node j => some ⟨base + j, 0⟩
    pure (.op o refs.toArray)

/-- The fragment `f` without its last node where that node is `Op.cast .bool`, which leaves the
Booleans that a comparison, class predicate or logical fragment casts to the scalar, and `none`
otherwise. -/
def Fragment.boolean? (f : Fragment) : Option Fragment :=
  match f.getLast? with
  | some (⟨_, _, .cast .bool⟩, _) => some f.dropLast
  | _ => none

/-- The element of the data ports of an operator at the element type `d`: Booleans, an integer
type of positive width, or the scalar at a scalar element type, and `none` otherwise. -/
def element? (d : IR.DType) : Option Op.Element :=
  match d with
  | .bool => some .bool
  | .integer signed (some width) => if 0 < width then some (.integer signed width) else none
  | d => if d.isScalar then some .scalar else none

/-- The fragment `f` with each operator at the element `e` (`TorchLean.Op.atElement`), and `none`
where one has no form there. -/
def fragmentAt (e : Op.Element) (f : Fragment) : Option Fragment :=
  f.mapM fun (o, args) => (Op.atElement e o).map (·, args)

/-! ## Entries -/

/-- A pointwise operator of the op table (`TorchLean.IR.opTable`) with one value of its attribute,
and its fragments of registered operators at the element types it has. -/
structure Entry where
  /-- The operator's name without attributes: ATen's name where PyTorch has the operator, and the
  `jax.lax` or StableHLO name otherwise, such as `population_count`. The op table keys the entry by
  it, so renaming an operator here changes the nodes the captures match. Diagnostics group by it
  too. -/
  name : String
  /-- The operator's attribute and its value: PyTorch's keyword arguments GELU's `approximate` and a
  rounded division's `rounding_mode`, and the tie rule `ties = interior` or `ties = split` of
  `clamp`, `clamp_min` and `clamp_max` (`Tensor.ClampTies`, `Entry.tiesKeyword`). True division and
  the clamps at `.closed` have none.
  The op table writes it as the `keyword` of the entry, which a captured node matches when it has
  that field with that value. -/
  keyword : Option (String × String) := none
  /-- The number of tensor operands. -/
  arity : Nat
  /-- The fragment at the shape `s` on operands and with a result at the scalar, or `none` for the
  word operators, `cbrt` and `nextafter`, which have registered operators only at an integer type
  or a binary format. -/
  atScalar : Shape → Option Fragment
  /-- Whether PyTorch gives the operator a Boolean result: the comparisons `eq ne lt le gt ge`, the
  floating-point class predicates `isnan isinf isfinite` and the logical operators. -/
  returnsBool : Bool := false
  /-- The registered operator at the shape `s` of a node whose operands and result have the element
  type `d`: a word operator at an integer type of known width, `cbrt` or `nextafter` at a binary
  format. -/
  atDType : IR.DType → Shape → Option Operator := fun _ _ => none
  /-- The registered operator at Boolean operands and the shape `s`: a logical operator of Booleans,
  or `Op.select`, which reads a Boolean condition and runs at the element of the result. -/
  atBool : Shape → Option Operator := fun _ => none
  /-- The fragment at the shape `s`, written at the scalar, that runs at an integer type: negation,
  the divisions, `pow`, `remainder`, `clamp_min` and `clamp_max`. -/
  atInteger : Shape → Option Fragment := fun _ => none

namespace Entry

/-- The entry of the registered operator `o`, one node reading every operand, with as many operands
as `o` has inputs. With `integer` it also runs at an integer type. -/
def primitive (name : String) (o : Shape → Operator) (keyword : Option (String × String) := none)
    (integer : Bool := false) : Entry :=
  let fragment := fun s => some [(o s, operands (o []).1.length)]
  { name, keyword, arity := (o []).1.length, atScalar := fragment,
    atInteger := fun s => if integer then fragment s else none }

/-- The keyword of a clamp entry at the tie rule `ties`: none at `.closed`, the rule of PyTorch up
to 2.13, and `ties = interior` or `ties = split` at the others. -/
def tiesKeyword : Tensor.ClampTies → Option (String × String)
  | .closed => none
  | .interior => some ("ties", "interior")
  | .split => some ("ties", "split")

/-- The entry of a clamp at one bound with the tie rule `ties` (`Tensor.ClampTies`), the IEEE
754-2019 maximum (`bounds = .below`, `clamp_min`) or minimum (`.above`, `clamp_max`) of the operand
and a tensor bound: `Op.clamp bounds .tensor ties` at the scalar and `extremum` at an integer type.
At `.closed` the seed goes to the operand where it is at or beyond the bound's side (`x ≥ lo`,
`x ≤ hi`), at `.interior` where it is strictly inside, and at `.split` half of it at a tie; the
bound receives the rest. Its keyword is `tiesKeyword ties`. -/
def oneBound (name : String) (bounds : Op.ClampBounds) (extremum : Shape → Operator)
    (ties : Tensor.ClampTies) : Entry :=
  { name, arity := 2, keyword := tiesKeyword ties,
    atScalar := fun s =>
      some [(⟨_, _, Op.clamp (s := s) bounds .tensor ties⟩, [.operand 0, .operand 1])],
    atInteger := fun s => some [(extremum s, [.operand 0, .operand 1])] }

/-- The entry of the comparison or class predicate `o`, which returns `1` or `0` at the scalar:
`o`, then `Op.cast .bool`, which reads its Booleans back as the scalar. -/
def comparison (name : String) (o : Shape → Operator) : Entry :=
  { name, arity := (o []).1.length, returnsBool := true,
    atScalar := fun s =>
      some [(o s, operands (o []).1.length), (⟨_, _, Op.cast (s := s) .bool⟩, [.node 0])] }

/-- The entry of the logical operator `o` of two Booleans. At the scalar it reads each operand as
`Op.ne` with zero, so that a NaN is true, and casts its result back with `Op.cast .bool`. -/
def logical (name : String) (o : Shape → Operator) : Entry :=
  { name, arity := 2, returnsBool := true, atBool := fun s => some (o s),
    atScalar := fun s =>
      some [(⟨_, _, Op.ne (s := s)⟩, [.operand 0, .zero]),
        (⟨_, _, Op.ne (s := s)⟩, [.operand 1, .zero]), (o s, [.node 0, .node 1]),
        (⟨_, _, Op.cast (s := s) .bool⟩, [.node 2])] }

/-- The entry of the word operator `o`, which has a registered operator at every integer type of
known width and none at the scalar. -/
def word (name : String) (o : (signed : Bool) → (width : Nat) → Shape → Operator) : Entry :=
  { name, arity := (o false 0 []).1.length, atScalar := fun _ => none,
    atDType := fun
      | .integer signed (some width), s => some (o signed width s)
      | _, _ => none }

/-- The entry of the registered operator `o` of binary formats, which has none at the scalar. -/
def binaryFormat (name : String) (o : Shape → Operator) : Entry :=
  { name, arity := (o []).1.length, atScalar := fun _ => none,
    atDType := fun
      | .binary _, s => some (o s)
      | _, _ => none }

/-- The name with the attribute, for diagnostics: `div(rounding_mode=floor)`. -/
def describe (op : Entry) : String :=
  match op.keyword with
  | some (key, value) => s!"{op.name}({key}={value})"
  | none => op.name

/-- The fragment of a typed pointwise node of `op` at shape `s` from operands of element type
`operand` to a result of element type `d`, with the element type its steps run at, or `none` at a
typing without one. It is the operator of `atDType` if there is one. At Boolean operands it is the
operator of `atBool`: a logical operator returning Booleans, or `where` at the element of `d`. At a
scalar it is the fragment of `atScalar` at that scalar, without its final cast where a comparison,
class predicate or logical operator returns Booleans. At an integer type it is the fragment of
`atInteger` at the element of `d`, or a comparison or logical operator returning Booleans (a logical
one through comparisons with zero). -/
def form? (op : Entry) (operand d : IR.DType) (s : Shape) : Option (Fragment × IR.DType) :=
  let single := fun (o : Operator) => ([(o, operands op.arity)], d)
  let boolean := (op.atScalar s).bind Fragment.boolean?
  if let some o := op.atDType d s then some (single o)
  else if operand = .bool then
    if op.returnsBool then
      if d = .bool then (op.atBool s).map single else none
    else ((op.atBool s).bind fun o => (element? d).bind (Op.atElement · o)).map single
  else match element? operand, element? d with
    | some .scalar, _ =>
        if op.returnsBool ∧ d = .bool then boolean.map (·, operand)
        else if d = operand then (op.atScalar s).map (·, operand)
        else none
    | some (.integer _ _), some e@(.integer _ _) =>
        ((op.atInteger s).bind (fragmentAt e)).map (·, d)
    | some e@(.integer _ _), some .bool =>
        if op.returnsBool then (boolean.bind (fragmentAt e)).map (·, d) else none
    | _, _ => none

end Entry

/-- The pointwise operators, each with every value of its attribute. The op table lists them in
this order. -/
def entries : List Entry :=
  let select := fun s => (⟨_, _, Op.select (s := s)⟩ : Operator)
  [ .primitive "neg" (fun s => ⟨_, _, Op.neg (s := s)⟩) (integer := true),
    .primitive "rsqrt" fun s => ⟨_, _, Op.rsqrt (s := s)⟩,
    .primitive "erf" fun s => ⟨_, _, Op.erf (s := s)⟩,
    .primitive "gelu" (keyword := some ("approximate", "none"))
      fun s => ⟨_, _, Op.gelu (s := s) .none⟩,
    .primitive "gelu" (keyword := some ("approximate", "tanh"))
      fun s => ⟨_, _, Op.gelu (s := s) .tanh⟩,
    .primitive "div" (fun s => ⟨_, _, Op.div (s := s) .none⟩) (integer := true),
    .primitive "div" (keyword := some ("rounding_mode", "trunc")) (integer := true)
      fun s => ⟨_, _, Op.div (s := s) .trunc⟩,
    .primitive "div" (keyword := some ("rounding_mode", "floor")) (integer := true)
      fun s => ⟨_, _, Op.div (s := s) .floor⟩,
    .primitive "pow" (fun s => ⟨_, _, Op.pow (s := s) .scalar .live⟩) (integer := true),
    -- `jax.lax.sign`, which keeps a zero and a NaN, where `torch.sign` gives `0` at `-0` and at a
    -- NaN.
    .primitive "sign" fun s => ⟨_, _, Op.sign (s := s)⟩,
    .primitive "square" fun s => ⟨_, _, Op.square (s := s)⟩,
    .primitive "floor" fun s => ⟨_, _, Op.floor (s := s)⟩,
    .primitive "ceil" fun s => ⟨_, _, Op.ceil (s := s)⟩,
    .primitive "round" fun s => ⟨_, _, Op.round (s := s)⟩,
    .primitive "trunc" fun s => ⟨_, _, Op.trunc (s := s)⟩,
    .primitive "frac" fun s => ⟨_, _, Op.frac (s := s)⟩,
    .primitive "exp2" fun s => ⟨_, _, Op.exp2 (s := s)⟩,
    .primitive "expm1" fun s => ⟨_, _, Op.expm1 (s := s)⟩,
    .primitive "log2" fun s => ⟨_, _, Op.log2 (s := s)⟩,
    .primitive "log10" fun s => ⟨_, _, Op.log10 (s := s)⟩,
    .primitive "log1p" fun s => ⟨_, _, Op.log1p (s := s)⟩,
    .primitive "tan" fun s => ⟨_, _, Op.tan (s := s)⟩,
    .primitive "asin" fun s => ⟨_, _, Op.asin (s := s)⟩,
    .primitive "acos" fun s => ⟨_, _, Op.acos (s := s)⟩,
    .primitive "atan" fun s => ⟨_, _, Op.atan (s := s)⟩,
    .primitive "sinh" fun s => ⟨_, _, Op.sinh (s := s)⟩,
    .primitive "cosh" fun s => ⟨_, _, Op.cosh (s := s)⟩,
    .primitive "asinh" fun s => ⟨_, _, Op.asinh (s := s)⟩,
    .primitive "acosh" fun s => ⟨_, _, Op.acosh (s := s)⟩,
    .primitive "atanh" fun s => ⟨_, _, Op.atanh (s := s)⟩,
    .comparison "isnan" fun s => ⟨_, _, Op.isNaN (s := s)⟩,
    .comparison "isinf" fun s => ⟨_, _, Op.isInf (s := s)⟩,
    .comparison "isfinite" fun s => ⟨_, _, Op.isFinite (s := s)⟩,
    -- `1` at zero: `Op.eq` with zero, cast back, at the scalar.
    { name := "logical_not", arity := 1, returnsBool := true,
      atScalar := fun s => some [(⟨_, _, Op.eq (s := s)⟩, [.operand 0, .zero]),
        (⟨_, _, Op.cast (s := s) .bool⟩, [.node 0])],
      atBool := fun s => some ⟨_, _, Op.logicalNot (s := s)⟩ },
    .primitive "fmod" fun s => ⟨_, _, Op.fmod (s := s)⟩,
    -- A zero result has the divisor's sign, as `torch.remainder` (PyTorch 2.8 docs) documents and
    -- Python's `%` computes. Its CPU `remainder_kernel` keeps `fmod`'s zero, which has the
    -- dividend's sign, so `torch.remainder(-4.0, 2.0)` is `-0` where `-4.0 % 2.0` is `+0`.
    .primitive "remainder" (fun s => ⟨_, _, Op.remainder (s := s)⟩) (integer := true),
    .primitive "atan2" fun s => ⟨_, _, Op.atan2 (s := s)⟩,
    .primitive "hypot" fun s => ⟨_, _, Op.hypot (s := s)⟩,
    .primitive "copysign" fun s => ⟨_, _, Op.copysign (s := s)⟩,
    .primitive "maximum" fun s => ⟨_, _, Op.maximum (s := s)⟩,
    .primitive "minimum" fun s => ⟨_, _, Op.minimum (s := s)⟩,
    .primitive "fmax" fun s => ⟨_, _, Op.fmax (s := s)⟩,
    .primitive "fmin" fun s => ⟨_, _, Op.fmin (s := s)⟩,
    .comparison "eq" fun s => ⟨_, _, Op.eq (s := s)⟩,
    .comparison "ne" fun s => ⟨_, _, Op.ne (s := s)⟩,
    .comparison "lt" fun s => ⟨_, _, Op.lt (s := s)⟩,
    .comparison "le" fun s => ⟨_, _, Op.le (s := s)⟩,
    .comparison "gt" fun s => ⟨_, _, Op.gt (s := s)⟩,
    .comparison "ge" fun s => ⟨_, _, Op.ge (s := s)⟩,
    .logical "logical_and" fun s => ⟨_, _, Op.logicalAnd (s := s)⟩,
    .logical "logical_or" fun s => ⟨_, _, Op.logicalOr (s := s)⟩,
    .logical "logical_xor" fun s => ⟨_, _, Op.logicalXor (s := s)⟩,
    -- `torch.where`: the second operand where the first is nonzero and the third elsewhere.
    { name := "where", arity := 3,
      atScalar := fun s => some [(⟨_, _, Op.ne (s := s)⟩, [.operand 0, .zero]),
        (select s, [.node 0, .operand 1, .operand 2])],
      atBool := fun s => some (select s) },
    .primitive "lerp" fun s => ⟨_, _, Op.lerp (s := s)⟩,
    -- `x + (value * a) * b` for operands `x, a, b, value`.
    { name := "addcmul", arity := 4,
      atScalar := fun s => some [(⟨_, _, Op.mul (s := s)⟩, [.operand 3, .operand 1]),
        (⟨_, _, Op.mul (s := s)⟩, [.node 0, .operand 2]),
        (⟨_, _, Op.add (s := s)⟩, [.operand 0, .node 1])] },
    -- `x + value * (a / b)` for operands `x, a, b, value`.
    { name := "addcdiv", arity := 4,
      atScalar := fun s => some [(⟨_, _, Op.div (s := s) .none⟩, [.operand 1, .operand 2]),
        (⟨_, _, Op.mul (s := s)⟩, [.operand 3, .node 0]),
        (⟨_, _, Op.add (s := s)⟩, [.operand 0, .node 1])] },
    -- For operands `x, nan, posinf, neginf`: an infinity by its sign, then a NaN, else `x`.
    { name := "nan_to_num", arity := 4,
      atScalar := fun s => some [(⟨_, _, Op.isNaN (s := s)⟩, [.operand 0]),
        (⟨_, _, Op.isInf (s := s)⟩, [.operand 0]), (⟨_, _, Op.gt (s := s)⟩, [.operand 0, .zero]),
        (select s, [.node 2, .operand 2, .operand 3]), (select s, [.node 1, .node 3, .operand 0]),
        (select s, [.node 0, .operand 1, .node 4])] },
    .binaryFormat "cbrt" fun s => ⟨_, _, Op.cbrt (s := s)⟩,
    .binaryFormat "nextafter" fun s => ⟨_, _, Op.nextafter (s := s)⟩,
    .word "bitwise_and" fun signed width s => ⟨_, _, @Op.bitwiseAnd signed width s⟩,
    .word "bitwise_or" fun signed width s => ⟨_, _, @Op.bitwiseOr signed width s⟩,
    .word "bitwise_xor" fun signed width s => ⟨_, _, @Op.bitwiseXor signed width s⟩,
    .word "bitwise_not" fun signed width s => ⟨_, _, @Op.bitwiseNot signed width s⟩,
    .word "bitwise_left_shift" fun signed width s => ⟨_, _, @Op.bitwiseLeftShift signed width s⟩,
    .word "shift_right_arithmetic" fun signed width s =>
      ⟨_, _, @Op.shiftRight signed width s true⟩,
    .word "shift_right_logical" fun signed width s => ⟨_, _, @Op.shiftRight signed width s false⟩,
    .word "population_count" fun signed width s => ⟨_, _, @Op.populationCount signed width s⟩,
    .word "count_leading_zeros" fun signed width s => ⟨_, _, @Op.countLeadingZeros signed width s⟩,
    .word "mulhi" fun signed width s => ⟨_, _, @Op.mulhi signed width s⟩ ] ++
  -- `torch.clamp_min` and `torch.clamp_max` (`Entry.oneBound`), and `torch.clamp` and `torch.clip`
  -- (the first operand limited by the second below and the third above), at each tie rule of
  -- `Tensor.ClampTies` with its keyword (`Entry.tiesKeyword`). Which rule matches which
  -- framework, operator and PyTorch version is documented at `Tensor.ClampTies`; the captures
  -- pick it (`F.hardtanh` and `jax.lax.clamp` `interior`, `torch.clamp` by the captured PyTorch
  -- version, `python/torchlean/_pointwise.py`).
  Tensor.ClampTies.all.flatMap fun ties =>
    [.oneBound "clamp_min" .below (fun s => ⟨_, _, Op.maximum (s := s)⟩) ties,
      .oneBound "clamp_max" .above (fun s => ⟨_, _, Op.minimum (s := s)⟩) ties,
      .primitive "clamp" (keyword := Entry.tiesKeyword ties)
        fun s => ⟨_, _, Op.clamp (s := s) .both .tensor ties⟩]

end TorchLean.IR.Pointwise
