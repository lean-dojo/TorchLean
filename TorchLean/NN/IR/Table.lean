/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Pointwise
public import TorchLean.NN.IR.Artifact

/-!
# The op table of the Python captures

`TorchLean.IR.opTable dtypes` is the JSON of the facts that the Python captures read from Lean. It
holds the format name, the wire version, the version of the flow format (`Flow.formatVersion`), the
JSON of each element type of `dtypes` and the codes that the codec writes for division rounding,
GELU approximation, reductions, pools, scatters, square root policies, bitcast sides and cast
sources. It also holds the typed forms of the pointwise operators (`Pointwise.entries`,
`Pointwise.Entry.form?`) between the element types of `dtypes`, their steps encoded at the shape
`[]` and written as templates (`Pointwise.Template`): each field `.shape []` of a step's record is
the variable `{"operand_shape": null}`, the shape of the operands, and every other field is the
record's. Python sets the variable to the shape of the node it lowers and leaves the literal fields,
and `Pointwise.Entry.form?_records` (`TorchLean.NN.IR.Table.Templates`) proves that this gives the
records of the form at that shape, at every shape of every rank, empty extents included.
`opTableOfNames` reads the element types from their names (`DType.ofName`) and returns the table.
The tool `verify ir --op-table` and the Python binding `op_table` call it on names given at run
time. Compiled code never applies `opTable` to a literal list, since Lean computes such a closed
term when the module is initialized.
-/

@[expose] public section

open Lean

namespace TorchLean.IR

/-- The element type named `name`: one that the JSON reader (`DType.ofJson`) reads from the
string, such as `float32` or `bool`, or for `int<w>` and `uint<w>` the integer type of width `w`.
It is rejected unless it is valid and `DType.describe` gives `name` back. -/
def DType.ofName (name : String) : Except String DType := do
  let word (signed : Bool) (digits : List Char) : Except String DType :=
    match (String.ofList digits).toNat? with
    | some width => pure (.integer signed (some width))
    | none => throw s!"IR element type: no element type is named {name}"
  let d ← (match DType.ofJson (.str name), name.toList with
    | .ok d, _ => pure d
    | .error _, 'u' :: 'i' :: 'n' :: 't' :: digits => word false digits
    | .error _, 'i' :: 'n' :: 't' :: digits => word true digits
    | .error message, _ => throw message)
  if d.describe = name ∧ d.isValid then pure d
  else throw s!"IR element type: no element type is named {name}"

/-- An element type read from a name is valid and describes as that name. -/
theorem DType.ofName_ok {name : String} {d : DType} (h : DType.ofName name = .ok d) :
    d.describe = name ∧ d.isValid = true := by
  unfold DType.ofName at h
  obtain ⟨d', -, h⟩ := Except.bind_eq_ok_iff.1 h
  split at h
  · next hd =>
      cases h
      exact hd
  · cases h

end TorchLean.IR

namespace TorchLean.IR.Pointwise

/-- A field of a step's template in the op table: the operands' shape, which a capture sets to the
shape of the node it lowers, or a field of the record. -/
inductive Template.Field where
  /-- The shape of the pointwise operator's operands and result. -/
  | operandShape
  /-- A field that does not depend on the shape. -/
  | literal (field : Op.Wire.Field)
  deriving DecidableEq, Repr

/-- The record of a step of a form with the shape of the operands left as a variable. -/
structure Template where
  /-- The format version. -/
  version : Nat
  /-- The constructor's name. -/
  tag : String
  /-- The fields, in binder order. -/
  fields : List Template.Field
  deriving DecidableEq, Repr

namespace Template

/-- The template of the record `w` of a step at the shape `[]`: each field `.shape []` is the shape
of the operands. -/
def ofRecord (w : Op.Wire) : Template :=
  ⟨w.version, w.tag, w.fields.map fun f => if f = .shape [] then .operandShape else .literal f⟩

/-- The record of the template `t` at the operand shape `s`. -/
def instantiate (s : Shape) (t : Template) : Op.Wire :=
  ⟨t.version, t.tag, t.fields.map fun
    | .operandShape => .shape s
    | .literal f => f⟩

/-- The JSON of the template `t`: the object `Json.ofOpRecord` writes for a record, with the shape
of the operands written `{"operand_shape": null}`. -/
def toJson (t : Template) : Json :=
  Json.mkObj [("version", Lean.toJson t.version), ("tag", Lean.toJson t.tag),
    ("fields", Json.arr (t.fields.map fun
      | .operandShape => Json.mkObj [("operand_shape", Json.null)]
      | .literal f => Json.ofOpField f).toArray)]

end Template

end TorchLean.IR.Pointwise

namespace TorchLean.IR

/-- The op table at the element types `dtypes`, each named by `DType.describe`, with the forms of
the pointwise operators at the shape `[]` (`Pointwise.Entry.form?`), their steps written as
templates (`Pointwise.Template.toJson`). -/
def opTable (dtypes : List DType) : Json :=
  Json.mkObj [("format", Json.str formatName),
    ("version", Lean.toJson Op.Wire.formatVersion),
    ("flow_version", Lean.toJson Flow.formatVersion),
    ("dtypes", Json.mkObj (dtypes.map fun d => (d.describe, d.toJson))),
    ("codes", codes),
    ("pointwise", Json.mkObj (names.map fun name => (name, Json.arr
      ((Pointwise.entries.filter (·.name == name)).map (entry dtypes)).toArray)))]
where
  /-- The codes that the codec (`TorchLean.Op.Wire`) writes for division rounding modes, GELU
  approximations, reductions, pools (`avg` the average counting padding, `avg_exclude_pad` the one
  that does not), scatter reductions, square root policies, the bounds and tie rules of a clamp,
  the sides of a bitcast and the Boolean and index sources of a cast: each a natural, or the field
  the codec writes where that is not a natural (`code`). The cast code of an index below `bound` is
  `index` plus `bound` (`Op.Wire.castSourceField_index`). -/
  codes : Json :=
    Json.mkObj [
      ("div", Json.mkObj [
        ("none", Lean.toJson (Op.Wire.divRoundingCode DivRounding.none)),
        ("trunc", Lean.toJson (Op.Wire.divRoundingCode DivRounding.trunc)),
        ("floor", Lean.toJson (Op.Wire.divRoundingCode DivRounding.floor))]),
      ("gelu", Json.mkObj [
        ("none", Lean.toJson
          (Op.Wire.geluApproximationCode GELUApproximation.none)),
        ("tanh", Lean.toJson
          (Op.Wire.geluApproximationCode GELUApproximation.tanh))]),
      ("reduce", Json.mkObj [
        ("sum", Lean.toJson (Op.Wire.reduceOpCode Tensor.ReduceOp.sum)),
        ("prod", Lean.toJson (Op.Wire.reduceOpCode Tensor.ReduceOp.prod)),
        ("max", Lean.toJson (Op.Wire.reduceOpCode Tensor.ReduceOp.max)),
        ("min", Lean.toJson (Op.Wire.reduceOpCode Tensor.ReduceOp.min))]),
      ("pool", Json.mkObj [
        ("max", Lean.toJson (Op.Wire.poolOpCode Tensor.PoolOp.max)),
        ("avg", Lean.toJson (Op.Wire.poolOpCode (Tensor.PoolOp.avg true))),
        ("avg_exclude_pad", Lean.toJson (Op.Wire.poolOpCode (Tensor.PoolOp.avg false)))]),
      ("clamp", Json.mkObj [
        ("below", Lean.toJson (Op.Wire.clampBoundsCode .below)),
        ("above", Lean.toJson (Op.Wire.clampBoundsCode .above)),
        ("both", Lean.toJson (Op.Wire.clampBoundsCode .both))]),
      ("clamp_ties", Json.mkObj [
        ("interior", code (Op.Wire.clampTiesField .interior)),
        ("closed", code (Op.Wire.clampTiesField .closed)),
        ("split", code (Op.Wire.clampTiesField .split))]),
      ("scatter", Json.mkObj [
        ("replace", Lean.toJson
          (Op.Wire.scatterOpCode Tensor.ScatterOp.replace)),
        ("sum", Lean.toJson (Op.Wire.scatterOpCode (Tensor.ScatterOp.reduce .sum))),
        ("prod", Lean.toJson (Op.Wire.scatterOpCode (Tensor.ScatterOp.reduce .prod))),
        ("max", Lean.toJson (Op.Wire.scatterOpCode (Tensor.ScatterOp.reduce .max))),
        ("min", Lean.toJson (Op.Wire.scatterOpCode (Tensor.ScatterOp.reduce .min))),
        ("sum_exclude_self",
          Lean.toJson (Op.Wire.scatterOpCode (Tensor.ScatterOp.reduce .sum false))),
        ("prod_exclude_self",
          Lean.toJson (Op.Wire.scatterOpCode (Tensor.ScatterOp.reduce .prod false))),
        ("max_exclude_self",
          Lean.toJson (Op.Wire.scatterOpCode (Tensor.ScatterOp.reduce .max false))),
        ("min_exclude_self",
          Lean.toJson (Op.Wire.scatterOpCode (Tensor.ScatterOp.reduce .min false)))]),
      ("sqrt", Json.mkObj [
        ("unclamped", Lean.toJson (Op.Wire.sqrtPolicyCode Tensor.SqrtPolicy.unclamped)),
        ("clampNegative", Lean.toJson
          (Op.Wire.sqrtPolicyCode Tensor.SqrtPolicy.clampNegative))]),
      ("word", Json.mkObj [
        ("scalar", Lean.toJson (Op.Wire.bitcastSideCode Op.BitcastSide.scalar)),
        ("unsigned", Lean.toJson (Op.Wire.bitcastSideCode (Op.BitcastSide.integer false))),
        ("signed", Lean.toJson (Op.Wire.bitcastSideCode (Op.BitcastSide.integer true)))]),
      ("cast", Json.mkObj [
        ("bool", code (Op.Wire.castSourceField Op.CastSource.bool)),
        ("index", code (Op.Wire.castSourceField (Op.CastSource.index 0)))])]
  /-- A field of a record as the table lists it: a natural as itself, another field as
  `Json.ofOpField` writes it. -/
  code : Op.Wire.Field → Json
    | .nat value => Lean.toJson value
    | field => Json.ofOpField field
  /-- The JSON of an argument of a step: `["operand", k]`, `["zero"]` or `["node", j]`. -/
  arg : Pointwise.Arg → Json
    | .operand k => Json.arr #[Json.str "operand", Lean.toJson k]
    | .zero => Json.arr #[Json.str "zero"]
    | .node j => Json.arr #[Json.str "node", Lean.toJson j]
  /-- The JSON of a form: the element type its steps run at, whether a step reads the zero tensor,
  and the template of each step's wire record (`Pointwise.Template.ofRecord`) with its arguments. -/
  form (f : Pointwise.Fragment) (e : DType) : Json :=
    Json.mkObj [("at", Json.str e.describe),
        ("zero", Json.bool (Pointwise.Fragment.isZeroOperandUsed f)),
      ("steps", Json.arr (f.map fun (o, args) => Json.mkObj [
        ("record", (Pointwise.Template.ofRecord (Op.encode o)).toJson),
        ("args", Json.arr (args.map arg).toArray)]).toArray)]
  /-- The JSON of the entry `op`: its keyword or null, its arity and its forms by operand type and
  result type, without the pairs that have no form. -/
  entry (dtypes : List DType) (op : Pointwise.Entry) : Json :=
    Json.mkObj [
      ("keyword", match op.keyword with
        | some (key, value) => Json.arr #[Json.str key, Json.str value]
        | none => Json.null),
      ("arity", Lean.toJson op.arity),
      ("forms", Json.mkObj <| dtypes.filterMap fun operand =>
        let results := dtypes.filterMap fun d =>
          (op.form? operand d []).map fun (f, e) => (d.describe, form f e)
        if results.isEmpty then none else some (operand.describe, Json.mkObj results))]
  /-- The names of the pointwise operators, each once, in the order of `Pointwise.entries`. -/
  names : List String :=
    Pointwise.entries.foldl
      (fun acc op => if acc.contains op.name then acc else acc ++ [op.name]) []

/-- The op table at the element types named `names` (`DType.ofName`). It is rejected when `names` is
empty, as `verify ir --op-table` rejects it. -/
def opTableOfNames (names : List String) : Except String Json :=
  if names.isEmpty then
    .error "op table: give at least one element type name"
  else do
    let dtypes ← names.mapM DType.ofName
    pure (opTable dtypes)

/-- A table that `opTableOfNames` returns is `opTable` at the element types read from the names. -/
theorem opTableOfNames_ok {names : List String} {json : Json}
    (h : opTableOfNames names = .ok json) :
    ∃ dtypes, names.mapM DType.ofName = .ok dtypes ∧ json = opTable dtypes := by
  unfold opTableOfNames at h
  split at h
  · cases h
  obtain ⟨dtypes, hd, h⟩ := Except.bind_eq_ok_iff.1 h
  cases h
  exact ⟨dtypes, hd, rfl⟩

end TorchLean.IR
