/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Replay
public import TorchLean.NN.IR.Tangent
public import TorchLean.NN.Program

/-!
# Forward mode over any interpreter

`Dual.M m` is the interpreter of dual tensors over an interpreter `m` of the `Ops` interface (an
eager session on the CPU or CUDA, the typed graph builder, the checked pure interpreter, ...). A
reference of `Dual.M m` at shape `s` (`Dual.Ref`) is a reference of `m` for the primal and an
optional one for the tangent, `none` where the tangent is zero, so constants and model state add no
work. Every operation runs in `m`: an operator runs once on the primals, and its tangent is the
forward rule of `TorchLean.IR.Tangent.rule` (the rules of `IR.Graph.tangent`, written with
registered operators, so no second table of rules exists) on the primals, the operator's outputs and
the tangents of its value inputs, whose nodes `IR.Replay.run` runs in `m`. An input at a frozen,
detached, index, Boolean or integer port has no tangent, as in `IR.Tangent.rule` and in the host
transforms (`autograd.Model.derivative`). A constant, a random operator and an observed scalar
carry none either. An operator that has no forward rule, such as `softmax`, is reported through the
base interpreter's `Ops.fail`, an error on a session or in a graph builder, and never becomes a zero
tangent; the total denotation `Ops Id` ignores the report and carries a zero tangent on.

Nesting `Dual.M` `k` times gives `k` directions: a reference of `Dual.M (Dual.M m)` holds the four
coefficients of `Dual.Nested α 2` as references of `m`, the last direction outermost.
`Dual.coefficients f args directions` seeds the arguments of a program `f` with one direction per
level, runs `f` once, and returns all `2^k` coefficients as references of `m`, the derivative along
each subset of the directions, so `[d, d]` gives `f`, `D_d f` and `D_d² f` from one run.
`Dual.derivative` is the coefficient of every direction, the iterated directional derivative
`D_{d_k} ... D_{d_1} f (args)`. On an eager CUDA session every coefficient is a device tensor on
the session's tape, and the session's reverse sweep differentiates any loss built from them
(reverse over forward): residuals of differential equations in a physics-informed loss, gradient
penalties (`∇_θ (|∇_x f|² / 2)` is `∇_θ D_g f` with `g = ∇_x f` held fixed), Jacobian-vector and
Hessian-vector regularizers. The trainers run such a loss like any other, since it is a `Program`.
Like the graph builders, `Dual.M` has no `updateBuffers?`, so a layer's buffer update does not run
under it.

Scope and trust: the transformer covers every program whose operators have rules in
`IR.Tangent.rule`, and on a given interpreter, those whose rules use operators it runs. Those rules
are tested against the proved host transforms, which differentiate
over nested dual scalars (`autograd.Model.derivative_eq`), but no theorem relates a whole run of
`Dual.M` to a derivative (`TorchLean.NN.IR.TangentEval` proves the nodes of single rules), and over
a floating-point scalar the coefficients are rounded evaluations whose rounding differs from the
nested-dual evaluation's: the `tanh` rule is `(1 - y²) dx` from the rounded value `y`, as
`IR.Tangent.rule` documents.
-/

@[expose] public section

namespace TorchLean.Dual

/-- The interpreter of dual tensors over `m`. It runs in `m`; only its references differ. -/
def M (m : Type → Type) : Type → Type := m

instance instMonadM {m : Type → Type} [Monad m] : Monad (M m) := inferInstanceAs (Monad m)

/-- A dual tensor of the interpreter `m` at shape `s`: the reference of the primal and that of the
tangent, `none` where the tangent is zero. -/
abbrev Ref (m : Type → Type) (α : Type) [Storage α] [Context α] [Ops m α] (s : Shape) : Type :=
  Ops.Ref (m := m) (α := α) s × Option (Ops.Ref (m := m) (α := α) s)

variable {m : Type → Type} [Monad m] {α : Type} [Storage α] [Context α] [Ops m α]

/-- The arguments of an operator on dual tensors, as `Ops.applyAll` of `Dual.M m` takes them. -/
abbrev Args (m : Type → Type) (α : Type) [Storage α] [Context α] [Ops m α] (ps : List Port) :
    Type :=
  Port.Args (Dual.Ref m α) (Port.FrozenArg (Dual.Ref m α) (Ops.DataRef (m := m) (α := α) α)) ps
    (Ops.DataRef (m := m) (α := α))

/-- The primal arguments: the primal reference of each value, detached and frozen reference, the
data as it is. -/
def primals (ps : List Port) (args : Args m α ps) :
    Port.Args (Ops.Ref (m := m) (α := α))
      (Port.FrozenArg (Ops.Ref (m := m) (α := α)) (Ops.DataRef (m := m) (α := α) α)) ps
      (Ops.DataRef (m := m) (α := α)) :=
  List.TProd.map (Port.Slot.map (fun x => x.1)
    (fun | .data d => .data d | .ref x => .ref x.1) (fun x => x.1) (fun d => d)) ps args

/-- The tangent of each input, one entry per port: the tangent reference at a value port that has
one, and `none` at a zero tangent and at a frozen, detached, index, Boolean or integer port. -/
def tangents (ps : List Port) (args : Args m α ps) : List (Option (IR.Replay.Value m α)) :=
  List.TProd.toList (fun p x => match p, x with
    | ⟨.value, s⟩, x => x.2.map fun d => (⟨⟨.value, s⟩, d⟩ : IR.Replay.Value m α)
    | _, _ => none) ps args

/-- The outputs `ys` with the tangent `t` at the first output, a value port of `t`'s shape, and
`none` for another port. -/
def withTangent : (ps : List Port) → Port.Outs (Dual.Ref m α) ps (Ops.DataRef (m := m) (α := α)) →
    IR.Replay.Value m α → Option (Port.Outs (Dual.Ref m α) ps (Ops.DataRef (m := m) (α := α)))
  | ⟨.value, s⟩ :: _, (y, rest), ⟨⟨.value, t⟩, d⟩ =>
      if h : t = s then some ((y.1, some (h ▸ d)), rest) else none
  | _, _, _ => none

/-- The tangent of the first output of `op` at the primal inputs `xs`, its outputs `ys` and the
input tangents `dxs` (`tangents`), as a value of `m`: `IR.Tangent.rule` on a graph whose inputs
`0, 1, ...` are the inputs of `op`, whose next node is `op` and whose later inputs are the nonzero
tangents, then the nodes the rule appends, run in `m` (`IR.Replay.run`). `none` is a zero tangent;
an error is the rule's (an operator without a forward rule) or the replay's. -/
def ruleTangent {ins outs : List Port} (op : Op ins outs)
    (xs : Port.Args (Ops.Ref (m := m) (α := α))
      (Port.FrozenArg (Ops.Ref (m := m) (α := α)) (Ops.DataRef (m := m) (α := α) α)) ins
      (Ops.DataRef (m := m) (α := α)))
    (ys : Port.Outs (Ops.Ref (m := m) (α := α)) outs (Ops.DataRef (m := m) (α := α)))
    (dxs : List (Option (IR.Replay.Value m α))) :
    m (Except String (Option (IR.Replay.Value m α))) := do
  let k := ins.length
  let inputs : IR.Graph.Builder :=
    { nodes := (ins.mapIdx fun i p => IR.Node.input i p).toArray }
  let xRefs : List IR.Ref := (List.range k).map fun i => ⟨i, 0⟩
  let (b, _) := inputs.op op xRefs
  let (b, dRefs, dValues) := dxs.foldl
    (init := (b, ([] : List (Option IR.Ref)), (#[] : Array (List (Option (IR.Replay.Value m α))))))
    fun (b, refs, values) d => match d with
      | none => (b, refs ++ [none], values)
      | some v =>
          let (b, r) := b.input (k + 1 + values.size) v.1
          (b, refs ++ [some r], values.push [some v])
  match IR.Tangent.rule ({ builder := b, payload := {} } : IR.Tangent.State α) ⟨k, 0⟩
      ⟨ins, outs, op⟩ xRefs dRefs with
  | .error e => pure (.error e)
  | .ok (_, none) => pure (.ok none)
  | .ok (st, some t) =>
      let known := ((IR.Replay.ofArgs ins xs).map fun v => [some v]).toArray ++
        #[IR.Replay.ofOuts outs ys] ++ dValues
      match ← IR.Replay.run st.builder.nodes st.payload known with
      | .error e => pure (.error e)
      | .ok values => match IR.Replay.lookup values t with
        | some v => pure (.ok (some v))
        | none => pure (.error "the forward rule's tangent has no value")

/-- `Ops.applyAll` of `Dual.M m`: `op` on the primal arguments in `m`, then the tangent of its first
output (`ruleTangent`) when an input has a nonzero tangent and that output is a value port. Its
other outputs carry no tangent. A failed rule is reported through `Ops.fail` of `m`. -/
def applyAll {ins outs : List Port} (op : Op ins outs) [Op.Supported α op] (args : Args m α ins) :
    m (Port.Outs (Dual.Ref m α) outs (Ops.DataRef (m := m) (α := α))) := do
  let xs := primals ins args
  let ys ← Ops.applyAll (m := m) op xs
  let lifted := Port.Outs.map (fun y => (y, none)) (fun x => x) outs ys
  let dxs := tangents ins args
  if dxs.all Option.isNone then return lifted
  match ← ruleTangent op xs ys dxs with
  | .ok none => return lifted
  | .ok (some t) => match withTangent outs lifted t with
    | some outs => return outs
    | none => do
        Ops.fail (m := m) (α := α) s!"forward mode: the tangent of \
          `{op.tag}` is not at its first output"
        return lifted
  | .error e => do
      Ops.fail (m := m) (α := α) s!"forward mode: `{op.tag}`: {e}"
      return lifted

/-- The interpreter of dual tensors over `m` (module doc). -/
instance instOps : Ops (M m) α where
  Ref := Dual.Ref m α
  DataRef := Ops.DataRef (m := m) (α := α)
  dataConst := Ops.dataConst (m := m) (α := α)
  mapData := Ops.mapData (m := m) (α := α)
  const := fun t => (do pure (← Ops.const (m := m) (α := α) t, none) : m _)
  observe := fun x => (Ops.observe (m := m) (α := α) x.1 : m α)
  applyAll := fun {_ _} op [_supported : Op.Supported α op] args => (applyAll op args : m _)
  applyRandom := fun op seed args =>
    (do pure (← Ops.applyRandom (m := m) (α := α) op seed (primals _ args), none) : m _)
  atomic := fun act => (Ops.atomic (m := m) (α := α) act : m _)
  fail := fun message => (Ops.fail (m := m) (α := α) message : m _)

/-- The coefficients of `f` at `args` along `directions`, the outermost direction first, at the
level `m` reached so far: `lift` reads the references of the base interpreter `m₀` at that level,
and `lower` lists the coefficients of a reference of that level as references of `m₀`. -/
def coefficientsAux {Γ : List Shape} {τ : Shape} (f : Program α Γ τ) {m₀ : Type → Type}
    [Ops m₀ α] : {m : Type → Type} → [Monad m] → [Ops m α] →
    (∀ {s : Shape}, Ops.Ref (m := m₀) (α := α) s → Ops.Ref (m := m) (α := α) s) →
    (∀ {s : Shape}, Ops.Ref (m := m) (α := α) s → Array (Option (Ops.Ref (m := m₀) (α := α) s))) →
    Pack (Ops.Ref (m := m) (α := α)) Γ →
    List (Pack (fun s => Option (Ops.Ref (m := m₀) (α := α) s)) Γ) →
    m (Array (Option (Ops.Ref (m := m₀) (α := α) τ)))
  | m, _, _, _, lower, args, [] => do
      let y ← (CurriedRef.uncurry (f (m := m)) args : m _)
      pure (lower y)
  | m, _, _, lift, lower, args, d :: ds =>
      let seeded : Pack (Dual.Ref m α) Γ := Pack.zipWith (fun a d => (a, d.map lift)) args d
      (coefficientsAux f (m := M m) (fun x => ((lift x, none) : Dual.Ref m α _))
        (fun (y : Dual.Ref m α _) =>
          let primal := lower y.1
          primal ++ match y.2 with
            | some t => lower t
            | none => Array.replicate primal.size none)
        seeded ds : m _)

/--
Every mixed derivative coefficient of the program `f` at `args` along `directions`, as operations
of the interpreter `m`: for `directions = [d_0, ..., d_(k-1)]`, each a pack with one optional
direction per argument (`none`: the argument is held fixed in that direction), entry `i` of the
`2^k` entries is the derivative of `f` along the directions whose bit is set in `i`, `D_{d_j} ...`
over those `j` (entry `0` is `f (args)`), and `none` where it is zero: the coefficients of
`Dual.Nested` and `DualTensor.jet`. The program runs once in `Dual.M` nested once per direction,
the last direction outermost. An operator of `f` without a forward rule is reported through
`Ops.fail` (module doc).
-/
def coefficients {Γ : List Shape} {τ : Shape} (f : Program α Γ τ)
    (args : Pack (Ops.Ref (m := m) (α := α)) Γ)
    (directions : List (Pack (fun s => Option (Ops.Ref (m := m) (α := α) s)) Γ)) :
    m (Array (Option (Ops.Ref (m := m) (α := α) τ))) :=
  coefficientsAux f (m₀ := m) (m := m) (fun x => x) (fun x => #[some x]) args directions.reverse

/-- The iterated directional derivative `D_{d_(k-1)} ... D_{d_0} f (args)` of the program `f`
along `directions` (`coefficients`, the entry of every direction), as operations of `m`, a
constant zero where `f` does not depend on them. No direction is `f (args)` itself, and a direction
repeated `k` times gives the `k`-th derivative along it. PyTorch analogue: nested
`torch.func.jvp`. -/
def derivative {Γ : List Shape} {τ : Shape} (f : Program α Γ τ)
    (args : Pack (Ops.Ref (m := m) (α := α)) Γ)
    (directions : List (Pack (fun s => Option (Ops.Ref (m := m) (α := α) s)) Γ)) :
    m (Ops.Ref (m := m) (α := α) τ) := do
  match (← coefficients f args directions).back? with
  | some (some y) => pure y
  | _ => Ops.const (m := m) (α := α) (Tensor.zeros τ)

end TorchLean.Dual
