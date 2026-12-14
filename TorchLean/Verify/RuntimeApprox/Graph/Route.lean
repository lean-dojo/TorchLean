/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.ApproxTensor
public import TorchLean.Verify.RuntimeApprox.Graph.Program

/-!
# Operator routes in recorded programs

A forward route (`RuntimeApprox.ForwardRoute fR fA`) bounds a value map `fA` at a runtime scalar
`α` against a value map `fR` at `ℝ`, from the bounds of the inputs and the runtime inputs: where
each value, frozen and detached input is within its bound, each index, Boolean and integer input is
the same at both scalars (`ValuesApprox`) and the route's premise holds, the outputs are within the
route's bound. For an operator it is the local theorem of its value map, which composes the
roundoff of the map with the propagation of the input errors, stated on port values. TorchLean
constructs no route for any operator: the caller of `Certifies.applyForward`, `applyTangent` or
`applyReverse` supplies the route of each operator it records. The routes that
`#roundoff_coverage` analyzes are another notion: each is one computation of a registered
declaration, such as an operator's arm of `Op.rule?`, a tensor function or a tape constructor
(`TorchLean.Verify.RuntimeApprox.Roundoff.Routes`), and an analysis that succeeds gives a theorem
on that computation alone, not a route of this module.

`FwdNode.ofRoute` makes a route the node of an operator recorded on resolved arguments. The bound of
each input is the bound of the variable it reads, or a given bound at a frozen datum
(`inputBounds`), and the node's premise asks that the arguments at the two scalars read the same
variables, frozen data within those bounds and the same index, Boolean and integer data
(`SameInputs`), with the route's premise. Its executable nodes are `opNode` of the rules whose
value maps the route bounds, the nodes that `TypedGraph.GraphM.apply` records. They apply
`Tensor.detach` to frozen and detached inputs, which is the identity at a runtime scalar without
differentiation metadata (`Algebraic.detach?` is `none`, the hypothesis `hdetach`), as at `ℝ`.
`Certifies.applyForward` records it with the operator, so a program recorded at `ℝ` and at `α` gets
its forward bound from the routes of its operators.

A tangent route (`RuntimeApprox.TangentRoute fR fA jR jA`) is a forward route with a bound on the
tangent maps `jR` and `jA`, from the bounds of the inputs and of their tangents, where the
tangent of each value port is within its bound (`TangentsApprox`). `TanNode.ofRoute` makes it the
tangent node of an operator, whose input tangents are bounded by those of the variables the value
ports read (`inputTangentBounds`, `SameInputs.tangents`). Its executable nodes are `opNode` of the
rules whose value and forward-mode maps the route bounds, and `Certifies.applyTangent` records it
with the operator, so the program gets its JVP bound (`LowersTo.jvp_approx`) from the tangent
routes of its operators.

A reverse route (`RuntimeApprox.ReverseRoute fR fA pR pA`) is a forward route with a bound on the
contributions of the pullbacks `pR` and `pA`, from the parent ids (which choose an alias rule), the
bounds of the inputs and of the output cotangent, where each value port's contribution is absent at
both scalars or within its bound (`GradsApprox`). `RevNode.ofRoute` makes it the reverse node of an
operator: the contributions are emitted in the rule's order as `ResolvedArgs.emit` does, and
`emitBounded` follows the same fold with the bound of each sum from an `Accumulation`, the bound
and theorem of context addition at the runtime scalar (`SameInputs.emit`). Its executable nodes
are `opNode` of the rules whose value maps and prepared pullbacks (`Tape.prepared`) the route
bounds, and `Certifies.applyReverse` records it with the operator, so the program gets its VJP
bound (`LowersTo.vjp_approx`) from the reverse routes of its operators.

Each relation on a port list holds port by port: it is `List.TProd.Forall₃` of its relation at one
port (`ValueApprox`, `TangentApprox`, `GradApprox`, `SameInput`), and each bound on a port list is
`List.TProd.zipWith` or `List.TProd.map` of its bound at one port (`inputBound`,
`inputTangentBound`), so the theorems that read them (`SameInputs.read`, `SameInputs.tangents`,
`SameInputs.ids`) are instances of the traversal lemmas (`Forall₃.map_zipWith`, `Forall₃.map_map`,
`Forall₃.toList_eq`, in `Graph/Program.lean`). The bounded contributions of a reverse node are
listed port by port as well (`boundedContribution?`, beside `ResolvedArgs.contribution?`), with
their theorems at one port (`boundedContribution?_map`, `SameInput.contribution`).
-/

@[expose] public section

namespace TorchLean

noncomputable section

open Tape TypedGraph TypedGraph.GraphM

namespace RuntimeApprox

variable {α : Type} [Storage α] {toSpec : α → ℝ} {ΔR ΔA : Type}

/-- One error bound per port. -/
abbrev PortBounds : List Port → Type := List.TProd fun _ => ℝ

/-- The value `y` at `α` of a port approximates `x` at `ℝ` within `e`: within the bound
(`ApproxTensor`) at a value, frozen or detached port, equal at an index, Boolean or integer port. -/
def ValueApprox (toSpec : α → ℝ) : (p : Port) → p.Carrier ℝ → p.Carrier α → ℝ → Prop
  | ⟨.value, _⟩, x, y, e | ⟨.frozen, _⟩, x, y, e | ⟨.detached, _⟩, x, y, e =>
      ApproxTensor (α := α) (toSpec := toSpec) x y e
  | ⟨.index _, _⟩, x, y, _ | ⟨.bool, _⟩, x, y, _ | ⟨.integer _ _, _⟩, x, y, _ => x = y

/-- The port values `vA` at `α` approximate `vS` at `ℝ` within `eps`, port by port
(`ValueApprox`). -/
def ValuesApprox (toSpec : α → ℝ) (ps : List Port) : Port.Values ℝ ps → Port.Values α ps →
    PortBounds ps → Prop :=
  List.TProd.Forall₃ (ValueApprox toSpec) ps

/-- A forward route between the value maps `fR` at `ℝ` and `fA` at `α`: a bound on the output from
the bounds of the inputs and the runtime inputs, its premise and the local theorem. -/
structure ForwardRoute (toSpec : α → ℝ) {ins : List Port} {s : Shape}
    (fR : Port.Values ℝ ins → Tensor ℝ s) (fA : Port.Values α ins → Tensor α s) where
  /-- The bound on the output, from the bounds of the inputs and the runtime inputs. -/
  bound : PortBounds ins → Port.Values α ins → ℝ
  /-- The condition under which `bound` holds, `True` for a bound that holds everywhere. -/
  premise : PortBounds ins → Port.Values α ins → Prop := fun _ _ => True
  /-- Inputs within their bounds where the premise holds give outputs within the bound. -/
  sound : ∀ (vS : Port.Values ℝ ins) (vA : Port.Values α ins) (eps : PortBounds ins),
    premise eps vA → ValuesApprox toSpec ins vS vA eps →
      ApproxTensor (α := α) (toSpec := toSpec) (fR vS) (fA vA) (bound eps vA)

/-- The bound of one input of resolved arguments: the bound in `eps` of the variable that a value,
detached or frozen-reference port reads, the given bound `e` at a frozen datum, and `0` at an
index, Boolean or integer port. -/
def inputBound {shapes : List Shape} (eps : ErrorBounds shapes) : (p : Port) →
    Port.Slot (Idx shapes) (Port.FrozenArg (Idx shapes) (ΔR → Tensor ℝ ·)) (Idx shapes)
      (fun β _ s => ΔR → Tensor β s) p → ℝ → ℝ
  | ⟨.value, _⟩, i, _ | ⟨.detached, _⟩, i, _ | ⟨.frozen, _⟩, .ref i, _ => eps.getIdx i
  | ⟨.frozen, _⟩, .data _, e => e
  | ⟨.index _, _⟩, _, _ | ⟨.bool, _⟩, _, _ | ⟨.integer _ _, _⟩, _, _ => 0

/-- The bound of each input of resolved arguments (`inputBound`), at the bounds `eData` of the
frozen data. -/
def inputBounds {shapes : List Shape} (eps : ErrorBounds shapes) (ps : List Port)
    (xsR : ResolvedArgs ℝ ΔR shapes ps) (eData : PortBounds ps) : PortBounds ps :=
  List.TProd.zipWith (inputBound eps) ps xsR eData

/-- One argument at `ℝ` and its counterpart at `α` correspond: they name the same variable at a
value, detached or frozen-reference port, the frozen datum at `dA` is within the bound `e` of the
one at `dR`, and index, Boolean and integer data are equal at `dR` and `dA`. -/
def SameInput (toSpec : α → ℝ) (dR : ΔR) (dA : ΔA) {shapes : List Shape} : (p : Port) →
    Port.Slot (Idx shapes) (Port.FrozenArg (Idx shapes) (ΔR → Tensor ℝ ·)) (Idx shapes)
      (fun β _ s => ΔR → Tensor β s) p →
    Port.Slot (Idx shapes) (Port.FrozenArg (Idx shapes) (ΔA → Tensor α ·)) (Idx shapes)
      (fun β _ s => ΔA → Tensor β s) p → ℝ → Prop
  | ⟨.value, _⟩, i, j, _ | ⟨.detached, _⟩, i, j, _ | ⟨.frozen, _⟩, .ref i, .ref j, _ => i = j
  | ⟨.frozen, _⟩, .data x, .data y, e => ApproxTensor (α := α) (toSpec := toSpec) (x dR) (y dA) e
  | ⟨.frozen, _⟩, .data _, .ref _, _ | ⟨.frozen, _⟩, .ref _, .data _, _ => False
  | ⟨.index _, _⟩, x, y, _ | ⟨.bool, _⟩, x, y, _ | ⟨.integer _ _, _⟩, x, y, _ => x dR = y dA

/-- The resolved arguments `xsR` at `ℝ` and `xsA` at `α` correspond port by port (`SameInput`),
with the bounds `eData` at the frozen data. -/
def SameInputs (toSpec : α → ℝ) (dR : ΔR) (dA : ΔA) {shapes : List Shape} (ps : List Port) :
    ResolvedArgs ℝ ΔR shapes ps → ResolvedArgs α ΔA shapes ps → PortBounds ps → Prop :=
  List.TProd.Forall₃ (SameInput toSpec dR dA) ps

/-- If the arguments at `ℝ` and at `α` satisfy `SameInputs` and the two contexts are within `eps`
of each other, the port values the arguments resolve to satisfy `ValuesApprox` at the input
bounds `inputBounds`. The runtime scalar must carry no differentiation metadata
(`Algebraic.detach?` is `none`, as over `ℝ`), so that `Tensor.detach` preserves frozen and
detached inputs. -/
theorem SameInputs.read [Context α] (hdetach : Algebraic.detach? (α := α) = none) {dR : ΔR}
    {dA : ΔA} {shapes : List Shape} {ctxS : TensorPack ℝ shapes} {ctxA : TensorPack α shapes}
    {eps : ErrorBounds shapes} (hctx : ApproxCtx (α := α) toSpec ctxS ctxA eps) (ps : List Port)
    (xsR : ResolvedArgs ℝ ΔR shapes ps) (xsA : ResolvedArgs α ΔA shapes ps)
    (eData : PortBounds ps) (h : SameInputs toSpec dR dA ps xsR xsA eData) :
    ValuesApprox toSpec ps (ResolvedArgs.read (.ofPack ctxS) dR ps xsR)
      (ResolvedArgs.read (.ofPack ctxA) dA ps xsA) (inputBounds eps ps xsR eData) := by
  have hkeep : ∀ {s : Shape} (x : Tensor α s), Tensor.detach x = x := fun x => by
    simp only [Tensor.detach, hdetach]
  have hreal : ∀ {s : Shape} (x : Tensor ℝ s), Tensor.detach x = x := fun _ => rfl
  refine List.TProd.Forall₃.map_zipWith (fun p x y e h => ?_) ps xsR xsA eData h
  match p, x, y, h with
  | ⟨.value, _⟩, i, j, h =>
      obtain rfl : i = j := h
      exact hctx.getIdx i
  | ⟨.detached, _⟩, i, j, h =>
      obtain rfl : i = j := h
      show ApproxTensor (α := α) (toSpec := toSpec) (Tensor.detach (ctxS.getIdx i))
        (Tensor.detach (ctxA.getIdx i)) _
      rw [hkeep, hreal]
      exact hctx.getIdx i
  | ⟨.frozen, _⟩, .ref i, .ref j, h =>
      obtain rfl : i = j := h
      show ApproxTensor (α := α) (toSpec := toSpec) (Tensor.detach (ctxS.getIdx i))
        (Tensor.detach (ctxA.getIdx i)) _
      rw [hkeep, hreal]
      exact hctx.getIdx i
  | ⟨.frozen, _⟩, .data x, .data y, h =>
      show ApproxTensor (α := α) (toSpec := toSpec) (Tensor.detach (x dR)) (Tensor.detach (y dA)) _
      rw [hkeep, hreal]
      exact h
  | ⟨.frozen, _⟩, .data _, .ref _, h | ⟨.frozen, _⟩, .ref _, .data _, h => exact False.elim h
  | ⟨.index _, _⟩, _, _, h | ⟨.bool, _⟩, _, _, h | ⟨.integer _ _, _⟩, _, _, h => exact h

/-- The tangent `y` at `α` of a port approximates `x` at `ℝ` within `e`: within the bound at a value
port. The other ports have no tangent. -/
def TangentApprox (toSpec : α → ℝ) : (p : Port) → p.Tangent ℝ → p.Tangent α → ℝ → Prop
  | ⟨.value, _⟩, x, y, e => ApproxTensor (α := α) (toSpec := toSpec) x y e
  | ⟨.frozen, _⟩, _, _, _ | ⟨.detached, _⟩, _, _, _ | ⟨.index _, _⟩, _, _, _ | ⟨.bool, _⟩, _, _, _
  | ⟨.integer _ _, _⟩, _, _, _ => True

/-- The port tangents `dA` at `α` approximate `dS` at `ℝ` within `eps`, port by port
(`TangentApprox`). -/
def TangentsApprox (toSpec : α → ℝ) (ps : List Port) : Port.Tangents ℝ ps → Port.Tangents α ps →
    PortBounds ps → Prop :=
  List.TProd.Forall₃ (TangentApprox toSpec) ps

/-- A tangent route: a forward route of the value maps `fR` and `fA` with a bound on the tangent
maps `jR` at `ℝ` and `jA` at `α`, from the bounds of the inputs and their tangents and the runtime
inputs and tangents, its premise and the local theorem. -/
structure TangentRoute (toSpec : α → ℝ) {ins : List Port} {s : Shape}
    (fR : Port.Values ℝ ins → Tensor ℝ s) (fA : Port.Values α ins → Tensor α s)
    (jR : Port.Values ℝ ins → Port.Tangents ℝ ins → Tensor ℝ s)
    (jA : Port.Values α ins → Port.Tangents α ins → Tensor α s) extends
    ForwardRoute toSpec fR fA where
  /-- The bound on the output tangent, from the bounds of the inputs and of their tangents and the
  runtime inputs and tangents. -/
  jvpBound : PortBounds ins → Port.Values α ins → PortBounds ins → Port.Tangents α ins → ℝ
  /-- The condition under which `jvpBound` holds, `True` for a bound that holds everywhere. -/
  jvpPremise : PortBounds ins → Port.Values α ins → PortBounds ins → Port.Tangents α ins → Prop :=
    fun _ _ _ _ => True
  /-- Inputs and tangents within their bounds where the premise holds give an output tangent within
  the bound. -/
  jvp_sound : ∀ (vS : Port.Values ℝ ins) (vA : Port.Values α ins) (eps : PortBounds ins)
    (dS : Port.Tangents ℝ ins) (dA : Port.Tangents α ins) (epsTan : PortBounds ins),
    jvpPremise eps vA epsTan dA → ValuesApprox toSpec ins vS vA eps →
      TangentsApprox toSpec ins dS dA epsTan →
        ApproxTensor (α := α) (toSpec := toSpec) (jR vS dS) (jA vA dA) (jvpBound eps vA epsTan dA)

/-- The bound of the tangent of one input of resolved arguments: the bound in `eps` of the
variable that a value port reads, and `0` at the other ports, which have no tangent. -/
def inputTangentBound {shapes : List Shape} (eps : ErrorBounds shapes) : (p : Port) →
    Port.Slot (Idx shapes) (Port.FrozenArg (Idx shapes) (ΔR → Tensor ℝ ·)) (Idx shapes)
      (fun β _ s => ΔR → Tensor β s) p → ℝ
  | ⟨.value, _⟩, i => eps.getIdx i
  | ⟨.frozen, _⟩, _ | ⟨.detached, _⟩, _ | ⟨.index _, _⟩, _ | ⟨.bool, _⟩, _
  | ⟨.integer _ _, _⟩, _ => 0

/-- The bound of the tangent of each input of resolved arguments (`inputTangentBound`). -/
def inputTangentBounds {shapes : List Shape} (eps : ErrorBounds shapes) (ps : List Port)
    (xsR : ResolvedArgs ℝ ΔR shapes ps) : PortBounds ps :=
  List.TProd.map (inputTangentBound eps) ps xsR

/-- If the arguments satisfy `SameInputs` and the context tangents are within `eps`, the port
tangents the arguments resolve to satisfy `TangentsApprox` at the bounds `inputTangentBounds`. -/
theorem SameInputs.tangents {dR : ΔR} {dA : ΔA} {shapes : List Shape}
    {dctxS : TensorPack ℝ shapes} {dctxA : TensorPack α shapes} {eps : ErrorBounds shapes}
    (hdctx : ApproxCtx (α := α) toSpec dctxS dctxA eps) (ps : List Port)
    (xsR : ResolvedArgs ℝ ΔR shapes ps) (xsA : ResolvedArgs α ΔA shapes ps)
    (eData : PortBounds ps) (h : SameInputs toSpec dR dA ps xsR xsA eData) :
    TangentsApprox toSpec ps (ResolvedArgs.tangents (.ofPack dctxS) ps xsR)
      (ResolvedArgs.tangents (.ofPack dctxA) ps xsA) (inputTangentBounds eps ps xsR) := by
  refine List.TProd.Forall₃.map_map (fun p x y e h => ?_) ps xsR xsA eData h
  match p, x, y, h with
  | ⟨.value, _⟩, i, j, h =>
      obtain rfl : i = j := h
      exact hdctx.getIdx i
  | ⟨.frozen, _⟩, _, _, _ | ⟨.detached, _⟩, _, _, _ | ⟨.index _, _⟩, _, _, _
  | ⟨.bool, _⟩, _, _, _ | ⟨.integer _ _, _⟩, _, _, _ => trivial

/-- The contribution `y` at `α` to a port approximates `x` at `ℝ` within `e`: at a value port both
absent, or both present and within the bound. The other ports receive none. -/
def GradApprox (toSpec : α → ℝ) : (p : Port) → p.Grad ℝ → p.Grad α → ℝ → Prop
  | ⟨.value, _⟩, x, y, e =>
      Option.Rel (fun x y => ApproxTensor (α := α) (toSpec := toSpec) x y e) x y
  | ⟨.frozen, _⟩, _, _, _ | ⟨.detached, _⟩, _, _, _ | ⟨.index _, _⟩, _, _, _ | ⟨.bool, _⟩, _, _, _
  | ⟨.integer _ _, _⟩, _, _, _ => True

/-- The contributions `gA` at `α` approximate `gS` at `ℝ` within `eps`, port by port
(`GradApprox`). -/
def GradsApprox (toSpec : α → ℝ) (ps : List Port) : Port.Grads ℝ ps → Port.Grads α ps →
    PortBounds ps → Prop :=
  List.TProd.Forall₃ (GradApprox toSpec) ps

/-- A reverse route: a forward route of the value maps `fR` and `fA` with a bound on the
contributions of the pullbacks `pR` at `ℝ` and `pA` at `α`, from the parent ids (which choose an
alias rule), the bounds of the inputs, the runtime inputs, the bound of the output cotangent and
the runtime cotangent, its premise and the local theorem. -/
structure ReverseRoute (toSpec : α → ℝ) {ins : List Port} {s : Shape}
    (fR : Port.Values ℝ ins → Tensor ℝ s) (fA : Port.Values α ins → Tensor α s)
    (pR : List (Option Nat) → Port.Values ℝ ins → Tensor ℝ s → Port.Grads ℝ ins)
    (pA : List (Option Nat) → Port.Values α ins → Tensor α s → Port.Grads α ins) extends
    ForwardRoute toSpec fR fA where
  /-- The bounds of the contributions, from the parent ids, the bounds of the inputs, the runtime
  inputs, the bound of the output cotangent and the runtime cotangent. -/
  vjpBound : List (Option Nat) → PortBounds ins → Port.Values α ins → ℝ → Tensor α s →
    PortBounds ins
  /-- The condition under which `vjpBound` holds, `True` for a bound that holds everywhere. -/
  vjpPremise : List (Option Nat) → PortBounds ins → Port.Values α ins → ℝ → Tensor α s → Prop :=
    fun _ _ _ _ _ => True
  /-- Inputs and a cotangent within their bounds where the premise holds give contributions within
  the bounds. -/
  vjp_sound : ∀ (ids : List (Option Nat)) (vS : Port.Values ℝ ins) (vA : Port.Values α ins)
    (eps : PortBounds ins) (δS : Tensor ℝ s) (δA : Tensor α s) (epsδ : ℝ),
    vjpPremise ids eps vA epsδ δA → ValuesApprox toSpec ins vS vA eps →
      ApproxTensor (α := α) (toSpec := toSpec) δS δA epsδ →
        GradsApprox toSpec ins (pR ids vS δS) (pA ids vA δA) (vjpBound ids eps vA epsδ δA)

/-- The accumulation of context cotangents at `α`: a bound on the sum of two contexts from the
bounds of the addends and the runtime addends, with its theorem, and `toSpec` reading the runtime
zero as `0`. -/
structure Accumulation (toSpec : α → ℝ) [Add α] [Zero α] where
  /-- The bound on the sum of two contexts. -/
  addBound : {Δ : List Shape} → ErrorBounds Δ → ErrorBounds Δ → TensorPack α Δ →
    TensorPack α Δ → ErrorBounds Δ
  /-- Contexts within their bounds have a sum within `addBound`. -/
  add_sound : ∀ {Δ : List Shape} (xS yS : TensorPack ℝ Δ) (xR yR : TensorPack α Δ)
    (epsx epsy : ErrorBounds Δ), ApproxCtx (α := α) toSpec xS xR epsx →
      ApproxCtx (α := α) toSpec yS yR epsy →
        ApproxCtx (α := α) toSpec (TensorPack.add (α := ℝ) xS yS) (TensorPack.add (α := α) xR yR)
          (addBound epsx epsy xR yR)
  /-- The runtime zero reads as `0`. -/
  toSpec_zero : toSpec 0 = 0

/-- The contribution of the gradient `g` at one port with its bound: at a value port that receives
a gradient, the bound `e` of the port at the variable it reads and `0` elsewhere, `none` at the
other ports. -/
def boundedContribution? [Zero α] {shapes : List Shape} : (p : Port) →
    Port.Slot (Idx shapes) (Port.FrozenArg (Idx shapes) (ΔA → Tensor α ·)) (Idx shapes)
      (fun β _ s => ΔA → Tensor β s) p → Port.Grad α p → ℝ →
      Option (ErrorBounds shapes × Contributions α shapes)
  | ⟨.value, _⟩, i, g, e =>
      Option.map (fun t => ((Pack.fill fun _ => (0 : ℝ)).set i.pos e, Contributions.single i t)) g
  | ⟨.frozen, _⟩, _, _, _ | ⟨.detached, _⟩, _, _, _ | ⟨.index _, _⟩, _, _, _ | ⟨.bool, _⟩, _, _, _
  | ⟨.integer _ _, _⟩, _, _, _ => none

/-- The contributions of the input gradients `gs` with their bounds in `eps`, port by port
(`boundedContribution?`). -/
def boundedContributions [Zero α] {shapes : List Shape} :
    (ps : List Port) → ResolvedArgs α ΔA shapes ps → Port.Grads α ps → PortBounds ps →
      List (Option (ErrorBounds shapes × Contributions α shapes))
  | [], _, _, _ => []
  | p :: ps, xs, gs, es =>
      boundedContribution? p xs.1 gs.1 es.1 :: boundedContributions ps xs.2 gs.2 es.2

/-- The contribution of `boundedContribution?` is that of `ResolvedArgs.contribution?`. -/
theorem boundedContribution?_map [Zero α] {shapes : List Shape} : (p : Port) →
    (x : Port.Slot (Idx shapes) (Port.FrozenArg (Idx shapes) (ΔA → Tensor α ·)) (Idx shapes)
      (fun β _ s => ΔA → Tensor β s) p) → (g : Port.Grad α p) → (e : ℝ) →
      (boundedContribution? p x g e).map Prod.snd = ResolvedArgs.contribution? p x g
  | ⟨.value, _⟩, _, none, _ | ⟨.value, _⟩, _, some _, _ => rfl
  | ⟨.frozen, _⟩, _, _, _ | ⟨.detached, _⟩, _, _, _ | ⟨.index _, _⟩, _, _, _ | ⟨.bool, _⟩, _, _, _
  | ⟨.integer _ _, _⟩, _, _, _ => rfl

/-- The contributions of `boundedContributions` are those of `ResolvedArgs.contributions`. -/
theorem boundedContributions_map [Zero α] {shapes : List Shape} :
    (ps : List Port) → (xs : ResolvedArgs α ΔA shapes ps) → (gs : Port.Grads α ps) →
      (es : PortBounds ps) → (boundedContributions ps xs gs es).map (Option.map Prod.snd) =
        ResolvedArgs.contributions ps xs gs
  | [], _, _, _ => rfl
  | p :: ps, xs, gs, es => congrArg₂ List.cons (boundedContribution?_map p xs.1 gs.1 es.1)
      (boundedContributions_map ps xs.2 gs.2 es.2)

/-- One accumulation step of `emitBounded`: the bound of the sum and the sum. -/
def accumulate [Add α] [Zero α] (acc : Accumulation toSpec) {shapes : List Shape}
    (p q : ErrorBounds shapes × Contributions α shapes) :
    ErrorBounds shapes × Contributions α shapes :=
  (acc.addBound p.1 q.1 (p.2.dense ()) (q.2.dense ()), p.2.add q.2)

/-- `ResolvedArgs.emit` with the bound of its dense pass: the contributions of `gs` with their
bounds in `eps` (`boundedContributions`), in the order `order`, accumulated left to right from the
first by `acc`, or the zero contribution at bound `0`. -/
def emitBounded [Add α] [Zero α] (acc : Accumulation toSpec) {shapes : List Shape}
    {ins : List Port} (order : List (Fin ins.length)) (xs : ResolvedArgs α ΔA shapes ins)
    (gs : Port.Grads α ins) (eps : PortBounds ins) :
    ErrorBounds shapes × Contributions α shapes :=
  match order.filterMap fun i => ((boundedContributions ins xs gs eps)[i.val]?).join with
  | [] => (Pack.fill fun _ => 0, Contributions.zero)
  | c :: cs => cs.foldl (accumulate acc) c

private theorem foldl_accumulate_snd [Add α] [Zero α] (acc : Accumulation toSpec)
    {shapes : List Shape} :
    (cs : List (ErrorBounds shapes × Contributions α shapes)) →
      (c : ErrorBounds shapes × Contributions α shapes) →
        (cs.foldl (accumulate acc) c).2 = (cs.map Prod.snd).foldl Contributions.add c.2
  | [], _ => rfl
  | d :: cs, c => foldl_accumulate_snd acc cs (accumulate acc c d)

/-- The contributions of `emitBounded` are those of `ResolvedArgs.emit`. -/
theorem emitBounded_snd [Add α] [Zero α] (acc : Accumulation toSpec) {shapes : List Shape}
    {ins : List Port} (order : List (Fin ins.length)) (xs : ResolvedArgs α ΔA shapes ins)
    (gs : Port.Grads α ins) (eps : PortBounds ins) :
    (emitBounded acc order xs gs eps).2 = ResolvedArgs.emit order xs gs := by
  have hmap : (order.filterMap fun i => ((boundedContributions ins xs gs eps)[i.val]?).join).map
      Prod.snd =
        order.filterMap fun i => ((ResolvedArgs.contributions ins xs gs)[i.val]?).join := by
    rw [← boundedContributions_map ins xs gs eps, List.map_filterMap]
    congr 1
    funext i
    rw [List.getElem?_map]
    cases ((boundedContributions ins xs gs eps)[i.val]?) with
    | none => rfl
    | some o => cases o <;> rfl
  unfold emitBounded ResolvedArgs.emit
  rw [← hmap]
  cases (order.filterMap fun i => ((boundedContributions ins xs gs eps)[i.val]?).join) with
  | nil => rfl
  | cons c cs => exact foldl_accumulate_snd acc cs c

/-- Lists related entrywise by `Option.Rel` are related at every position. -/
private theorem rel_getElem? {β γ : Type} {P : β → γ → Prop} :
    {l₁ : List β} → {l₂ : List γ} → List.Forall₂ P l₁ l₂ → (n : Nat) → Option.Rel P l₁[n]? l₂[n]?
  | _, _, .nil, _ => .none
  | _, _, .cons h _, 0 => .some h
  | _, _, .cons _ hs, n + 1 => rel_getElem? hs n

/-- Nested options related by `Option.Rel` join to related options. -/
private theorem rel_join {β γ : Type} {P : β → γ → Prop} :
    {a : Option (Option β)} → {b : Option (Option γ)} → Option.Rel (Option.Rel P) a b →
      Option.Rel P a.join b.join
  | _, _, .none => .none
  | _, _, .some .none => .none
  | _, _, .some (.some h) => .some h

/-- Options related by `Option.Rel` select related entries. -/
private theorem forall₂_filterMap {ι β γ : Type} {P : β → γ → Prop} {f : ι → Option β}
    {g : ι → Option γ} (h : ∀ i, Option.Rel P (f i) (g i)) :
    (l : List ι) → List.Forall₂ P (l.filterMap f) (l.filterMap g)
  | [] => .nil
  | i :: l => by
      rw [List.filterMap_cons, List.filterMap_cons]
      match f i, g i, h i with
      | _, _, .none => exact forall₂_filterMap h l
      | _, _, .some hab => exact .cons hab (forall₂_filterMap h l)

/-- The relation of a contribution at `ℝ` to a bounded contribution at `α`: the dense passes within
the bound. -/
def ContributionApprox (toSpec : α → ℝ) {shapes : List Shape} (cS : Contributions ℝ shapes)
    (p : ErrorBounds shapes × Contributions α shapes) : Prop :=
  ApproxCtx (α := α) toSpec (cS.dense ()) (p.2.dense ()) p.1

private theorem foldl_accumulate_approx [Add α] [Zero α] (acc : Accumulation toSpec)
    {shapes : List Shape} :
    {csS : List (Contributions ℝ shapes)} →
      {csA : List (ErrorBounds shapes × Contributions α shapes)} →
      List.Forall₂ (ContributionApprox toSpec) csS csA →
        ∀ {cS : Contributions ℝ shapes} {c : ErrorBounds shapes × Contributions α shapes},
          ContributionApprox toSpec cS c →
            ContributionApprox toSpec (csS.foldl Contributions.add cS)
              (csA.foldl (accumulate acc) c)
  | _, _, .nil, _, _, h => h
  | _, _, .cons hd hs, _, _, h =>
      foldl_accumulate_approx acc hs (by
        unfold ContributionApprox accumulate
        rw [Contributions.dense_add, Contributions.dense_add]
        exact acc.add_sound _ _ _ _ _ _ h hd)

/-- At an argument satisfying `SameInput`, a gradient within its bound gives a contribution within
the bound of `boundedContribution?`. -/
theorem SameInput.contribution [Zero α] {dR : ΔR} {dA : ΔA} {shapes : List Shape}
    (h0 : toSpec 0 = 0) : (p : Port) →
    (x : Port.Slot (Idx shapes) (Port.FrozenArg (Idx shapes) (ΔR → Tensor ℝ ·)) (Idx shapes)
      (fun β _ s => ΔR → Tensor β s) p) →
    (y : Port.Slot (Idx shapes) (Port.FrozenArg (Idx shapes) (ΔA → Tensor α ·)) (Idx shapes)
      (fun β _ s => ΔA → Tensor β s) p) → (eData : ℝ) → (gS : Port.Grad ℝ p) →
    (gA : Port.Grad α p) → (e : ℝ) → SameInput toSpec dR dA p x y eData →
      GradApprox toSpec p gS gA e →
        Option.Rel (ContributionApprox toSpec) (ResolvedArgs.contribution? p x gS)
          (boundedContribution? p y gA e)
  | ⟨.value, _⟩, i, j, _, x, y, e, hij, hxy => by
      obtain rfl : i = j := hij
      have hxy : Option.Rel (fun x y => ApproxTensor (α := α) (toSpec := toSpec) x y e) x y := hxy
      cases hxy with
      | none => exact .none
      | some ht =>
          refine .some ?_
          unfold ContributionApprox
          rw [Contributions.dense_single, Contributions.dense_single]
          exact ApproxCtx.single h0 ht i
  | ⟨.frozen, _⟩, _, _, _, _, _, _, _, _ | ⟨.detached, _⟩, _, _, _, _, _, _, _, _
  | ⟨.index _, _⟩, _, _, _, _, _, _, _, _ | ⟨.bool, _⟩, _, _, _, _, _, _, _, _
  | ⟨.integer _ _, _⟩, _, _, _, _, _, _, _, _ => .none

/-- At arguments satisfying `SameInputs`, gradients within their bounds give contributions within
the bounds of `boundedContributions`. -/
theorem SameInputs.contributions [Zero α] {dR : ΔR} {dA : ΔA} {shapes : List Shape}
    (h0 : toSpec 0 = 0) :
    (ps : List Port) → (xsR : ResolvedArgs ℝ ΔR shapes ps) → (xsA : ResolvedArgs α ΔA shapes ps) →
      (eData : PortBounds ps) → (gS : Port.Grads ℝ ps) → (gA : Port.Grads α ps) →
      (eps : PortBounds ps) → SameInputs toSpec dR dA ps xsR xsA eData →
      GradsApprox toSpec ps gS gA eps →
        List.Forall₂ (Option.Rel (ContributionApprox toSpec))
          (ResolvedArgs.contributions ps xsR gS) (boundedContributions ps xsA gA eps)
  | [], _, _, _, _, _, _, _, _ => .nil
  | p :: ps, xsR, xsA, eData, gS, gA, eps, ⟨hx, h⟩, ⟨hg, hgs⟩ =>
      .cons (SameInput.contribution h0 p xsR.1 xsA.1 eData.1 gS.1 gA.1 eps.1 hx hg)
        (SameInputs.contributions h0 ps xsR.2 xsA.2 eData.2 gS.2 gA.2 eps.2 h hgs)

/-- At arguments satisfying `SameInputs`, gradients within their bounds, emitted in one order,
give dense contributions within the bound of `emitBounded`. -/
theorem SameInputs.emit [Add α] [Zero α] (acc : Accumulation toSpec) {dR : ΔR} {dA : ΔA}
    {shapes : List Shape} {ins : List Port} (order : List (Fin ins.length))
    {xsR : ResolvedArgs ℝ ΔR shapes ins} {xsA : ResolvedArgs α ΔA shapes ins}
    {eData : PortBounds ins} {gS : Port.Grads ℝ ins} {gA : Port.Grads α ins}
    {eps : PortBounds ins} (hsame : SameInputs toSpec dR dA ins xsR xsA eData)
    (hg : GradsApprox toSpec ins gS gA eps) :
    ApproxCtx (α := α) toSpec ((ResolvedArgs.emit order xsR gS).dense ())
      ((ResolvedArgs.emit order xsA gA).dense ()) (emitBounded acc order xsA gA eps).1 := by
  rw [← emitBounded_snd acc order xsA gA eps]
  have hrel := forall₂_filterMap (fun i : Fin ins.length => rel_join (rel_getElem?
    (SameInputs.contributions acc.toSpec_zero ins xsR xsA eData gS gA eps hsame hg) i.val)) order
  unfold ResolvedArgs.emit emitBounded
  revert hrel
  generalize order.filterMap (fun i => ((ResolvedArgs.contributions ins xsR gS)[i.val]?).join) = lS
  generalize order.filterMap (fun i => ((boundedContributions ins xsA gA eps)[i.val]?).join) = lA
  intro hrel
  match lS, lA, hrel with
  | [], [], .nil =>
      rw [Contributions.dense_zero, Contributions.dense_zero]
      exact ApproxCtx.zero acc.toSpec_zero
  | _ :: _, _ :: _, .cons hd hs => exact foldl_accumulate_approx acc hs hd

/-- Arguments satisfying `SameInputs` name the same parents. -/
theorem SameInputs.ids {dR : ΔR} {dA : ΔA} {shapes : List Shape} (ps : List Port)
    (xsR : ResolvedArgs ℝ ΔR shapes ps) (xsA : ResolvedArgs α ΔA shapes ps)
    (eData : PortBounds ps) (h : SameInputs toSpec dR dA ps xsR xsA eData) :
    ResolvedArgs.ids ps xsR = ResolvedArgs.ids ps xsA := by
  refine List.TProd.Forall₃.toList_eq (fun p x y e h => ?_) ps xsR xsA eData h
  match p, x, y, h with
  | ⟨.value, _⟩, i, j, h | ⟨.detached, _⟩, i, j, h =>
      obtain rfl : i = j := h
      rfl
  | ⟨.frozen, _⟩, _, _, _ | ⟨.index _, _⟩, _, _, _ | ⟨.bool, _⟩, _, _, _
  | ⟨.integer _ _, _⟩, _, _, _ => rfl

/-- At a port with a `Unit` tangent (`unitTangent?`), every tangent is that one. -/
theorem unitTangent?_unique : (p : Port) → {u : Port.Tangent α p} →
    unitTangent? (α := α) p = some u → ∀ u', u' = u
  | ⟨.value, _⟩, _, h, _ => by simp [unitTangent?] at h
  | ⟨.frozen, _⟩, _, _, _ | ⟨.detached, _⟩, _, _, _ | ⟨.index _, _⟩, _, _, _
  | ⟨.bool, _⟩, _, _, _ | ⟨.integer _ _, _⟩, _, _, _ => rfl

/-- At a list of ports with `Unit` tangents (`unitTangents?`), every tangent is that one. -/
theorem unitTangents?_unique : (ps : List Port) → {u : Port.Tangents α ps} →
    unitTangents? (α := α) ps = some u → ∀ u', u' = u
  | [], (), _, () => rfl
  | p :: ps, _, h, u' => by
      change (do let x ← unitTangent? p; pure (x, ← unitTangents? ps)) = some _ at h
      cases hp : unitTangent? (α := α) p with
      | none => rw [hp] at h; cases h
      | some _ =>
          cases hu : unitTangents? (α := α) ps with
          | none => rw [hp, hu] at h; cases h
          | some _ =>
              rw [hp, hu] at h
              cases h
              exact Prod.ext (unitTangent?_unique p hp u'.1) (unitTangents?_unique ps hu u'.2)

section

variable [Context α]

/-- The forward node of an operator recorded on the resolved arguments `xsR` at `ℝ` and `xsA` at
`α`, from a forward route of the value maps of its rules `ruleR` and `ruleA`: the nodes `opNode`
of the rules on the arguments, the route's bound at the bounds of the inputs (`inputBounds`, with
`eData` at the frozen data), and as premise `SameInputs` on the arguments together with the
route's premise. The runtime scalar carries no differentiation metadata (`hdetach`, by `rfl` at
the rounded reals and the configured formats), so `Tensor.detach` preserves the frozen and detached
inputs. -/
def FwdNode.ofRoute (dR : ΔR) (dA : ΔA) {shapes : List Shape} {ins rest : List Port} {s : Shape}
    (ruleR : Op.Rule ℝ ins (.value s :: rest)) (ruleA : Op.Rule α ins (.value s :: rest))
    (jvpR : Port.Values ℝ ins → Port.Tangents ℝ ins → Port.Tangents ℝ (.value s :: rest))
    (jvpA : Port.Values α ins → Port.Tangents α ins → Port.Tangents α (.value s :: rest))
    (unitsR : Port.Tangents ℝ rest) (unitsA : Port.Tangents α rest)
    (route : ForwardRoute toSpec (fun v => (ruleR.forward v).1) (fun v => (ruleA.forward v).1))
    (eData : PortBounds ins) (xsR : ResolvedArgs ℝ ΔR shapes ins)
    (xsA : ResolvedArgs α ΔA shapes ins) (hdetach : Algebraic.detach? (α := α) = none := by rfl) :
    FwdNode (α := α) toSpec dR dA shapes s where
  real := opNode ruleR jvpR unitsR xsR
  runtime := opNode ruleA jvpA unitsA xsA
  bound eps x :=
    route.bound (inputBounds eps ins xsR eData) (ResolvedArgs.read (.ofPack x) dA ins xsA)
  premise eps x := SameInputs toSpec dR dA ins xsR xsA eData ∧
    route.premise (inputBounds eps ins xsR eData) (ResolvedArgs.read (.ofPack x) dA ins xsA)
  sound _ _ _ hp hctx :=
    route.sound _ _ _ hp.2 (SameInputs.read hdetach hctx ins xsR xsA eData hp.1)

/-- The tangent node of an operator recorded on the resolved arguments `xsR` at `ℝ` and `xsA` at
`α`, from a tangent route of the value and forward-mode maps of its rules: the forward node of its
forward route (`FwdNode.ofRoute`), the route's tangent bound at the bounds of the inputs and of
their tangents (`inputTangentBounds`), and as premise `SameInputs` on the arguments together with
the route's tangent premise. -/
def TanNode.ofRoute (dR : ΔR) (dA : ΔA) {shapes : List Shape} {ins rest : List Port} {s : Shape}
    (ruleR : Op.Rule ℝ ins (.value s :: rest)) (ruleA : Op.Rule α ins (.value s :: rest))
    (jvpR : Port.Values ℝ ins → Port.Tangents ℝ ins → Port.Tangents ℝ (.value s :: rest))
    (jvpA : Port.Values α ins → Port.Tangents α ins → Port.Tangents α (.value s :: rest))
    (unitsR : Port.Tangents ℝ rest) (unitsA : Port.Tangents α rest)
    (route : TangentRoute toSpec (fun v => (ruleR.forward v).1) (fun v => (ruleA.forward v).1)
      (fun v dv => (jvpR v dv).1) (fun v dv => (jvpA v dv).1))
    (eData : PortBounds ins) (xsR : ResolvedArgs ℝ ΔR shapes ins)
    (xsA : ResolvedArgs α ΔA shapes ins) (hdetach : Algebraic.detach? (α := α) = none := by rfl) :
    TanNode (α := α) toSpec dR dA shapes s where
  toFwdNode := FwdNode.ofRoute dR dA ruleR ruleA jvpR jvpA unitsR unitsA route.toForwardRoute eData
    xsR xsA hdetach
  jvpBound eps x epsTan dx :=
    route.jvpBound (inputBounds eps ins xsR eData) (ResolvedArgs.read (.ofPack x) dA ins xsA)
      (inputTangentBounds epsTan ins xsR) (ResolvedArgs.tangents (.ofPack dx) ins xsA)
  jvpPremise eps x epsTan dx := SameInputs toSpec dR dA ins xsR xsA eData ∧
    route.jvpPremise (inputBounds eps ins xsR eData) (ResolvedArgs.read (.ofPack x) dA ins xsA)
      (inputTangentBounds epsTan ins xsR) (ResolvedArgs.tangents (.ofPack dx) ins xsA)
  jvp_sound _ _ _ _ _ _ hp hctx hdctx := route.jvp_sound _ _ _ _ _ _ hp.2
    (SameInputs.read hdetach hctx ins xsR xsA eData hp.1)
    (SameInputs.tangents hdctx ins xsR xsA eData hp.1)

/-- The reverse node of an operator recorded on the resolved arguments `xsR` at `ℝ` and `xsA` at
`α`, from a reverse route of the value maps and prepared pullbacks (`Tape.prepared`, with the
cotangents `unitsR` and `unitsA` of the other outputs) of its rules, which emit in one order: the
forward node of its forward route (`FwdNode.ofRoute`), the bound of `emitBounded` on the route's
bounds of the contributions at the bounds of the inputs (`inputBounds`), and as premise
`SameInputs` on the arguments together with the route's premise. -/
def RevNode.ofRoute (acc : Accumulation toSpec) (dR : ΔR) (dA : ΔA)
    {shapes : List Shape} {ins rest : List Port} {s : Shape}
    (ruleR : Op.Rule ℝ ins (.value s :: rest)) (ruleA : Op.Rule α ins (.value s :: rest))
    (jvpR : Port.Values ℝ ins → Port.Tangents ℝ ins → Port.Tangents ℝ (.value s :: rest))
    (jvpA : Port.Values α ins → Port.Tangents α ins → Port.Tangents α (.value s :: rest))
    (unitsR : Port.Tangents ℝ rest) (unitsA : Port.Tangents α rest)
    (horder : ruleR.order = ruleA.order)
    (route : ReverseRoute toSpec (fun v => (ruleR.forward v).1) (fun v => (ruleA.forward v).1)
      (fun ids v δ => (Tape.prepared ruleR ids v (Port.Flags.all ins)).1.pullback (δ, unitsR))
      (fun ids v δ => (Tape.prepared ruleA ids v (Port.Flags.all ins)).1.pullback (δ, unitsA)))
    (eData : PortBounds ins) (xsR : ResolvedArgs ℝ ΔR shapes ins)
    (xsA : ResolvedArgs α ΔA shapes ins) (hdetach : Algebraic.detach? (α := α) = none := by rfl) :
    RevNode (α := α) toSpec dR dA shapes s where
  toFwdNode := FwdNode.ofRoute dR dA ruleR ruleA jvpR jvpA unitsR unitsA route.toForwardRoute eData
    xsR xsA hdetach
  vjpBound eps x epsδ δ := (emitBounded acc ruleA.order xsA
    ((Tape.prepared ruleA (ResolvedArgs.ids ins xsA) (ResolvedArgs.read (.ofPack x) dA ins xsA)
      (Port.Flags.all ins)).1.pullback (δ, unitsA))
    (route.vjpBound (ResolvedArgs.ids ins xsA) (inputBounds eps ins xsR eData)
      (ResolvedArgs.read (.ofPack x) dA ins xsA) epsδ δ)).1
  vjpPremise eps x epsδ δ := SameInputs toSpec dR dA ins xsR xsA eData ∧
    route.vjpPremise (ResolvedArgs.ids ins xsA) (inputBounds eps ins xsR eData)
      (ResolvedArgs.read (.ofPack x) dA ins xsA) epsδ δ
  vjp_sound _ _ _ _ _ _ hp hctx hδ := by
    dsimp only [FwdNode.ofRoute, opNode]
    rw [horder, SameInputs.ids ins xsR xsA eData hp.1, TensorLookup.toPackAlong_eq,
      TensorLookup.toPackAlong_eq]
    exact SameInputs.emit acc ruleA.order hp.1 (route.vjp_sound _ _ _ _ _ _ _ hp.2
      (SameInputs.read hdetach hctx ins xsR xsA eData hp.1) hδ)

/-- An operator whose rules at `ℝ` and `α` have a forward route between their value maps is
certified by the node of the route (`FwdNode.ofRoute`). -/
theorem Certifies.applyForward {dR : ΔR} {dA : ΔA} {Γ : List Shape} {ins rest : List Port}
    {s : Shape} (op : Op ins (.value s :: rest)) [supR : Op.Supported ℝ op]
    [supA : Op.Supported α op] (argsR : Args ℝ ΔR ins) (argsA : Args α ΔA ins)
    (hsame : SameVars ins argsR argsA) {ruleR : Op.Rule ℝ ins (.value s :: rest)}
    {ruleA : Op.Rule α ins (.value s :: rest)}
    {jvpR : Port.Values ℝ ins → Port.Tangents ℝ ins → Port.Tangents ℝ (.value s :: rest)}
    {jvpA : Port.Values α ins → Port.Tangents α ins → Port.Tangents α (.value s :: rest)}
    {unitsR : Port.Tangents ℝ rest} {unitsA : Port.Tangents α rest}
    (hR : @Op.rule? ℝ _ _ supR.caps _ _ op = some ruleR)
    (hA : @Op.rule? α _ _ supA.caps _ _ op = some ruleA) (hjR : ruleR.jvp? = some jvpR)
    (hjA : ruleA.jvp? = some jvpA) (huR : unitTangents? (α := ℝ) rest = some unitsR)
    (huA : unitTangents? (α := α) rest = some unitsA)
    (route : ForwardRoute toSpec (fun v => (ruleR.forward v).1) (fun v => (ruleA.forward v).1))
    (eData : PortBounds ins) (hdetach : Algebraic.detach? (α := α) = none := by rfl) :
    Certifies (FwdNode.Runs dR dA) (GraphM.apply (Γ := Γ) op argsR)
      (GraphM.apply (Γ := Γ) op argsA)
      (CertM.push fun ss => do
        let xsR ← GraphM.resolve (.ofContext Γ ss) ins argsR
        let xsA ← GraphM.resolve (.ofContext Γ ss) ins argsA
        Pure.pure (FwdNode.ofRoute dR dA ruleR ruleA jvpR jvpA unitsR unitsA route eData xsR xsA
          hdetach)) := by
  refine Certifies.apply op argsR argsA
    (fun _ xsR xsA => FwdNode.ofRoute dR dA ruleR ruleA jvpR jvpA unitsR unitsA route eData xsR xsA
      hdetach)
    hsame fun ruleR' jvpR' hR' hjR' => ?_
  rw [hR] at hR'
  cases hR'
  rw [hjR] at hjR'
  cases hjR'
  refine ⟨ruleA, jvpA, hA, hjA, fun unitsR' unitsA' _ _ _ _ _ => ?_⟩
  rw [unitTangents?_unique rest huR unitsR', unitTangents?_unique rest huA unitsA']
  exact ⟨rfl, rfl⟩

/-- An operator whose rules at `ℝ` and `α` have a tangent route between their value and
forward-mode maps is certified by the node of the route (`TanNode.ofRoute`). -/
theorem Certifies.applyTangent {dR : ΔR} {dA : ΔA} {Γ : List Shape} {ins rest : List Port}
    {s : Shape} (op : Op ins (.value s :: rest)) [supR : Op.Supported ℝ op]
    [supA : Op.Supported α op] (argsR : Args ℝ ΔR ins) (argsA : Args α ΔA ins)
    (hsame : SameVars ins argsR argsA) {ruleR : Op.Rule ℝ ins (.value s :: rest)}
    {ruleA : Op.Rule α ins (.value s :: rest)}
    {jvpR : Port.Values ℝ ins → Port.Tangents ℝ ins → Port.Tangents ℝ (.value s :: rest)}
    {jvpA : Port.Values α ins → Port.Tangents α ins → Port.Tangents α (.value s :: rest)}
    {unitsR : Port.Tangents ℝ rest} {unitsA : Port.Tangents α rest}
    (hR : @Op.rule? ℝ _ _ supR.caps _ _ op = some ruleR)
    (hA : @Op.rule? α _ _ supA.caps _ _ op = some ruleA) (hjR : ruleR.jvp? = some jvpR)
    (hjA : ruleA.jvp? = some jvpA) (huR : unitTangents? (α := ℝ) rest = some unitsR)
    (huA : unitTangents? (α := α) rest = some unitsA)
    (route : TangentRoute toSpec (fun v => (ruleR.forward v).1) (fun v => (ruleA.forward v).1)
      (fun v dv => (jvpR v dv).1) (fun v dv => (jvpA v dv).1))
    (eData : PortBounds ins) (hdetach : Algebraic.detach? (α := α) = none := by rfl) :
    Certifies (TanNode.Runs dR dA) (GraphM.apply (Γ := Γ) op argsR)
      (GraphM.apply (Γ := Γ) op argsA)
      (CertM.push fun ss => do
        let xsR ← GraphM.resolve (.ofContext Γ ss) ins argsR
        let xsA ← GraphM.resolve (.ofContext Γ ss) ins argsA
        Pure.pure (TanNode.ofRoute dR dA ruleR ruleA jvpR jvpA unitsR unitsA route eData xsR xsA
          hdetach)) := by
  refine Certifies.apply op argsR argsA
    (fun _ xsR xsA => TanNode.ofRoute dR dA ruleR ruleA jvpR jvpA unitsR unitsA route eData xsR xsA
      hdetach)
    hsame fun ruleR' jvpR' hR' hjR' => ?_
  rw [hR] at hR'
  cases hR'
  rw [hjR] at hjR'
  cases hjR'
  refine ⟨ruleA, jvpA, hA, hjA, fun unitsR' unitsA' _ _ _ _ _ => ?_⟩
  rw [unitTangents?_unique rest huR unitsR', unitTangents?_unique rest huA unitsA']
  exact ⟨rfl, rfl⟩

/-- An operator whose rules at `ℝ` and `α` have a reverse route between their value maps and
prepared pullbacks, and emit in one order, is certified by the node of the route
(`RevNode.ofRoute`). -/
theorem Certifies.applyReverse (acc : Accumulation toSpec) {dR : ΔR} {dA : ΔA}
    {Γ : List Shape} {ins rest : List Port} {s : Shape} (op : Op ins (.value s :: rest))
    [supR : Op.Supported ℝ op] [supA : Op.Supported α op] (argsR : Args ℝ ΔR ins)
    (argsA : Args α ΔA ins) (hsame : SameVars ins argsR argsA)
    {ruleR : Op.Rule ℝ ins (.value s :: rest)} {ruleA : Op.Rule α ins (.value s :: rest)}
    {jvpR : Port.Values ℝ ins → Port.Tangents ℝ ins → Port.Tangents ℝ (.value s :: rest)}
    {jvpA : Port.Values α ins → Port.Tangents α ins → Port.Tangents α (.value s :: rest)}
    {unitsR : Port.Tangents ℝ rest} {unitsA : Port.Tangents α rest}
    (hR : @Op.rule? ℝ _ _ supR.caps _ _ op = some ruleR)
    (hA : @Op.rule? α _ _ supA.caps _ _ op = some ruleA) (hjR : ruleR.jvp? = some jvpR)
    (hjA : ruleA.jvp? = some jvpA) (huR : unitTangents? (α := ℝ) rest = some unitsR)
    (huA : unitTangents? (α := α) rest = some unitsA) (horder : ruleR.order = ruleA.order)
    (route : ReverseRoute toSpec (fun v => (ruleR.forward v).1) (fun v => (ruleA.forward v).1)
      (fun ids v δ => (Tape.prepared ruleR ids v (Port.Flags.all ins)).1.pullback (δ, unitsR))
      (fun ids v δ => (Tape.prepared ruleA ids v (Port.Flags.all ins)).1.pullback (δ, unitsA)))
    (eData : PortBounds ins) (hdetach : Algebraic.detach? (α := α) = none := by rfl) :
    Certifies (RevNode.Runs dR dA) (GraphM.apply (Γ := Γ) op argsR)
      (GraphM.apply (Γ := Γ) op argsA)
      (CertM.push fun ss => do
        let xsR ← GraphM.resolve (.ofContext Γ ss) ins argsR
        let xsA ← GraphM.resolve (.ofContext Γ ss) ins argsA
        Pure.pure (RevNode.ofRoute acc dR dA ruleR ruleA jvpR jvpA unitsR unitsA horder route
          eData xsR xsA hdetach)) := by
  refine Certifies.apply op argsR argsA
    (fun _ xsR xsA => RevNode.ofRoute acc dR dA ruleR ruleA jvpR jvpA unitsR unitsA horder route
      eData xsR xsA hdetach)
    hsame fun ruleR' jvpR' hR' hjR' => ?_
  rw [hR] at hR'
  cases hR'
  rw [hjR] at hjR'
  cases hjR'
  refine ⟨ruleA, jvpA, hA, hjA, fun unitsR' unitsA' _ _ _ _ _ => ?_⟩
  rw [unitTangents?_unique rest huR unitsR', unitTangents?_unique rest huA unitsA']
  exact ⟨rfl, rfl⟩

end

end RuntimeApprox

end

end TorchLean
