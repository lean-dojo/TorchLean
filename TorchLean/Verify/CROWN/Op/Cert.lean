/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.Op
public import TorchLean.Verify.CROWN.FlatBox.Matmul
public import TorchLean.Verify.CROWN.FlatBox.Flatten

/-!
# The IBP certificate on operator graphs

Every operator has one entry in the rule table `intervalRule`: the kind of its interval rule
(`IntervalRule.kind`) and the number of its leading references that the rule reads as constants
(`IntervalRule.consts`). The engine's rule (`Op.ibp?`) and the certificate rule (`cert?`) both
select their transfer by that kind, so neither returns a box for an operator whose kind has no
transfer in that rule.

`step?` is the interval step at a node of a graph of registered operators, at any scalar and for any
rule on operator nodes. An input node takes its seed box when the box has the input port's size and
ordered endpoints (`isInputBox`), a constant node takes its point box, and an operator node applies
the rule to the boxes of its references. Both rules here select a transfer from the operator alone
and apply it to the boxes of the references after the constant ones (`readBoxes`,
`IntervalRule.consts`). They are therefore monotone in the table: a box computed on a table `c` is
also computed on any table `c'` that keeps every box `c` assigns to those references
(`readBoxes_mono`, `shared?_mono`), and two tables that agree on the references give the same
result (`cert?_congr`). `shared?` is such a rule at any scalar with endpoint operations
(`BoundOps`, `NonlinearBoundOps`), with a transfer for each operator of kind `shared` in
`intervalRule` (`sharedTransfer`). The certificate rule `cert?` at `ℝ` uses endpoint min-max for
tanh and sigmoid and clipped midpoints for sine and cosine (`backendTransfer`, by `CROWN.IBP`, the
operators of kind `backend`), equals `shared?` at kind `shared` (`cert?_eq_shared?`) and returns no
box at the other kinds (`shared?_of_cert?`). The certificate step is `step?` at `cert?`.

Tanh and sigmoid increase, so their endpoint min-max is Eq. (7) of Gowal et al. (2018,
arXiv:1810.12715). We wrote the clipped midpoints by hand from `|sin x - sin m| ≤ |x - m|`, and the
same for cosine. They need no case split on the period, at a cost in width: on `[0, π]` the sine
rule gives about `[-0.571, 1]`, where the range is `[0, 1]`.

A linear layer's weight and bias are read from the constant nodes its references name (`constAt?`),
and its box is the interval linear layer at each leading row (`FlatBox.linear?`). A matrix product
contracts over the layout of its own ports (`matmulLayout`: batch broadcasting and vector operands
as the operator states them), and a scaled product is the same contraction times its frozen scale. A
concatenation follows the layout of its ports (`catLayout`). A convolution reads its kernel and its
bias from constant nodes. Its box is the interval convolution on the dense layout of the kernel in
PyTorch's layout, with the input box and the kernel permuted into that layout and the box permuted
back (`convBox?`). Every other operator, and an operator node with a reference to an output other
than `0`, has no box, and neither has a node whose box would have a NaN endpoint. `CertFixpoint`
says that a table is the fixpoint of the certificate step.

The semantics the certificate is proved against is the graph's own evaluator: `evalNode?` is
`IR.Node.eval` at a node on the outputs of the nodes before it. `EvalFixpoint` says that a table of
node outputs is the fixpoint of `evalNode?`, and `evalFixpoint_iff_run` proves that the fixpoint is
exactly the outputs of a successful `IR.Graph.run`.
-/

@[expose] public section

namespace TorchLean.CROWN.Op

open FloatLib.Numerics (MathFunctions)
open Graph

/-- The kinds of interval rule an operator has (`IntervalRule.kind`). -/
inductive RuleKind where
  /-- The engine's rule and the certificate rule are both `shared?`. -/
  | shared
  /-- The engine takes the backend's enclosure, and the certificate rule endpoint min-max or
  clipped midpoints. -/
  | backend
  /-- Only the engine has a rule, from directed endpoint operations. -/
  | directed
  /-- Neither the engine nor the certificate rule gives a box. -/
  | unsupported
  deriving DecidableEq

/-- The entry of an operator in the rule table `intervalRule`. -/
structure IntervalRule where
  /-- The kind of the operator's rule, which picks the engine's rule (`Op.ibp?`) and the
  certificate rule (`cert?`). -/
  kind : RuleKind
  /-- The number of leading references that the rule reads as constants (`readBoxes`). -/
  consts : Nat := 0

/-- The rule table, one entry per operator, from which the kind of its interval rule, its constant
references and the dispatch of the engine's rule `Op.ibp?` and of the certificate rule `cert?` are
read. A linear layer reads its weight and bias, and a convolution its kernel and bias, from its
first two references. A matrix product has a rule only in the left fold, a division only with
rounding `none` or `trunc`, a clamp only with frozen bounds at both ends or tensor bounds (as
`maximum`, `minimum` or both) and a reduction only by sum, maximum or minimum. -/
def intervalRule : IR.Operator → IntervalRule
  | ⟨_, _, .linear⟩ | ⟨_, _, .conv ..⟩ => { kind := .shared, consts := 2 }
  | ⟨_, _, .detach⟩ | ⟨_, _, .add⟩ | ⟨_, _, .sub⟩ | ⟨_, _, .mul⟩ | ⟨_, _, .relu⟩
  | ⟨_, _, .silu⟩ | ⟨_, _, .softplus ..⟩ | ⟨_, _, .safeLogSoftplus⟩
  | ⟨_, _, .matmul (order := .leftFold) ..⟩ | ⟨_, _, .scaledMatmul (order := .leftFold) ..⟩
  | ⟨_, _, .cat _ _⟩ => { kind := .shared }
  | ⟨_, _, .tanh⟩ | ⟨_, _, .sigmoid⟩ | ⟨_, _, .sin⟩ | ⟨_, _, .cos⟩ => { kind := .backend }
  | ⟨_, _, .reshape _⟩ | ⟨_, _, .exp⟩ | ⟨_, _, .log⟩ | ⟨_, _, .sqrt _⟩ | ⟨_, _, .reciprocal⟩
  | ⟨_, _, .neg⟩ | ⟨_, _, .square⟩ | ⟨_, _, .batchNormRunning _⟩ | ⟨_, _, .scale⟩
  | ⟨_, _, .leakyReLU⟩ | ⟨_, _, .elu⟩ | ⟨_, _, .gelu _⟩ | ⟨_, _, .sinh⟩
  | ⟨_, _, .cosh⟩ | ⟨_, _, .logSoftmax _⟩ | ⟨_, _, .cumsum _⟩ | ⟨_, _, .select⟩
  | ⟨_, _, .pad _ _ _⟩ | ⟨_, _, .gather _ _ _⟩ | ⟨_, _, .embedding⟩ | ⟨_, _, .sign⟩
  | ⟨_, _, .floor⟩ | ⟨_, _, .ceil⟩ | ⟨_, _, .round⟩ | ⟨_, _, .trunc⟩ | ⟨_, _, .frac⟩ | ⟨_, _, .atan⟩
  | ⟨_, _, .asin⟩ | ⟨_, _, .acos⟩ | ⟨_, _, .erf⟩ | ⟨_, _, .expm1⟩ | ⟨_, _, .exp2⟩ | ⟨_, _, .asinh⟩
  | ⟨_, _, .tan⟩ | ⟨_, _, .log1p⟩ | ⟨_, _, .log2⟩ | ⟨_, _, .log10⟩ | ⟨_, _, .rsqrt⟩
  | ⟨_, _, .fmax⟩ | ⟨_, _, .fmin⟩ | ⟨_, _, .atan2⟩ | ⟨_, _, .hypot⟩ | ⟨_, _, .contract _ _ _⟩
  | ⟨_, _, .fmod⟩ | ⟨_, _, .remainder⟩ | ⟨_, _, .copysign⟩ | ⟨_, _, .pool _ _ _⟩
  | ⟨_, _, .abs⟩ | ⟨_, _, .maximum⟩ | ⟨_, _, .minimum⟩ | ⟨_, _, .softmax _⟩ | ⟨_, _, .rand _⟩
  | ⟨_, _, .bernoulli _⟩ | ⟨_, _, .permute _ _ _⟩ | ⟨_, _, .slice _ _ _ _ _⟩ | ⟨_, _, .flip _⟩
  | ⟨_, _, .broadcast _ _⟩ | ⟨_, _, .indexAt _ _⟩ | ⟨_, _, .mseLoss _⟩ | ⟨_, _, .maskedSoftmax _⟩
  | ⟨_, _, .layerNorm _ _ _⟩ | ⟨_, _, .mulDiv⟩ | ⟨_, _, .mulDivTangent⟩
  | ⟨_, _, .mean _ _⟩ => { kind := .directed }
  | ⟨_, _, .div rounding⟩ =>
      { kind := if rounding = .none ∨ rounding = .trunc then .directed else .unsupported }
  | ⟨_, _, .clamp bounds bound _⟩ =>
      { kind := if bounds = .both ∨ bound = .tensor then .directed else .unsupported }
  | ⟨_, _, .reduce op _ _ _⟩ =>
      { kind := if op = .sum ∨ op = .max ∨ op = .min then .directed else .unsupported }
  | _ => { kind := .unsupported }

/-- The transfer `f?` of operator `o` on the boxes of its references after its constant ones
(`IntervalRule.consts`): none where `f?` is none or one of those references has no box. -/
def readBoxes {β γ : Type} (boxes : Array (Option β)) (o : IR.Operator) (refs : List IR.Ref)
    (f? : Option (List β → Option γ)) : Option γ :=
  f?.bind fun f => ((refs.drop (intervalRule o).consts).mapM (box? boxes)).bind f

section

variable {β γ : Type} {c c' : Array (Option β)} {o : IR.Operator} {f : List β → Option γ} {y : γ}

/-- If `c'` keeps every box `c` assigns to a reference of `refs`, reading the boxes of `refs` from
`c'` succeeds with the same list whenever reading them from `c` does. -/
theorem mapM_box?_mono :
    ∀ {refs : List IR.Ref} {xs : List β},
      (∀ r ∈ refs, ∀ x, box? c r = some x → box? c' r = some x) →
        refs.mapM (box? c) = some xs → refs.mapM (box? c') = some xs
  | [], _, _, hx => hx
  | r :: rs, xs, hc, hx => by
      simp only [List.mapM_cons, Option.bind_eq_bind, Option.bind_eq_some_iff,
        Option.pure_def, Option.some.injEq] at hx ⊢
      obtain ⟨x, hr, ys, hys, rfl⟩ := hx
      exact ⟨x, hc r (by simp) x hr, ys,
        mapM_box?_mono (fun r' hr' => hc r' (List.mem_cons_of_mem _ hr')) hys, rfl⟩

/-- `readBoxes` at no transfer gives none. -/
theorem readBoxes_none {refs : List IR.Ref} :
    readBoxes c o refs (none : Option (List β → Option γ)) = none :=
  rfl

/-- `readBoxes` at the transfer `f`. -/
theorem readBoxes_some {refs : List IR.Ref} :
    readBoxes c o refs (some f) = ((refs.drop (intervalRule o).consts).mapM (box? c)).bind f :=
  rfl

/-- Monotonicity of `readBoxes` in the table: a result on `c` is also the result on any table `c'`
that keeps every box `c` assigns to a reference of `refs`. -/
theorem readBoxes_mono {refs : List IR.Ref} {f? : Option (List β → Option γ)}
    (hc : ∀ r ∈ refs, ∀ x, box? c r = some x → box? c' r = some x)
    (h : readBoxes c o refs f? = some y) : readBoxes c' o refs f? = some y := by
  cases f? with
  | none => cases h
  | some f =>
    rw [readBoxes_some] at h ⊢
    obtain ⟨xs, hxs, hy⟩ := Option.bind_eq_some_iff.mp h
    exact Option.bind_eq_some_iff.mpr
      ⟨xs, mapM_box?_mono (fun r hr => hc r (List.mem_of_mem_drop hr)) hxs, hy⟩

/-- `readBoxes` gives equal results on tables that give the references equal boxes. -/
theorem readBoxes_congr {refs : List IR.Ref} {f? : Option (List β → Option γ)}
    (h : ∀ r ∈ refs, box? c r = box? c' r) : readBoxes c o refs f? = readBoxes c' o refs f? :=
  Option.ext fun _ => ⟨readBoxes_mono fun r hr _ hx => (h r hr).symm.trans hx,
    readBoxes_mono fun r hr _ hx => (h r hr).trans hx⟩

/-- A result of `readBoxes` at the transfer `f` is `f` on boxes of the references after the constant
ones (`IntervalRule.consts`), one per reference. At a known list of references `obtain` takes the
boxes apart. -/
theorem readBoxes_eq_some {refs : List IR.Ref} (h : readBoxes c o refs (some f) = some y) :
    ∃ xs, List.Forall₂ (fun r x => box? c r = some x) (refs.drop (intervalRule o).consts) xs ∧
      f xs = some y := by
  rw [readBoxes_some] at h
  obtain ⟨xs, hxs, hy⟩ := Option.bind_eq_some_iff.mp h
  exact ⟨xs, List.mapM_eq_some_iff_forall₂.mp hxs, hy⟩

end

section

variable {α : Type} [Storage α] [Context α]

/-- Whether `B` is a box of the input port `p`: `p` carries the scalar, as a constant's port must
for its point box (`flatOf`), and `B` has one entry per coordinate of `p` and ordered endpoints. -/
def isInputBox (p : Port) (B : FlatBox α) : Bool :=
  p.kind.isScalar && B.dim == p.shape.size && Box.isOrdered B.box.lo B.box.hi

/-- The interval step at node `id` under the operator rule `rule`: the seed box of an input when it
is a box of the input's port (`isInputBox`), the point box of a constant, and `rule` on the boxes of
an operator node's references. An operator node with a reference to an output other than `0` gets
none, and so does a box with a NaN endpoint, which the comparisons of a later rule would drop. -/
def step? (G : IR.Graph) (P : IR.Payload α)
    (rule : Array (Option (FlatBox α)) → IR.Operator → List IR.Ref → Option (FlatBox α))
    (seeds : Nat → Option (FlatBox α)) (boxes : Array (Option (FlatBox α))) (id : Nat) :
    Option (FlatBox α) :=
  Option.filter (fun B => B.box.lo.all (!Algebraic.isNaN ·) && B.box.hi.all (!Algebraic.isNaN ·)) <|
    match G.nodes[id]? with
    | some (.input _ p) => (seeds id).filter (isInputBox p)
    | some (.const _) =>
        (constValue? G P id >>= flatOf).map fun v =>
            ⟨v.shape, v.tensor, v.tensor⟩
    | some (.op o refs) =>
        if refs.all (·.out == 0) then rule boxes o refs.toList else none
    | none => none

variable [BoundOps α] [NonlinearBoundOps α]

/-- The transfer of operator `o` on references `refs` that the engine (`ibp?`) and the certificate
(`cert?`) share, on the boxes of the references after the constant ones. A linear
layer's weight and bias and a convolution's kernel and bias are read from the constant nodes the
first two references name. Tanh, sigmoid, sine, cosine and every other operator not of kind `shared`
in `intervalRule` have none. A transfer gives none on a number of boxes other than its arity and on
lengths its operator does not take: the sum, difference and product take two boxes of one length
(`FlatBox.zip?`), and the matrix products the operand lengths of their layout and a scale of
length one (`FlatBox.matmul?`, `FlatBox.scalar?`). Softplus takes the softplus bounds of `x` when
`beta` is the point one and otherwise divides the softplus bounds of `x * beta` by `beta`
(`FlatBox.softplusWith?`), and at its linear tail takes their hull with the input's box, without
reading the threshold. -/
def sharedTransfer (G : IR.Graph) (P : IR.Payload α) :
    IR.Operator → List IR.Ref → Option (List (FlatBox α) → Option (FlatBox α))
  | ⟨_, _, .detach⟩, _ => some (fun | [B] => some B | _ => none)
  | ⟨_, _, .add⟩, _ => some (fun | [B₁, B₂] => FlatBox.zip? Box.add B₁ B₂ | _ => none)
  | ⟨_, _, .sub⟩, _ => some (fun | [B₁, B₂] => FlatBox.zip? Box.sub B₁ B₂ | _ => none)
  | ⟨_, _, .mul⟩, _ => some (fun | [B₁, B₂] => FlatBox.zip? Box.mul B₁ B₂ | _ => none)
  | ⟨_, _, .relu⟩, _ => some (fun | [B] => some (FlatBox.relu B) | _ => none)
  | ⟨_, _, .silu⟩, _ => some (fun | [B] => FlatBox.silu? B | _ => none)
  | ⟨_, _, .softplus .smooth⟩, _ =>
      some (fun | [B, beta] => FlatBox.softplusWith? B beta | _ => none)
  | ⟨_, _, .softplus .linear⟩, _ => some (fun
      | [B, beta, _] => do (B.combine .hull (← FlatBox.softplusWith? B beta)).toOption
      | _ => none)
  | ⟨_, _, .safeLogSoftplus⟩, _ =>
      some (fun | [B, epsilon] => FlatBox.safeLogSoftplus? B epsilon | _ => none)
  | ⟨_, _, .linear (lead := L) (inDim := n) (outDim := m)⟩, [rW, rb, _] => some (fun
      | [X] => do
          let W ← constAt? G P rW (.value [m, n])
          let b ← constAt? G P rb (.value [m])
          FlatBox.linear? { inDim := n, outDim := m, layer := { weight := W, bias := b } } L.size X
      | _ => none)
  | ⟨_, _, .matmul (batchA := bA) (batchB := bB) (batch := b) (m := m) (n := n) (p := p) lv rv
      _ _ _ _ .leftFold⟩, _ => some (fun
      | [L, R] => FlatBox.matmul? (matmulLayout lv rv bA bB b m n p) L R
      | _ => none)
  | ⟨_, _, .scaledMatmul (batchA := bA) (batchB := bB) (batch := b) (m := m) (n := n) (p := p) lv
      rv _ _ _ _ .leftFold⟩, _ => some (fun
      | [L, R, S] => do
          let W ← FlatBox.matmul? (matmulLayout lv rv bA bB b m n p) L R
          let s ← FlatBox.scalar? S
          some (FlatBox.scale W s)
      | _ => none)
  | ⟨_, _, .conv (k := k) dims stride padLow padHigh dilation groups _ _ _ _⟩,
      [rK, rb, _] => some (fun
      | [X] => do
          let K ← constAt? G P rK (.value k)
          let b ← constAt? G P rb (.value [k.extent (dims.kernel ⟨0, by omega⟩)])
          convBox? dims stride padLow padHigh dilation groups K b X
      | _ => none)
  | ⟨_, _, .cat (s := s) dim sizes⟩, _ =>
      some fun bs => Box.cat? (catLayout s dim sizes) bs.toArray
  | _, _ => none

/-- The box of operator `o` on references `refs` by `sharedTransfer`, from the boxes they name. -/
def shared? (G : IR.Graph) (P : IR.Payload α) (boxes : Array (Option (FlatBox α)))
    (o : IR.Operator) (refs : List IR.Ref) : Option (FlatBox α) :=
  readBoxes boxes o refs (sharedTransfer G P o refs)

/-- Monotonicity of `shared?` in the table: a box for operator `o` on references `refs` on `c` is
also the box on any table `c'` that keeps every box `c` assigns to a reference of `refs`. -/
theorem shared?_mono {G : IR.Graph} {P : IR.Payload α} {c c' : Array (Option (FlatBox α))}
    {o : IR.Operator} {refs : List IR.Ref}
    (hc : ∀ r ∈ refs, ∀ x, box? c r = some x → box? c' r = some x) {B : FlatBox α}
    (h : shared? G P c o refs = some B) : shared? G P c' o refs = some B :=
  readBoxes_mono hc h

end

noncomputable section

/-- The certificate transfer of tanh, sigmoid, sine and cosine on the box of their reference:
endpoint min-max for tanh and sigmoid and clipped midpoints for sine and cosine. Every other
operator has none, and a transfer gives none on other than one box. -/
def backendTransfer : IR.Operator → Option (List (FlatBox ℝ) → Option (FlatBox ℝ))
  | ⟨_, _, .tanh⟩ => some (fun
      | [B] =>
        some ⟨B.dim, IBP.mapMinmax (α := ℝ) MathFunctions.tanh B.box⟩
      | _ => none)
  | ⟨_, _, .sigmoid⟩ => some (fun
      | [B] =>
        some ⟨B.dim, IBP.mapMinmax (α := ℝ) Context.sigmoid B.box⟩
      | _ => none)
  | ⟨_, _, .sin⟩ => some (fun
      | [B] =>
        some ⟨B.dim, IBP.midpoint (α := ℝ) MathFunctions.sin B.box⟩
      | _ => none)
  | ⟨_, _, .cos⟩ => some (fun
      | [B] =>
        some ⟨B.dim, IBP.midpoint (α := ℝ) MathFunctions.cos B.box⟩
      | _ => none)
  | _ => none

/-- The certificate box of operator `o` on references `refs`, from the boxes they name, by the
kind of `o` in `intervalRule`: `sharedTransfer` at `ℝ` at kind `shared`, `backendTransfer` at kind
`backend` (tanh, sigmoid, sine and cosine), and none at the other kinds. -/
def cert? (G : IR.Graph) (P : IR.Payload ℝ) (cert : Array (Option (FlatBox ℝ)))
    (o : IR.Operator) (refs : List IR.Ref) : Option (FlatBox ℝ) :=
  readBoxes cert o refs
    (match (intervalRule o).kind with
      | .shared => sharedTransfer (α := ℝ) G P o refs
      | .backend => backendTransfer o
      | .directed | .unsupported => none)

/-- The operators of kind `backend` in `intervalRule`, tanh, sigmoid, sine and cosine: the engine's
rule is the backend's enclosure while the certificate rule keeps endpoint min-max and clipped
midpoints. -/
def BackendEnclosure (o : IR.Operator) : Prop :=
  (intervalRule o).kind = .backend

/-- The certificate rule `cert?` at an operator of kind `shared` is `shared?` at ℝ. -/
theorem cert?_eq_shared? {G : IR.Graph} {P : IR.Payload ℝ}
    {c : Array (Option (FlatBox ℝ))} {o : IR.Operator} {refs : List IR.Ref}
    (ho : (intervalRule o).kind = .shared) :
    cert? G P c o refs = shared? (α := ℝ) G P c o refs := by
  simp only [cert?, shared?, ho]

/-- A box of the certificate rule `cert?` at an operator other than tanh, sigmoid, sine and cosine
is at an operator of kind `shared`, and is the box of `shared?` at ℝ. -/
theorem shared?_of_cert? {G : IR.Graph} {P : IR.Payload ℝ}
    {c : Array (Option (FlatBox ℝ))} {o : IR.Operator} {refs : List IR.Ref} {B : FlatBox ℝ}
    (ho : ¬ BackendEnclosure o) (h : cert? G P c o refs = some B) :
    (intervalRule o).kind = .shared ∧ shared? (α := ℝ) G P c o refs = some B := by
  unfold cert? at h
  cases hk : (intervalRule o).kind with
  | shared => simp only [hk] at h; exact ⟨rfl, h⟩
  | backend => exact absurd hk ho
  | directed | unsupported => simp only [hk, readBoxes_none, reduceCtorEq] at h

/-- `cert?` gives equal boxes on tables that give the references equal boxes. -/
theorem cert?_congr {G : IR.Graph} {P : IR.Payload ℝ} {c c' : Array (Option (FlatBox ℝ))}
    {o : IR.Operator} {refs : List IR.Ref} (h : ∀ r ∈ refs, box? c r = box? c' r) :
    cert? G P c o refs = cert? G P c' o refs :=
  readBoxes_congr h

/-- A certificate has one entry per node and is the step's fixpoint at every node. -/
def CertFixpoint (G : IR.Graph) (P : IR.Payload ℝ) (seeds : Nat → Option (FlatBox ℝ))
    (cert : Array (Option (FlatBox ℝ))) : Prop :=
  cert.size = G.nodes.size ∧ ∀ id, id < G.nodes.size →
    cert[id]! = step? G P (cert? G P) seeds cert id

end

section

variable {α : Type} [Storage α] [Context α] [Op.Capabilities α]

/-- The outputs of node `id` by `IR.Node.eval` on the first `id` entries of `values`, or none
where the graph has no node `id` or its evaluation fails. -/
def evalNode? (G : IR.Graph) (P : IR.Payload α) (inputs : List (ErasedValue α))
    (values : Array (List (ErasedValue α))) (id : Nat) :
    Option (List (ErasedValue α)) :=
  G.nodes[id]? >>= fun n => (n.eval P inputs (values.extract 0 id) id).toOption

/-- A table of node outputs has one entry per node and is the fixpoint of `evalNode?` at every
node. -/
def EvalFixpoint (G : IR.Graph) (P : IR.Payload α) (inputs : List (ErasedValue α))
    (values : Array (List (ErasedValue α))) : Prop :=
  values.size = G.nodes.size ∧
    ∀ id, id < G.nodes.size → values[id]? = evalNode? G P inputs values id

/-- A table of node outputs is the fixpoint of `evalNode?` exactly when it is the outputs of a
successful run. -/
theorem evalFixpoint_iff_run {G : IR.Graph} {P : IR.Payload α}
    {inputs : List (ErasedValue α)} {values : Array (List (ErasedValue α))} :
    EvalFixpoint G P inputs values ↔ G.run P inputs = .ok values := by
  constructor
  · rintro ⟨hsize, hnode⟩
    have hprefix : ∀ k, k ≤ G.nodes.size →
        IR.runFrom (IR.Node.eval P inputs) #[] (G.nodes.toList.take k) =
          .ok (values.extract 0 k) := by
      intro k
      induction k with
      | zero => intro _; simp [IR.runFrom_nil, pure, Except.pure]
      | succ k ih =>
        intro hk
        have hlt : k < G.nodes.size := hk
        have hvk : k < values.size := hsize ▸ hlt
        have heval : G.nodes[k].eval P inputs (values.extract 0 k) (values.extract 0 k).size =
            .ok values[k] := by
          have hv := hnode k hlt
          simp only [evalNode?, Array.getElem?_eq_getElem hlt, Array.getElem?_eq_getElem hvk,
            Option.bind_eq_bind, Option.bind_some] at hv
          rw [Array.size_extract, Nat.min_eq_left (Nat.le_of_lt hvk), Nat.sub_zero]
          cases he : G.nodes[k].eval P inputs (values.extract 0 k) k with
          | error e => simp [he, Except.toOption] at hv
          | ok x =>
            simp only [he, Except.toOption, Option.some.injEq] at hv
            rw [hv]
        rw [List.take_add_one, IR.runFrom_append, ih (Nat.le_of_lt hlt), Array.getElem?_toList,
          Array.getElem?_eq_getElem hlt, Option.toList_some]
        simp only [bind, Except.bind]
        rw [IR.runFrom_singleton heval, Array.append_singleton,
          Array.extract_succ_right (Nat.succ_pos k) hvk]
    have h := hprefix G.nodes.size (Nat.le_refl _)
    rwa [List.take_of_length_le (Nat.le_of_eq Array.length_toList), ← hsize,
      Array.extract_size] at h
  · intro hrun
    have hsize := IR.Graph.run_size hrun
    refine ⟨hsize, fun id hid => ?_⟩
    obtain ⟨n, hn⟩ : ∃ n, G.nodes[id]? = some n := ⟨_, Array.getElem?_eq_getElem hid⟩
    obtain ⟨pre, outs, hpre, hagree, heval, hout⟩ := IR.Graph.run_step hrun hn
    have hext : pre = values.extract 0 id := Array.ext_getElem? fun k => by
      rw [Array.getElem?_extract, Nat.min_eq_left (by omega : id ≤ values.size), Nat.sub_zero]
      by_cases hk : k < id
      · rw [ite_eq_left hk, Nat.zero_add, hagree k hk]
      · rw [ite_eq_right hk]
        exact Array.getElem?_eq_none (by omega)
    simp only [evalNode?, hn, Option.bind_eq_bind, Option.bind_some, ← hext, heval, hout]
    rfl

end

end TorchLean.CROWN.Op
