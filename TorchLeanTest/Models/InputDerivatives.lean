/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.Harness
public import TorchLeanTest.Harness.Exact
public import TorchLeanTest.Harness.Sequence
public import TorchLean.NN.Autograd.Differential
public import TorchLean.NN.Builder
public import TorchLean.NN.ScalarTrainer.EagerOps
public import TorchLean.NN.Session.Lifecycle
public import TorchLean.NN.Session.Optimizer

/-!
# Input derivatives recorded on a session

`autograd.Model.derivativeRef` records the input derivatives of a model as operations of an
interpreter, through the forward-mode interpreter `Dual.M`. On an eager session they are tape
nodes, device tensors on a CUDA session, and the session's reverse sweep differentiates them. These
checks run it on a session and compare it with the host transforms `autograd.Model.derivative` and
`autograd.Model.derivativeBackward`, which differentiate over nested dual scalars on the host
(`derivative_eq` proves the first over `ℝ`), on seven architectures:

- the field of a Burgers PINN, `2 → 20 → 20 → 1` with `tanh`, at six points: `u`,
  `u_t`, `u_x`, `u_xx`, the mixed `u_tx` and the third derivative `u_xxx`;
- a `3 → 16 → 16 → 1` critic with sigmoids at five points, along each input axis and mixed in the
  first two: the derivatives a gradient penalty or a Jacobian regularizer takes;
- an LSTM from a sequence of four inputs of width three to its four hidden states of width five,
  along a seeded direction in the input sequence, at first and second order;
- a `2 → 8 → 8 → 1` network with GELU (tanh form), first and mixed second derivatives;
- `|W₂ softplus(W₁ x + b₁) + b₂|` at `beta = 2` along one input axis;
- a one-dimensional convolution with kernel three followed by `tanh`, along a seeded direction in
  its input signals, at first and second order;
- a DeepONet-style operator network, a program of its parameters, three sensor values and the
  coordinates of four query points, along one coordinate with the parameters and sensors held fixed
  (`Dual.derivative` directly): the value against `autograd.Program.jvp` and the gradients of its
  pairing against `autograd.Program.hvp`, which takes the same mixed derivative in the other order.

For each derivative the session's value, and the gradients of its pairing with a seeded cotangent to
every state tensor and to the input (the session's reverse sweep over the recorded forward rules),
must match the host transforms: on CUDA the session runs in binary64 against the host in binary64,
within `10⁻¹²` relative to `1 + |reference|` (`Harness.Sequence.cudaTolerance`). SiLU's forward
tangent at `±∞` is reverse mode's NaN (`checkSiluTangent`).
-/

@[expose] public section

namespace TorchLeanTest.Models.InputDerivatives

open TorchLean
open TorchLeanTest.Harness (Check expect)
open TorchLeanTest.Harness.Model (Exact)
open TorchLeanTest.Harness.Sequence

/-- `derivativeRef model state x directions` recorded on a fresh session of `β` on `device`: its
value and the gradients of its pairing with `cotangent` to every state tensor and to `x`, by the
session's reverse sweep (`gradientsOn`). The directions are constants of the session. -/
def onSession {β : Type} [Storage β] [Context β] [TensorTransfer β] {σ τ : Shape}
    (model : nn.Sequential σ τ) (state : TensorPack β model.stateShapes) (x : Tensor β σ)
    (directions : List (Tensor β σ)) (cotangent : Tensor β τ) (device : Backend.Device) :
    IO (Tensor β τ × TensorPack β model.stateShapes × Tensor β σ) :=
  gradientsOn (fun session refs input => do
      let directions ← directions.mapM fun d => session.const d
      (autograd.Model.derivativeRef (m := SessionM β) (α := β) model refs input directions).run
        session)
    state x cotangent device

/-- The directions `ds` as the one tensor of `order` rows that the host transforms take, zero
where `ds` has fewer rows. -/
def stack {β : Type} [Storage β] [Context β] {σ : Shape} (order : Nat) (ds : List (Tensor β σ)) :
    Tensor β (Shape.dim order σ) :=
  let flat := (ds.map Tensor.toArray).foldl (· ++ ·) #[]
  Tensor.ofFlatFn fun i => flat.getD i.val 0

/-- The largest gap of `derivativeRef` on a session of `β` on `device` against the host
transforms at `β`, for the model `model` at `state` and `x` along `directions`, with the gradients
of the pairing with `cotangent`: the value, then the state gradients, then the input gradient, each
within `tolerance` relative to `1 + |reference|`. -/
def compare {β : Type} [Storage β] [Context β] [TensorTransfer β] [Exact β] {σ τ : Shape}
    (label : String) (model : nn.Sequential σ τ) (state : TensorPack β model.stateShapes)
    (x : Tensor β σ) (directions : List (Tensor β σ)) (cotangent : Tensor β τ)
    (device : Backend.Device) (tolerance : Rat) : IO Rat := do
  let order := directions.length
  let (value, stateGrads, inputGrad) ← onSession model state x directions cotangent device
  let host ← autograd.Model.derivative model state x (stack order directions)
  let (hostState, hostInput) ←
    autograd.Model.derivativeBackward model state x (stack order directions) cotangent
  let a ← assertClose s!"{label}: the derivative" (values value) (values host) tolerance
  let b ← assertPacksClose s!"{label}: the state gradient" (packValues stateGrads)
    (packValues hostState) tolerance
  let c ← assertClose s!"{label}: the input gradient" (values inputGrad) (values hostInput)
    tolerance
  pure (max a (max b c))

/-- A tensor that is one along axis `axis` of the last dimension, of width `width`, and zero
elsewhere: the input direction of that coordinate at every point of a batch. -/
def along {β : Type} [Storage β] [Context β] {s : Shape} (width axis : Nat) : Tensor β s :=
  Tensor.ofFlatFn fun i => if i.val % width == axis then 1 else 0

/-- The field of a PINN for Burgers' equation, `2 → 20 → 20 → 1` with `tanh`, on six points. -/
def burgers : nn.Sequential [6, 2] [6, 1] :=
  nn.build 0 (nn.mlp 2 1 { hiddenWidths := [20, 20], activation := .tanh } [6])

/-- A critic with sigmoids on five points of `ℝ³`. -/
def critic : nn.Sequential [5, 3] [5, 1] :=
  nn.build 1 (nn.mlp 3 1 { hiddenWidths := [16, 16], activation := .sigmoid } [5])

/-- An LSTM over four inputs of width three, with hidden states of width five. -/
def lstm : nn.Sequential [4, 3] [4, 5] := nn.Sequential.lstm 4 3 5

/-- A network with GELU (tanh form) activations on four points of `ℝ²`. -/
def geluNet : nn.Sequential [4, 2] [4, 1] :=
  nn.build 3 (nn.mlp 2 1 { hiddenWidths := [8, 8], activation := .geluTanh } [4])

/-- `|W₂ softplus₂ (W₁ x + b₁) + b₂|` on four points of `ℝ²`, the softplus at `beta = 2`, written
with registered operators. -/
def softplusNet : nn.Sequential [4, 2] [4, 1] :=
  programLayer "SoftplusAbs" [[8, 2], [8], [1, 8], [1]]
    (seededPack 0.5 2600 [[8, 2], [8], [1, 8], [1]]) fun {α} _ _ {m} _ _ ps x => do
      let .cons w₁ (.cons b₁ (.cons w₂ (.cons b₂ .nil))) := ps
      let h ← Ops.apply (m := m) (α := α) (Op.linear (lead := [4]) (inDim := 2) (outDim := 8))
        (w₁, b₁, x, ())
      let a ← Ops.apply (m := m) (α := α) (Op.softplus (s := [4, 8]) .smooth)
        (h, .data (Ops.dataConst (m := m) (α := α) (Tensor.full [] 2)), ())
      let y ← Ops.apply (m := m) (α := α) (Op.linear (lead := [4]) (inDim := 8) (outDim := 1))
        (w₂, b₂, a, ())
      Ops.apply (m := m) (α := α) (Op.abs (s := [4, 1])) (y, ())

/-- A one-dimensional convolution from three channels of eight points to four channels with kernel
three, then `tanh`, on a batch of two signals. -/
def convNet :=
  nn.Sequential.comp
    (nn.Sequential.conv [2] (inChannels := 3) ([8] : Tensor Nat [1])
      (({ kernel := fun _ => 3 } : Shape.Window 1).convolution 4) 4)
    (nn.Sequential.fromLayer (nn.Layer.activation .tanh))

/-! ## A program of several arguments -/

/-- The parameters of `operatorNet`: the branch and trunk weights and biases. -/
abbrev operatorParams : List Shape := [[8, 3], [8], [8, 2], [8]]

/-- The body of `operatorNet` in any interpreter. -/
def operatorBody {α : Type} [Storage α] [Context α] {m : Type → Type} [Monad m]
    [Ops (m := m) (α := α)] (wb : Ops.Ref (m := m) (α := α) [8, 3])
    (bb : Ops.Ref (m := m) (α := α) [8]) (wt : Ops.Ref (m := m) (α := α) [8, 2])
    (bt : Ops.Ref (m := m) (α := α) [8]) (u : Ops.Ref (m := m) (α := α) [4, 3])
    (y : Ops.Ref (m := m) (α := α) [4, 2]) : m (Ops.Ref (m := m) (α := α) [4]) := do
  let b ← Ops.apply (m := m) (α := α) (Op.linear (lead := [4]) (inDim := 3) (outDim := 8))
    (wb, bb, u, ())
  let b ← Ops.apply (m := m) (α := α) (Op.tanh (s := [4, 8])) (b, ())
  let t ← Ops.apply (m := m) (α := α) (Op.linear (lead := [4]) (inDim := 2) (outDim := 8))
    (wt, bt, y, ())
  let t ← Ops.apply (m := m) (α := α) (Op.tanh (s := [4, 8])) (t, ())
  let p ← Ops.apply (m := m) (α := α) (Op.mul (s := [4, 8])) (b, t, ())
  let total ← nn.functional.sum (m := m) (α := α) p (dims := some [⟨1, by decide⟩])
  pure (Ops.Ref.cast (m := m) (α := α) (by decide) total)

/-- A DeepONet-style operator network (Lu et al., Nature Machine Intelligence 3, 2021) at four query
points: `Σₖ tanh(W_b u + b_b)ₖ tanh(W_t y + b_t)ₖ`, a branch on three sensor values `u` and a
trunk on the coordinates `y = (x, t)` of each point, as a program of its parameters, `u` and `y`. -/
def operatorNet {α : Type} [Storage α] [Context α] :
    Program α (operatorParams ++ [[4, 3], [4, 2]]) [4] :=
  fun {m} _ _ wb bb wt bt u y => (operatorBody (m := m) (α := α) wb bb wt bt u y : m _)

/-- The pairing `⟨g, operatorNet⟩` in any interpreter. -/
def pairingBody {α : Type} [Storage α] [Context α] {m : Type → Type} [Monad m]
    [Ops (m := m) (α := α)] (g : Tensor α [4]) (wb : Ops.Ref (m := m) (α := α) [8, 3])
    (bb : Ops.Ref (m := m) (α := α) [8]) (wt : Ops.Ref (m := m) (α := α) [8, 2])
    (bt : Ops.Ref (m := m) (α := α) [8]) (u : Ops.Ref (m := m) (α := α) [4, 3])
    (y : Ops.Ref (m := m) (α := α) [4, 2]) : m (Ops.Ref (m := m) (α := α) []) := do
  let out ← operatorBody (m := m) (α := α) wb bb wt bt u y
  let c ← Ops.const (m := m) (α := α) g
  let prod ← Ops.apply (m := m) (α := α) (Op.mul (s := [4])) (out, c, ())
  nn.functional.sum (m := m) (α := α) prod

/-- The pairing `⟨g, operatorNet⟩` as a scalar program, for `autograd.Program.hvp`. -/
def operatorPairing {α : Type} [Storage α] [Context α] (g : Tensor α [4]) :
    Program α (operatorParams ++ [[4, 3], [4, 2]]) [] :=
  fun {m} _ _ wb bb wt bt u y => (pairingBody (m := m) (α := α) g wb bb wt bt u y : m _)

/-- The largest gap of `Dual.derivative` of `operatorNet` along the trunk coordinate `x` on a
session of `β` on `device`, and of the state and input gradients of its pairing with `g` by the
session's reverse sweep, against the host: the value against `autograd.Program.jvp` (the op
table's forward-mode rules) and the gradients against `autograd.Program.hvp` of the pairing along
`(0, 0, e_x)`, a reverse pass over dual scalars, the other order of the same mixed derivative. -/
def compareOperator {β : Type} [Storage β] [Context β] [TensorTransfer β] [Exact β]
    (lift : ∀ {s : Shape}, Tensor Float s → Tensor β s) (device : Backend.Device)
    (tolerance : Rat) : IO Rat := do
  let params : TensorPack β operatorParams := (seededPack 0.5 2900 operatorParams).map lift
  let u : Tensor β [4, 3] := lift (seededTensor [4, 3] 2910)
  let y : Tensor β [4, 2] := lift (seededTensor [4, 2] 2920)
  let g : Tensor β [4] := lift (seededTensor [4] 2930)
  let ex : Tensor β [4, 2] := along 2 0
  let session ← Session.create (α := β) { backend := .maintained device }
  let refs ← Pack.mapM (m := IO) (F := fun s => Tensor β s) (G := fun s => TensorRef β s)
    (fun t => session.input t (requiresGrad := true)) params
  let uRef ← session.input u (requiresGrad := true)
  let yRef ← session.input y (requiresGrad := true)
  let exRef ← session.const ex
  let direction : Pack (fun s => Option (TensorRef β s)) (operatorParams ++ [[4, 3], [4, 2]]) :=
    (Pack.fill fun _ => none).append (.cons none (.cons (some exRef) .nil))
  let v : TensorRef β [4] ← (Dual.derivative (m := SessionM β) (α := β) operatorNet
    (refs.append (.cons uRef (.cons yRef .nil))) [direction]).run session
  let value ← session.getValue v
  let grads ← session.backwardDenseAll v g
  let stateGrads ← Pack.mapM (m := IO) (F := fun s => TensorRef β s) (G := fun s => Tensor β s)
    (fun r => Session.grad grads r) refs
  let uGrad ← Session.grad grads uRef
  let yGrad ← Session.grad grads yRef
  let host ← autograd.Program.jvp (paramShapes := operatorParams) operatorNet params
    (.cons u (.cons y .nil)) (TensorPack.fill 0) (.cons (Tensor.zeros [4, 3]) (.cons ex .nil))
  let (hostState, hostInputs) ← autograd.Program.hvp (paramShapes := operatorParams)
    (operatorPairing (g.map Dual.ofPrimal)) params (.cons u (.cons y .nil)) (TensorPack.fill 0)
    (.cons (Tensor.zeros [4, 3]) (.cons ex .nil))
  let a ← assertClose "operator network: the trunk derivative" (values value) (values host)
    tolerance
  let b ← assertPacksClose "operator network: the state gradient" (packValues stateGrads)
    (packValues hostState) tolerance
  let c ← assertPacksClose "operator network: the input gradients"
    #[values uGrad, values yGrad] (packValues hostInputs) tolerance
  pure (max a (max b c))

/-- The cases of one scalar: a label, a model with its state, input and cotangent, and a list of
direction lists. Every model reads seeded weights of scale `1/2` and inputs in `[-1, 1]`. -/
def cases {β : Type} [Storage β] [Context β] [TensorTransfer β] [Exact β]
    (lift : ∀ {s : Shape}, Tensor Float s → Tensor β s) (device : Backend.Device)
    (tolerance : Rat) : IO Rat := do
  let mut worst : Rat := 0
  let t : Tensor β [6, 2] := along 2 1
  let x : Tensor β [6, 2] := along 2 0
  let burgersState := (seededPack 0.5 2100 burgers.stateShapes).map lift
  let burgersInput := lift (seededTensor [6, 2] 2110)
  let burgersCot := lift (seededTensor [6, 1] 2120)
  for (name, ds) in [("u", []), ("u_t", [t]), ("u_x", [x]), ("u_xx", [x, x]), ("u_tx", [t, x]),
      ("u_xxx", [x, x, x])] do
    let gap ← compare s!"burgers PINN {name}" burgers burgersState burgersInput ds burgersCot
      device tolerance
    worst := max worst gap
  let e (k : Nat) : Tensor β [5, 3] := along 3 k
  let criticState := (seededPack 0.5 2200 critic.stateShapes).map lift
  let criticInput := lift (seededTensor [5, 3] 2210)
  let criticCot := lift (seededTensor [5, 1] 2220)
  for (name, ds) in [("d/dx0", [e 0]), ("d/dx1", [e 1]), ("d/dx2", [e 2]),
      ("d2/dx0dx1", [e 0, e 1])] do
    let gap ← compare s!"sigmoid critic {name}" critic criticState criticInput ds criticCot
      device tolerance
    worst := max worst gap
  let lstmState := (seededPack 0.5 2300 lstm.stateShapes).map lift
  let lstmInput := lift (seededTensor [4, 3] 2310)
  let lstmDirection := lift (seededTensor [4, 3] 2320)
  let lstmCot := lift (seededTensor [4, 5] 2330)
  for (name, ds) in [("jvp", [lstmDirection]), ("second", [lstmDirection, lstmDirection])] do
    let gap ← compare s!"lstm {name}" lstm lstmState lstmInput ds lstmCot device tolerance
    worst := max worst gap
  let geluState := (seededPack 0.5 2500 geluNet.stateShapes).map lift
  let geluInput := lift (seededTensor [4, 2] 2510)
  let geluCot := lift (seededTensor [4, 1] 2520)
  for (name, ds) in [("d/dx0", [along 2 0]), ("d2/dx0dx1", [along 2 0, along 2 1])] do
    let gap ← compare s!"gelu {name}" geluNet geluState geluInput ds geluCot device tolerance
    worst := max worst gap
  let softplusState := (seededPack 0.5 2600 softplusNet.stateShapes).map lift
  let gap ← compare "softplus-abs d/dx1" softplusNet softplusState (lift (seededTensor [4, 2] 2610))
    [along 2 1] (lift (seededTensor [4, 1] 2620)) device tolerance
  worst := max worst gap
  let convState := (seededPack 0.5 2700 convNet.stateShapes).map lift
  let convInput := lift (seededTensor _ 2710)
  let convDirection := lift (seededTensor _ 2720)
  let gap ← compare "conv-tanh jvp" convNet convState convInput [convDirection, convDirection]
    (lift (seededTensor _ 2730)) device tolerance
  worst := max worst gap
  worst := max worst (← compareOperator lift device tolerance)
  pure worst

/-- SiLU in forward mode (`Dual.derivative`, whose tangent is `IR.Tangent.rule`'s) on a session of
`device` along a direction of ones: at `±∞` a NaN, the `∞ · 0` of `Activation.siluDeriv`'s formula,
which reverse mode takes as PyTorch's `silu` backward does, and at finite inputs the slope
`Activation.siluDeriv x` within `1e-15` relative. -/
def checkSiluTangent (device : Backend.Device) : IO Unit := do
  let xs : Array Float := #[1 / 0, -1 / 0, 1.5, -2, 0]
  let session ← Session.create (α := Float) { backend := .maintained device }
  let x ← session.input (Tensor.from xs : Tensor Float [5])
  let ones ← session.const (Tensor.full [5] (1 : Float))
  let silu : Program Float [[5]] [5] :=
    fun {m} _ _ x => Ops.apply (m := m) (α := Float) (.silu (s := [5])) (x, ())
  let d ← (Dual.derivative (m := SessionM Float) (α := Float) silu (.cons x .nil)
    [.cons (some ones) .nil]).run session
  let got := (← session.getValue d).toArray
  let want := xs.map Activation.siluDeriv
  unless (got.zip want).all fun (a, b) =>
      (a.isNaN && b.isNaN) || Float.abs (a - b) ≤ 1e-15 * (1 + Float.abs b) do
    throw <| IO.userError s!"forward-mode SiLU on {device.cliName}: {got}, reverse mode {want}"

/-- The checks of the module doc on `device`, in binary64 against the host in binary64. -/
def run (device : Backend.Device) : IO Unit := do
  checkSiluTangent device
  let worst ← cases (β := Float) (fun t => t) device (1 / 10 ^ 12)
  IO.println s!"  input derivatives on {device.cliName}: passed (binary64, largest gap \
    {scientific (asFloat worst)})"

end TorchLeanTest.Models.InputDerivatives
