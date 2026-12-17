/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import FloatLib.Floats.Formats.BinaryInterchange.Conversion.Text.Formatting
public import FloatLib.Floats.Formats.BinaryInterchange.Format.Catalog
public import TorchLean.Tensor.Elementwise

/-!
# Optimizer Configuration

Optimizer algorithms and hyperparameters shared by the per-tensor optimizers, the runtime
optimizers and the trainer.

Each algorithm has one options record over the scalar `α`: `SGD.Options α`, `Adagrad.Options α`,
`RMSprop.Options α`, `Adam.Options α`, `AdamW.Options α`, `Adadelta.Options α`, `Muon.Options α`
and `SOAP.Options α`. `Algorithm α` is the choice of one algorithm with its options, and
`Algorithm.map` converts its scalars. The per-tensor optimizers (`optim.TensorOptimizer.adam`), the
runtime optimizers (`optim.Optimizer.adam`, and `optim.Optimizer.ofAlgorithm` for any algorithm)
and the trainer's `optim.Config`, which seals an `Algorithm Float`, all take these records, so an
algorithm's options are written once, in one layout.

The binary64 records `SGD.Config`, …, `SOAP.Config` extend the options at `Float` with defaults
copied by hand from the PyTorch 2.8 signatures of the six `torch.optim` classes:
- SGD `momentum=0`, which is `momentum := none` here,
- Adagrad `eps=1e-10`,
- RMSprop `alpha=0.99` and `eps=1e-08`,
- Adam and AdamW `betas=(0.9, 0.999)` and `eps=1e-08`, with AdamW's `weight_decay=1e-2`,
- Adadelta `lr=1.0`, `rho=0.9` and `eps=1e-06`.

Adadelta is the one config with a default `lr`. Torch's other defaults, `1e-3` for SGD, Adam and
AdamW and `1e-2` for Adagrad and RMSprop, are left to the caller, who has to write one.
RMSprop's `alpha` is torch's 0.99, where Hinton's lecture 6e slide uses 0.9. The Muon and SOAP
configs, which have no PyTorch 2.8 class, take the defaults of their reference implementations
(Jordan et al., 2024; Vyas et al., 2024), learning rates included.
-/

@[expose] public section

namespace TorchLean
namespace optim

/-! ## Options over a scalar -/

/--
SGD's options: plain SGD at `momentum := none`, and heavy-ball momentum with coefficient `μ` at
`momentum := some μ`, which keeps a momentum buffer. `some 0` is not `none`: its state has the
buffer, and its first buffer `0 * 0 + g` turns a `-0` gradient entry into `+0`
(`optim.MomentumSGD.init`). `weightDecay := some λ` adds `p * λ` to the gradient of every
parameter `p` before the step, torch's coupled `weight_decay`; `none` adds nothing.
-/
structure SGD.Options (α : Type) where
  /-- Learning rate. -/
  lr : α
  /-- Momentum coefficient, `none` for plain SGD. -/
  momentum : Option α := none
  /-- Coupled weight decay (torch's `weight_decay`), `none` for none. -/
  weightDecay : Option α := none
deriving Repr

/-- AdaGrad's options. -/
structure Adagrad.Options (α : Type) where
  /-- Learning rate. -/
  lr : α
  /-- Numerical stabilizer. -/
  eps : α
deriving Repr

/-- RMSProp's options. -/
structure RMSprop.Options (α : Type) where
  /-- Learning rate. -/
  lr : α
  /-- Decay coefficient for the running average of squared gradients. -/
  alpha : α
  /-- Numerical stabilizer. -/
  eps : α
deriving Repr

/-- Adam's options. `coupledWeightDecay := some λ` adds `p * λ` to the gradient of every parameter
`p` before the step, torch's `Adam(weight_decay=λ)`; AdamW's decoupled decay is its own field. -/
structure Adam.Options (α : Type) where
  /-- Learning rate. -/
  lr : α
  /-- Coefficients of the running averages of the gradient and of its square (torch `betas`). -/
  betas : α × α
  /-- Numerical stabilizer. -/
  eps : α
  /-- Coupled weight decay (torch `Adam`'s `weight_decay`), `none` for none. -/
  coupledWeightDecay : Option α := none
deriving Repr

/-- AdamW's options: Adam's, and the decoupled weight decay. -/
structure AdamW.Options (α : Type) extends toAdam : Adam.Options α where
  /-- Decoupled weight decay. -/
  weightDecay : α
deriving Repr

/-- Adadelta's options. -/
structure Adadelta.Options (α : Type) where
  /-- Learning rate. -/
  lr : α
  /-- Decay coefficient for gradient/update accumulators. -/
  rho : α
  /-- Numerical stabilizer. -/
  eps : α
deriving Repr

/-- Muon's options (Jordan et al., 2024). `nsSteps` is the iteration count of the default
Newton–Schulz backend (`optim.TensorOptimizer.muon`); a caller's backend ignores it. -/
structure Muon.Options (α : Type) where
  /-- Learning rate. -/
  lr : α
  /-- Momentum coefficient. -/
  momentum : α
  /-- Use Nesterov momentum for the direction. -/
  nesterov : Bool := true
  /-- Newton–Schulz iterations that orthogonalize a matrix update. -/
  nsSteps : Nat := 5
deriving Repr

/-- SOAP's options (Vyas et al., 2024). -/
structure SOAP.Options (α : Type) where
  /-- Learning rate. -/
  lr : α
  /-- Coefficients of the running averages of the gradient and of its square (the reference's
  `betas`). -/
  betas : α × α
  /-- Numerical stabilizer. -/
  eps : α
  /-- Decoupled weight decay. -/
  weightDecay : α
  /-- Decay of Shampoo's statistics; `none` uses `betas.2`, as the reference does. -/
  shampooBeta? : Option α := none
  /-- Steps between refreshes of the eigenbases. -/
  preconditionFrequency : Nat := 10
deriving Repr

/-- The options with every scalar converted by `cast`. -/
def SGD.Options.map {α β : Type} (cast : α → β) (options : SGD.Options α) : SGD.Options β :=
  { lr := cast options.lr, momentum := options.momentum.map cast
    weightDecay := options.weightDecay.map cast }

/-- The options with every scalar converted by `cast`. -/
def Adagrad.Options.map {α β : Type} (cast : α → β) (options : Adagrad.Options α) :
    Adagrad.Options β :=
  { lr := cast options.lr, eps := cast options.eps }

/-- The options with every scalar converted by `cast`. -/
def RMSprop.Options.map {α β : Type} (cast : α → β) (options : RMSprop.Options α) :
    RMSprop.Options β :=
  { lr := cast options.lr, alpha := cast options.alpha, eps := cast options.eps }

/-- The options with every scalar converted by `cast`. -/
def Adam.Options.map {α β : Type} (cast : α → β) (options : Adam.Options α) : Adam.Options β :=
  { lr := cast options.lr, betas := (cast options.betas.1, cast options.betas.2)
    eps := cast options.eps, coupledWeightDecay := options.coupledWeightDecay.map cast }

/-- The options with every scalar converted by `cast`. -/
def AdamW.Options.map {α β : Type} (cast : α → β) (options : AdamW.Options α) :
    AdamW.Options β :=
  { toAdam := options.toAdam.map cast, weightDecay := cast options.weightDecay }

/-- The options with every scalar converted by `cast`. -/
def Adadelta.Options.map {α β : Type} (cast : α → β) (options : Adadelta.Options α) :
    Adadelta.Options β :=
  { lr := cast options.lr, rho := cast options.rho, eps := cast options.eps }

/-- The options with every scalar converted by `cast`. -/
def Muon.Options.map {α β : Type} (cast : α → β) (options : Muon.Options α) : Muon.Options β :=
  { lr := cast options.lr, momentum := cast options.momentum, nesterov := options.nesterov
    nsSteps := options.nsSteps }

/-- The options with every scalar converted by `cast`. -/
def SOAP.Options.map {α β : Type} (cast : α → β) (options : SOAP.Options α) : SOAP.Options β :=
  { lr := cast options.lr, betas := (cast options.betas.1, cast options.betas.2)
    eps := cast options.eps, weightDecay := cast options.weightDecay
    shampooBeta? := options.shampooBeta?.map cast
    preconditionFrequency := options.preconditionFrequency }

/--
An optimizer algorithm with its options over the scalar `α`. `optim.Config` seals one at binary64,
`Algorithm.map` converts its scalars, and `optim.Optimizer.ofAlgorithm` builds its runtime
optimizer.
-/
inductive Algorithm (α : Type) where
  | sgd (options : SGD.Options α)
  | adagrad (options : Adagrad.Options α)
  | rmsprop (options : RMSprop.Options α)
  | adam (options : Adam.Options α)
  | adamW (options : AdamW.Options α)
  | adadelta (options : Adadelta.Options α)
  | muon (options : Muon.Options α)
  | soap (options : SOAP.Options α)
deriving Repr

namespace Algorithm

/-- The algorithm with every scalar of its options converted by `cast`. -/
def map {α β : Type} (cast : α → β) : Algorithm α → Algorithm β
  | .sgd options => .sgd (options.map cast)
  | .adagrad options => .adagrad (options.map cast)
  | .rmsprop options => .rmsprop (options.map cast)
  | .adam options => .adam (options.map cast)
  | .adamW options => .adamW (options.map cast)
  | .adadelta options => .adadelta (options.map cast)
  | .muon options => .muon (options.map cast)
  | .soap options => .soap (options.map cast)

/-- The base learning rate of the algorithm's options. -/
def lr {α : Type} : Algorithm α → α
  | .sgd options => options.lr
  | .adagrad options => options.lr
  | .rmsprop options => options.lr
  | .adam options => options.lr
  | .adamW options => options.lr
  | .adadelta options => options.lr
  | .muon options => options.lr
  | .soap options => options.lr

end Algorithm

/-! ## Binary64 records with defaults -/

/-- SGD at binary64, written `optim.sgd { lr := 0.01 }`. -/
structure SGD.Config extends SGD.Options Float
deriving Repr

/-- AdaGrad at binary64, with torch's stabilizer. -/
structure Adagrad.Config extends Adagrad.Options Float where
  eps := 1e-10
deriving Repr

/-- RMSProp at binary64, with torch's defaults. -/
structure RMSprop.Config extends RMSprop.Options Float where
  alpha := 0.99
  eps := 1e-8
deriving Repr

/-- Adam at binary64, with torch's defaults. -/
structure Adam.Config extends Adam.Options Float where
  betas := (0.9, 0.999)
  eps := 1e-8
deriving Repr

/-- AdamW at binary64, with torch's defaults. -/
structure AdamW.Config extends AdamW.Options Float where
  betas := (0.9, 0.999)
  eps := 1e-8
  weightDecay := 0.01
deriving Repr

/-- Adadelta at binary64, with torch's defaults. -/
structure Adadelta.Config extends Adadelta.Options Float where
  lr := 1.0
  rho := 0.9
  eps := 1e-6
deriving Repr

/-- Muon at binary64, with the reference defaults (Jordan et al., 2024). -/
structure Muon.Config extends Muon.Options Float where
  lr := 0.02
  momentum := 0.95
deriving Repr

/-- SOAP at binary64, with the reference defaults (Vyas et al., 2024). -/
structure SOAP.Config extends SOAP.Options Float where
  lr := 3e-3
  betas := (0.95, 0.95)
  eps := 1e-8
  weightDecay := 0.01
deriving Repr

/--
An optimizer configuration accepted by the trainer and manual-module APIs: an algorithm with its
binary64 options.

Construct values with `optim.sgd`, `optim.adam`, and the other record-based helpers. The
constructor and the field are private, and `Config.create` and `Config.toView` convert to
and from the `Algorithm Float`.
-/
structure Config where
  private mk ::
  private representation : Algorithm Float

namespace Config

/-- Build the sealed public optimizer value at the API boundary. -/
@[no_expose] def create (representation : Algorithm Float) : Config :=
  ⟨representation⟩

/-- Reveal an optimizer only at the runtime-lowering boundary. -/
@[no_expose] def toView (optimizer : Config) : Algorithm Float :=
  match optimizer with
  | ⟨representation⟩ => representation

/-- Revealing a freshly sealed optimizer returns its representation. -/
@[simp] theorem toView_create (representation : Algorithm Float) : toView (create representation) =
    representation := by
  rfl

/-- Sealing the representation of an optimizer reconstructs that optimizer. -/
@[simp] theorem create_toView (optimizer : Config) :
    create (toView optimizer) = optimizer := by
  cases optimizer
  rfl

/--
Render a hyperparameter as a Lean expression that reproduces the bits of every finite binary64
value.

FloatLib rounds the exact value to seventeen significant decimal digits, and the text is kept when
Lean's scientific-literal decoder and `OfScientific Float` read it back to the same bits. Otherwise
a `Float.ofBits` expression carries the original finite value. Negative zero and nonfinite values
always use `Float.ofBits`, and NaNs follow Lean's canonicalization.
-/
def formatScalar (value : Float) : String :=
  let bits := value.toBits
  let exact := s!"(Float.ofBits {bits.toNat})"
  if !value.isFinite || bits == 0x8000000000000000 then
    exact
  else
    let model :=
      FloatLib.Floats.Formats.BinaryInterchange.Model.ofNatBits (fmt := .binary64) bits.toNat
    let text := model.format (style := .scientific 16)
    let negative := text.startsWith "-"
    let magnitude := if negative then (text.drop 1).toString else text
    match Lean.Syntax.decodeScientificLitVal? magnitude with
    | some (mantissa, sign, exponent) =>
        let parsed : Float := OfScientific.ofScientific mantissa sign exponent
        let parsed := if negative then -parsed else parsed
        if parsed.toBits == bits then text else exact
    | none => exact

end Config

/--
SGD optimizer config, optionally with momentum.

Example:
```lean
-- `torch.optim.SGD(params, lr=0.01)`, then the same with heavy-ball momentum.
def plain : optim.Config := optim.sgd { lr := 0.01 }

def withMomentum : optim.Config :=
  optim.sgd { lr := 0.01, momentum := some 0.9 }

-- `torch.optim.SGD(params, lr=0.1, momentum=0.9, weight_decay=5e-4)`.
def withDecay : optim.Config :=
  optim.sgd { lr := 0.1, momentum := some 0.9, weightDecay := some 5e-4 }
```
-/
def sgd (config : SGD.Config) : Config :=
  Config.create (.sgd config.toOptions)

/-- AdaGrad optimizer config, written `optim.adagrad { lr := 0.05 }`. -/
def adagrad (config : Adagrad.Config) : Config :=
  Config.create (.adagrad config.toOptions)

/-- RMSProp optimizer config, written `optim.rmsprop { lr := 1e-3 }`. -/
def rmsprop (config : RMSprop.Config) : Config :=
  Config.create (.rmsprop config.toOptions)

/--
Adam optimizer config, written `optim.adam { lr := 1e-3 }`.

Example:
```lean
-- `torch.optim.Adam(params, lr=1e-3)`: same default moments, same stabilizer
-- (Kingma and Ba, "Adam: A Method for Stochastic Optimization", ICLR 2015).
def optimizer : optim.Config := optim.adam { lr := 1e-3 }

-- `torch.optim.Adam(params, lr=5e-3, weight_decay=5e-4)`: the decay joins the gradient.
def coupled : optim.Config := optim.adam { lr := 5e-3, coupledWeightDecay := some 5e-4 }
```
-/
def adam (config : Adam.Config) : Config :=
  Config.create (.adam config.toOptions)

/--
AdamW optimizer config, written `optim.adamW { lr := 1e-3 }`.

Example:
```lean
-- Decoupled weight decay, so the penalty does not travel through the adaptive moments
-- (Loshchilov and Hutter, "Decoupled Weight Decay Regularization", ICLR 2019).
def optimizer : optim.Config :=
  optim.adamW { lr := 1e-3, weightDecay := 0.01 }
```
-/
def adamW (config : AdamW.Config) : Config :=
  Config.create (.adamW config.toOptions)

/-- AdaDelta optimizer config, written `optim.adadelta {}`. -/
def adadelta (config : Adadelta.Config) : Config :=
  Config.create (.adadelta config.toOptions)

/--
Muon optimizer config, written `optim.muon {}`: momentum, and for each matrix parameter the update
orthogonalized by Newton–Schulz iterations and scaled by `√(max 1 (rows / columns))`
(`optim.Muon.update` with `optim.Muon.NewtonSchulz.orthogonalizer`). Other parameters take the
momentum direction.
-/
def muon (config : Muon.Config) : Config :=
  Config.create (.muon config.toOptions)

/--
SOAP optimizer config, written `optim.soap {}`: Adam in the eigenbasis of Shampoo's preconditioner
for each matrix parameter, with the basis refreshed every `preconditionFrequency` steps, and Adam
for the other parameters (`TorchLean.optim.SOAP.update`).
-/
def soap (config : SOAP.Config) : Config :=
  Config.create (.soap config.toOptions)

namespace Config

/-- Render an optimizer in the record-based syntax that constructs it, with every field written
out. Every field goes through `formatScalar`, so finite fields keep their binary64 bits,
coefficients close to one and subnormal stabilizers included. Negative zero and nonfinite fields
become `Float.ofBits` expressions, and NaNs follow Lean's canonicalization. -/
def describe (optimizer : Config) : String :=
  let render := formatScalar
  -- An argument of `some` needs parentheses around a negative literal.
  let renderOption : Option Float → String
    | none => "none"
    | some value =>
      let text := render value
      if text.startsWith "-" then s!"some ({text})" else s!"some {text}"
  let renderBetas (betas : Float × Float) : String := s!"({render betas.1}, {render betas.2})"
  match toView optimizer with
  | .sgd o =>
      let decay := match o.weightDecay with
        | none => ""
        | some _ => s!", weightDecay := {renderOption o.weightDecay}"
      s!"optim.sgd \{ lr := {render o.lr}, momentum := {renderOption o.momentum}{decay} }"
  | .adagrad o =>
      s!"optim.adagrad \{ lr := {render o.lr}, eps := {render o.eps} }"
  | .rmsprop o =>
      s!"optim.rmsprop \{ lr := {render o.lr}, alpha := {render o.alpha}, eps := {render o.eps} }"
  | .adam o =>
      let decay := match o.coupledWeightDecay with
        | none => ""
        | some _ => s!", coupledWeightDecay := {renderOption o.coupledWeightDecay}"
      s!"optim.adam \{ lr := {render o.lr}, betas := {renderBetas o.betas}, "
        ++ s!"eps := {render o.eps}{decay} }"
  | .adamW o =>
      s!"optim.adamW \{ lr := {render o.lr}, weightDecay := {render o.weightDecay}, "
        ++ s!"betas := {renderBetas o.betas}, eps := {render o.eps} }"
  | .adadelta o =>
      s!"optim.adadelta \{ lr := {render o.lr}, rho := {render o.rho}, eps := {render o.eps} }"
  | .muon o =>
      s!"optim.muon \{ lr := {render o.lr}, momentum := {render o.momentum}, "
        ++ s!"nesterov := {o.nesterov}, nsSteps := {o.nsSteps} }"
  | .soap o =>
      s!"optim.soap \{ lr := {render o.lr}, betas := {renderBetas o.betas}, "
        ++ s!"eps := {render o.eps}, weightDecay := {render o.weightDecay}, "
        ++ s!"shampooBeta? := {renderOption o.shampooBeta?}, "
        ++ s!"preconditionFrequency := {o.preconditionFrequency} }"

instance : ToString Config where
  toString := describe

instance : Repr Config where
  reprPrec optimizer _ := Std.Format.text optimizer.describe

/-- Return the base learning rate encoded in an optimizer configuration. -/
def lr (optimizer : Config) : Float :=
  (toView optimizer).lr

/--
Reject a coefficient that is not a finite number in `[0, 1)`.

At `1.0` the coefficient stops decaying, with a different effect in each optimizer. The momentum
buffer sums every past gradient, and RMSProp's squared average stays at its initial zero, so its
step is `lr * g / eps`. Adadelta's two averages stay at zero and its step reduces to `lr * g`.
Adam's and AdamW's moments stay at zero while the bias correction `1 - beta^t` is zero, so the
corrected moments divide `0` by `0`.
-/
def requireUnitInterval (name : String) (value : Float) : Except String Unit := do
  unless value.isFinite && 0.0 <= value && value < 1.0 do
    throw s!"optimizer: {name} must be finite and satisfy 0 <= {name} < 1"

/--
Check the numerical domain of an optimizer configuration before any optimizer state is allocated.

The checks require finite hyperparameters, nonnegative rates and weight decay, positive
stabilizers, and averaging coefficients in `[0, 1)`. They are shared by the trainer, manual-module,
and reinforcement-learning entry points. They do not bound parameters or gradients, so valid
hyperparameters alone do not guarantee finite updates.

Torch 2.8 checks less: its constructors accept SGD `momentum=1.5`, RMSprop `alpha=1.0`, Adadelta
`rho=1.0`, an infinite `lr` and `eps=0`, and all of these fail here. We want positive stabilizers
because at `eps = 0` a zero gradient entry gives `0 / 0` on the first step of AdaGrad, RMSProp,
Adam, AdamW and Adadelta.
-/
def validate (optimizer : Config) : Except String Unit :=
  match toView optimizer with
  | .sgd o => do
      Context.requireWithin "optimizer: learning rate" (some 0) none o.lr
      if let some momentum := o.momentum then requireUnitInterval "momentum" momentum
      if let some decay := o.weightDecay then
        Context.requireWithin "optimizer: weight decay" (some 0) none decay
  | .adagrad o => do
      Context.requireWithin "optimizer: learning rate" (some 0) none o.lr
      Context.requireWithin "optimizer: eps" (some 0) none o.eps (closed := false)
  | .rmsprop o => do
      Context.requireWithin "optimizer: learning rate" (some 0) none o.lr
      requireUnitInterval "alpha" o.alpha
      Context.requireWithin "optimizer: eps" (some 0) none o.eps (closed := false)
  | .adam o => do
      Context.requireWithin "optimizer: learning rate" (some 0) none o.lr
      requireUnitInterval "betas.1" o.betas.1
      requireUnitInterval "betas.2" o.betas.2
      Context.requireWithin "optimizer: eps" (some 0) none o.eps (closed := false)
      if let some decay := o.coupledWeightDecay then
        Context.requireWithin "optimizer: weight decay" (some 0) none decay
  | .adamW o => do
      Context.requireWithin "optimizer: learning rate" (some 0) none o.lr
      Context.requireWithin "optimizer: weight decay" (some 0) none o.weightDecay
      requireUnitInterval "betas.1" o.betas.1
      requireUnitInterval "betas.2" o.betas.2
      Context.requireWithin "optimizer: eps" (some 0) none o.eps (closed := false)
  | .adadelta o => do
      Context.requireWithin "optimizer: learning rate" (some 0) none o.lr
      requireUnitInterval "rho" o.rho
      Context.requireWithin "optimizer: eps" (some 0) none o.eps (closed := false)
  | .muon o => do
      Context.requireWithin "optimizer: learning rate" (some 0) none o.lr
      requireUnitInterval "momentum" o.momentum
      unless 0 < o.nsSteps do
        throw "optimizer: Muon needs at least one Newton–Schulz step"
  | .soap o => do
      Context.requireWithin "optimizer: learning rate" (some 0) none o.lr
      requireUnitInterval "betas.1" o.betas.1
      requireUnitInterval "betas.2" o.betas.2
      Context.requireWithin "optimizer: eps" (some 0) none o.eps (closed := false)
      Context.requireWithin "optimizer: weight decay" (some 0) none o.weightDecay
      if let some shampooBeta := o.shampooBeta? then requireUnitInterval "shampooBeta" shampooBeta
      unless 0 < o.preconditionFrequency do
        throw "optimizer: SOAP needs a positive refresh frequency"

end Config
end optim
end TorchLean
