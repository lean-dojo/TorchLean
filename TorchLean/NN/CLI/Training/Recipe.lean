/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.CLI.Parser
public import TorchLean.NN.Optimizer.Config
public import TorchLean.NN.Trainer.Scheduler
public import TorchLean.NN.Loss

/-!
# Training-recipe flags

`RecipeOptions` holds the optimizer, learning-rate schedule and label smoothing of a training
recipe as a command line gives them, so that a command states a published recipe in flags:

* `--optimizer sgd|adam|adamw` at `--lr`: SGD with `--momentum` (0 is plain SGD, which keeps no
  momentum buffer), Adam or AdamW at betas `(0.9, 0.999)` and eps `1e-8`, torch's defaults.
  `--weight-decay λ` is the coupled decay of SGD and Adam (torch's `weight_decay`, `λ p` added to
  the gradient) and the decoupled decay of AdamW; `0` is none.
* `--milestones A,B,...`: the rate divided by 10 at each of these update counts
  (`Trainer.Schedule.multiStep`, torch's `MultiStepLR`), or `--warmup-steps W --cosine`: a linear
  warm-up over `W` updates, then a half cosine from `--lr` down to `--min-lr` at the last update
  (`Trainer.Schedule.warmupCosine`). With neither, the rate is constant.
* `--label-smoothing ε` and `--smooth-others`: the targets of `Loss.smoothedTarget`, torch's
  uniform form, or with `--smooth-others` `1 - ε` at the label and `ε / (K - 1)` elsewhere.

`RecipeOptions.parse` reads them over defaults that the command gives as a `RecipeOptions`;
`optimizer` and `schedule` build what `Trainer.create` and `Session.open` take, and `target` the
smoothed class targets.
-/

@[expose] public section

namespace TorchLean.CLI.Training

/-- The optimizer families of `--optimizer`. -/
inductive RecipeOptimizer where
  | sgd
  | adam
  | adamW
deriving Repr, BEq

/-- The recipe flags of the module docstring. -/
structure RecipeOptions where
  /-- `--optimizer`. -/
  optimizer : RecipeOptimizer := .sgd
  /-- `--lr`, the base rate of the schedule. -/
  lr : Float
  /-- `--momentum` of SGD, `none` for plain SGD (the flag's `0`). -/
  momentum : Option Float := none
  /-- `--weight-decay`: coupled for SGD and Adam, decoupled for AdamW; `0` for none. -/
  weightDecay : Float := 0
  /-- `--milestones`: the update counts at which the rate is divided by 10. -/
  milestones : List Nat := []
  /-- `--warmup-steps`: the linear warm-up of the cosine schedule, in updates. -/
  warmupSteps : Nat := 0
  /-- `--cosine`: warm up, then decay along a half cosine to `minLr`. -/
  cosine : Bool := false
  /-- `--min-lr`: the rate at the end of the cosine schedule. -/
  minLr : Float := 0
  /-- `--label-smoothing`, in `[0, 1]`. -/
  labelSmoothing : Float := 0
  /-- `--smooth-others`: spread the smoothing over the other classes only. -/
  smoothOthers : Bool := false
deriving Repr

namespace RecipeOptions

/-- Parse the recipe flags over `base`, whose fields are the defaults, and return the other
arguments. A flag given without a value of the right kind is an error naming `exeName`, and so are
an unknown `--optimizer`, a milestone that is not a natural number, a label smoothing above 1, and a
flag given that the recipe would not use: `--momentum` with Adam or AdamW, `--milestones` with
`--cosine`, and `--warmup-steps` or `--min-lr` without it. A default of the command's that the
chosen recipe does not use (its momentum with Adam, its milestones with `--cosine`) is dropped.
Without `smoothing` (a command whose loss has no class targets) `--label-smoothing` and
`--smooth-others` are not read and stay among the other arguments. The Boolean flags `--cosine` and
`--smooth-others` can only switch an option on. -/
def parse (exeName : String) (base : RecipeOptions) (args : List String)
    (smoothing : Bool := true) : Except String (RecipeOptions × List String) := do
  let (optimizer?, args) ← CLI.takeFlagValue? args "optimizer"
  let optimizer ← match optimizer? with
    | none => pure base.optimizer
    | some "sgd" => pure .sgd
    | some "adam" => pure .adam
    | some "adamw" => pure .adamW
    | some other => throw s!"{exeName}: --optimizer must be sgd, adam or adamw, got {other}"
  let (lr, args) ← CLI.takePositiveFloatFlag args exeName "lr" (default := base.lr)
  let given (flag : String) := CLI.isFlagPresent args flag
  let (momentumGiven, milestonesGiven) := (given "momentum", given "milestones")
  let (warmupGiven, minLrGiven) := (given "warmup-steps", given "min-lr")
  let (momentum, args) ← CLI.takeNonnegativeFloatFlag args exeName "momentum"
    (default := base.momentum.getD 0)
  let (weightDecay, args) ← CLI.takeNonnegativeFloatFlag args exeName "weight-decay"
    (default := base.weightDecay)
  let (milestones?, args) ← CLI.takeFlagValue? args "milestones"
  let milestones ← match milestones? with
    | none => pure base.milestones
    | some text => (text.splitOn ",").mapM fun part =>
        match part.trimAscii.toString.toNat? with
        | some n => pure n
        | none => throw s!"{exeName}: --milestones takes comma-separated update counts, got {text}"
  let (warmupSteps, args) ← CLI.takeNatFlag args "warmup-steps" (default := base.warmupSteps)
  let (cosine, args) ← CLI.takeBoolFlag args "cosine"
  let (minLr, args) ← CLI.takeNonnegativeFloatFlag args exeName "min-lr" (default := base.minLr)
  let (labelSmoothing, args) ← if smoothing then
      CLI.takeNonnegativeFloatFlag args exeName "label-smoothing" (default := base.labelSmoothing)
    else pure (base.labelSmoothing, args)
  unless labelSmoothing ≤ 1 do
    throw s!"{exeName}: --label-smoothing must be in [0, 1], got {labelSmoothing}"
  let (smoothOthers, args) ← if smoothing then CLI.takeBoolFlag args "smooth-others" else
    pure (false, args)
  let cosine := base.cosine || cosine
  if optimizer != .sgd && momentumGiven then
    throw s!"{exeName}: --momentum is SGD's; Adam and AdamW take none"
  if cosine && milestonesGiven then
    throw s!"{exeName}: --cosine and --milestones are two schedules; give one"
  if !cosine && (warmupGiven || minLrGiven) then
    throw s!"{exeName}: --warmup-steps and --min-lr are the cosine schedule's; give --cosine"
  let momentum := if optimizer != .sgd || momentum == 0 then none else some momentum
  let milestones := if cosine then [] else milestones
  pure ({ optimizer, lr, momentum, weightDecay, milestones, warmupSteps, cosine, minLr
          labelSmoothing, smoothOthers := base.smoothOthers || smoothOthers }, args)

/-- The optimizer of the recipe: `optim.sgd` with the momentum and coupled decay, `optim.adam`
with the coupled decay, or `optim.adamW` with the decoupled decay, at `lr`; Adam's and AdamW's
other options are their defaults. -/
def optimizerConfig (recipe : RecipeOptions) : optim.Config :=
  let decay := if recipe.weightDecay == 0 then none else some recipe.weightDecay
  match recipe.optimizer with
  | .sgd => optim.sgd { lr := recipe.lr, momentum := recipe.momentum, weightDecay := decay }
  | .adam => optim.adam { lr := recipe.lr, coupledWeightDecay := decay }
  | .adamW => optim.adamW { lr := recipe.lr, weightDecay := recipe.weightDecay }

/-- The schedule of the recipe over a run of `steps` updates: `warmupCosine` with `--cosine`,
else `multiStep` by `0.1` at the milestones, else `none` (the constant rate `lr`). -/
def schedule (recipe : RecipeOptions) (steps : Nat) : Option Trainer.Schedule :=
  if recipe.cosine then some (.warmupCosine recipe.lr recipe.minLr recipe.warmupSteps steps)
  else if recipe.milestones.isEmpty then none
  else some (.multiStep recipe.lr recipe.milestones 0.1)

/-- The target probability of class `k` among `classes` for a sample of class `label`
(`Loss.smoothedTarget` with the recipe's smoothing and form; the one-hot entry at smoothing 0). -/
def target (recipe : RecipeOptions) (classes label k : Nat) : Float :=
  Loss.smoothedTarget classes recipe.labelSmoothing label k
    (spreadOverOthers := recipe.smoothOthers)

end RecipeOptions

end TorchLean.CLI.Training
