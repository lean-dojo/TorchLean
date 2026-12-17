/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Reduce
public import TorchLean.Tensor.FromFloat
public import TorchLean.Tensor.Op.Capability

/-!
# L-BFGS

The limited-memory BFGS method (Nocedal, "Updating quasi-Newton matrices with limited storage",
Math. Comp. 35, 1980; Liu and Nocedal, Math. Prog. 45, 1989) as `torch.optim.LBFGS` runs it:
`optim.LBFGS.step` is one call of torch's `step(closure)`, with the same options, defaults, history,
two-loop recursion, first step length, stopping tests and, with `lineSearch? := some _`, the same
strong Wolfe line search with cubic interpolation (torch's `_strong_wolfe` and
`_cubic_interpolate`, ported from `lswolfe.lua` and `polyinterp.lua` of Torch7's optim). We read
the code of PyTorch 2.13's `torch/optim/lbfgs.py` line by line and wrote each operation in its
order.

L-BFGS evaluates its objective several times in one step, so a step takes the objective as a
closure (`optim.LBFGS.Objective`): an action that returns the loss and the gradient at the current
parameters, and the reading and writing of the parameters. The parameters are one flat vector of
a carrier `V`, as torch concatenates every parameter into one, and `optim.LBFGS.Space` gives the
operations a step needs on it: the entrywise ones and the reductions, the dot product and the
largest and summed magnitudes, which return a scalar to the step. `Space.tensor` is the host
carrier, a tensor of any shape; `nn.ObjectiveModule.lbfgs` runs the step on every model, with the
host carrier on the CPU and device buffers on CUDA (`TorchLean.NN.Module.LBFGS`). The step reads
only those reductions back, the values torch's step reads into Python as well.

The step is written for any scalar `α` with `Context α`, and every scalar of the algorithm is in
`α`. The iterates are torch's in binary64 up to these differences, which can change the last bits:

* the order of a reduction is the carrier's (`Space.tensor` takes a `ReduceOrder`, by default the
  left fold), while torch's CPU dot product is MKL's `ddot` and its sum ATen's vectorized sum;
* `Space.axpy` is the fused multiply-add of ATen's `add_(other, alpha=c)` on the CPU and on CUDA
  where `α` has an `FMA` (`Float`, `Float32`, the configured formats) and a product and a sum
  elsewhere;
* torch reads the loss into a Python float, binary64 at every parameter dtype, and computes the line
  search's scalars from it in binary64, where the step here keeps them in `α`.

Where torch fails, the step does something defined: with `maxEval` below the evaluations a step has
made, the line search makes its first evaluation and returns the better of the start and that
point (torch's `max_ls` is then negative and the search refers to a bracket it never made), and a
one-point bracket with a NaN loss returns that point.
-/

@[expose] public section

namespace TorchLean
namespace optim

open FloatLib.Numerics (MathFunctions)

/-! ## Options -/

/-- The constants of the strong Wolfe line search. -/
structure LBFGS.StrongWolfe (α : Type) where
  /-- Sufficient decrease: a step `t` is accepted only with `f(t) ≤ f(0) + c1 t f'(0)`. -/
  c1 : α
  /-- Curvature: a step is accepted only with `|f'(t)| ≤ -c2 f'(0)`. -/
  c2 : α
  /-- The zoom phase stops once the bracket's width times the largest magnitude of the
  direction is below this value. -/
  toleranceChange : α
deriving Repr

/-- The constants of torch's `_strong_wolfe`, which `torch.optim.LBFGS` takes at their defaults:
`c1 = 1e-4`, `c2 = 0.9` and `tolerance_change = 1e-9` (not the optimizer's own
`tolerance_change`). -/
def LBFGS.StrongWolfe.torch : LBFGS.StrongWolfe Float :=
  { c1 := 1e-4, c2 := 0.9, toleranceChange := 1e-9 }

/-- The constants with every scalar converted by `cast`. -/
def LBFGS.StrongWolfe.map {α β : Type} (cast : α → β) (wolfe : LBFGS.StrongWolfe α) :
    LBFGS.StrongWolfe β :=
  { c1 := cast wolfe.c1, c2 := cast wolfe.c2, toleranceChange := cast wolfe.toleranceChange }

/-- L-BFGS's options, the arguments of `torch.optim.LBFGS`. -/
structure LBFGS.Options (α : Type) where
  /-- Learning rate: the step length the line search starts from (torch `lr`). -/
  lr : α
  /-- Iterations in one step (torch `max_iter`). -/
  maxIter : ℕ
  /-- Objective evaluations in one step, `none` for `maxIter * 5 / 4` (torch `max_eval`). -/
  maxEval? : Option ℕ := none
  /-- A step stops when the largest gradient magnitude is at most this (torch `tolerance_grad`). -/
  toleranceGrad : α
  /-- A step stops when the loss, or the largest entry of the parameter change, changes by less
  (torch `tolerance_change`). -/
  toleranceChange : α
  /-- Curvature pairs kept (torch `history_size`), at least one. -/
  historySize : ℕ
  /-- The strong Wolfe line search with its constants (torch `line_search_fn="strong_wolfe"`), or
  `none` for steps of the fixed length `lr` (torch `line_search_fn=None`). -/
  lineSearch? : Option (LBFGS.StrongWolfe α) := none
deriving Repr

/-- The evaluation budget of one step: `maxEval?`, or `maxIter * 5 / 4` rounded down, torch's
`max_iter * 5 // 4`. -/
def LBFGS.Options.maxEval {α : Type} (options : LBFGS.Options α) : ℕ :=
  options.maxEval?.getD (options.maxIter * 5 / 4)

/-- The options with every scalar converted by `cast`. -/
def LBFGS.Options.map {α β : Type} (cast : α → β) (options : LBFGS.Options α) :
    LBFGS.Options β :=
  { lr := cast options.lr, maxIter := options.maxIter, maxEval? := options.maxEval?
    toleranceGrad := cast options.toleranceGrad, toleranceChange := cast options.toleranceChange
    historySize := options.historySize, lineSearch? := options.lineSearch?.map (·.map cast) }

/-- L-BFGS at binary64 with the defaults of `torch.optim.LBFGS`: `lr = 1`, `max_iter = 20`,
`max_eval = max_iter * 5 // 4`, `tolerance_grad = 1e-7`, `tolerance_change = 1e-9`,
`history_size = 100` and no line search. Torch's strong Wolfe line search is
`lineSearch? := some .torch`. -/
structure LBFGS.Config extends LBFGS.Options Float where
  lr := 1
  maxIter := 20
  toleranceGrad := 1e-7
  toleranceChange := 1e-9
  historySize := 100
deriving Repr

/-- Check a configuration: a finite nonnegative learning rate, finite tolerances, a history of at
least one pair, and line-search constants with `0 < c1 < c2 < 1` and a finite tolerance. Torch
checks only the learning rate, and its step fails with `history_size = 0` once it stores a pair. -/
def LBFGS.Config.validate (config : LBFGS.Config) : Except String Unit := do
  Context.requireWithin "L-BFGS: learning rate" (some 0) none config.lr
  Context.requireWithin "L-BFGS: toleranceGrad" none none config.toleranceGrad
  Context.requireWithin "L-BFGS: toleranceChange" none none config.toleranceChange
  unless 0 < config.historySize do
    throw "L-BFGS: historySize must be at least 1"
  if let some wolfe := config.lineSearch? then
    Context.requireWithin "L-BFGS: c1" (some 0) (some 1) wolfe.c1 (closed := false)
    Context.requireWithin "L-BFGS: c2" (some wolfe.c1) (some 1) wolfe.c2 (closed := false)
    Context.requireWithin "L-BFGS: line search toleranceChange" none none wolfe.toleranceChange

/-- `validate`, then `validate` again after rounding every scalar into `α`
(`FromFloat.roundForValidation`), as `optim.Config.validateFor` checks the other optimizers. -/
def LBFGS.Config.validateFor {α : Type} [FromFloat α] (config : LBFGS.Config)
    (scalarName : String := "the runtime scalar") : Except String Unit := do
  config.validate
  let converted : LBFGS.Config :=
    { toOptions := config.toOptions.map (FromFloat.roundForValidation (α := α)) }
  match converted.validate with
  | .ok () => pure ()
  | .error message => throw s!"{message} after conversion to {scalarName}"

/-! ## The carrier of the flat parameters -/

/--
The operations of an L-BFGS step on a carrier `V` of flat parameter vectors over the scalar `α`.
The entrywise operations are pure; the reductions return a scalar to the step, so on a device each
is a read of one value.
-/
structure LBFGS.Space (α V : Type) where
  /-- `-x`. -/
  neg : V → V
  /-- `x - y`. -/
  sub : V → V → V
  /-- `x * c`. -/
  scale : V → α → V
  /-- `x + c * y`, ATen's `x.add_(y, alpha=c)`. -/
  axpy : V → V → α → V
  /-- `Σᵢ xᵢ yᵢ`. -/
  dot : V → V → IO α
  /-- `maxᵢ |xᵢ|`, a NaN when an entry is a NaN, as torch's `x.abs().max()`. -/
  maxAbs : V → IO α
  /-- `Σᵢ |xᵢ|`. -/
  sumAbs : V → IO α

/--
The host carrier: tensors of the shape `s`. The dot product is `Tensor.dot` and the summed
magnitude `Tensor.sum` of the magnitudes, both in the order `order`, and the largest magnitude is
`Tensor.maxAbs`. `axpy` rounds `y c + x` once where `α` has an `FMA`, as ATen's CPU `add_` with
`alpha` does, and computes `x + y * c` otherwise. The instance argument `fma` has to be found where
`α` is known: in code generic over `α` it is the absent one.
-/
def LBFGS.Space.tensor {α : Type} [Storage α] [Context α] [fma : Op.Capability FMA α]
    (s : Shape) (order : Tensor.ReduceOrder := .leftFold) : LBFGS.Space α (Tensor α s) where
  neg := Tensor.neg
  sub := (· - ·)
  scale := Tensor.scale
  axpy x y c := match fma.get? with
    | some fused => Tensor.zipWith (fun a b => fused.fma b c a) x y
    | none => x + Tensor.scale y c
  dot x y := pure (Tensor.dot x y order)
  maxAbs x := pure (Tensor.maxAbs x)
  sumAbs x := pure (Tensor.sum (Tensor.abs x) order)

/-! ## State and objective -/

/-- What L-BFGS keeps from one step to the next: torch's per-optimizer `state`. -/
structure LBFGS.State (α V : Type) where
  /-- Objective evaluations of all steps (torch `func_evals`). -/
  evaluations : ℕ := 0
  /-- Iterations of all steps (torch `n_iter`). -/
  iterations : ℕ := 0
  /-- The last search direction (torch `d`). -/
  direction? : Option V := none
  /-- The last step length (torch `t`). -/
  stepSize : α
  /-- The gradient differences `y` of the kept pairs, oldest first (torch `old_dirs`). -/
  differences : Array V := #[]
  /-- The parameter changes `s` of the kept pairs, oldest first (torch `old_stps`). -/
  steps : Array V := #[]
  /-- `1 / (y · s)` of the kept pairs, oldest first (torch `ro`). -/
  inverseCurvatures : Array α := #[]
  /-- The scale `(y · s) / (y · y)` of the initial inverse Hessian, from the latest pair
  (torch `H_diag`). -/
  hessianScale : α
  /-- The gradient at the start of the last iteration (torch `prev_flat_grad`). -/
  previousGradient? : Option V := none
  /-- The loss at the start of the last iteration (torch `prev_loss`). -/
  previousLoss? : Option α := none

/-- The state before the first step: no history, step length `0` and Hessian scale `1`. -/
def LBFGS.State.init {α V : Type} [Zero α] [One α] : LBFGS.State α V :=
  { stepSize := 0, hessianScale := 1 }

/--
The objective of an L-BFGS step over flat parameters in `V`: torch's closure and parameter access.
`evaluate` returns the loss and its gradient at the current parameters and changes nothing else
that a later evaluation reads; `parameters` reads the current parameters and `setParameters`
replaces them.
-/
structure LBFGS.Objective (α V : Type) where
  /-- The current parameters. -/
  parameters : IO V
  /-- Make the given vector the parameters. -/
  setParameters : V → IO Unit
  /-- The loss and its gradient at the current parameters. -/
  evaluate : IO (α × V)

namespace LBFGS

variable {α V : Type} [Context α]

/-- `x ≤ y` in IEEE 754: false when either is a NaN. -/
def lessEq (x y : α) : Bool := Context.isGreater y x || x == y

/-- Python's `max(x, y)`: `y` when `y > x`, else `x`. -/
def pyMax (x y : α) : α := if Context.isGreater y x then y else x

/-- Python's `min(x, y)`: `y` when `y < x`, else `x`. -/
def pyMin (x y : α) : α := if Context.isGreater x y then y else x

/--
Torch's `_cubic_interpolate`: the minimizer of the cubic through `(x1, f1)` and `(x2, f2)` with the
slopes `g1` and `g2`, clamped to `bounds?` (by default the interval between `x1` and `x2`), or the
middle of the bounds when the cubic has no real minimizer. Each operation is torch's, in its order.
-/
def cubicInterpolate (x1 f1 g1 x2 f2 g2 : α) (bounds? : Option (α × α) := none) : α :=
  let (lower, upper) := bounds?.getD (if lessEq x1 x2 then (x1, x2) else (x2, x1))
  let three : α := 3
  let two : α := 2
  let d1 := g1 + g2 - three * (f1 - f2) / (x1 - x2)
  let d2Square := d1 * d1 - g1 * g2
  if Context.isGreater d2Square 0 || d2Square == 0 then
    let d2 := MathFunctions.sqrt d2Square
    let minimizer :=
      if lessEq x1 x2 then x2 - (x2 - x1) * ((g2 + d2 - d1) / (g2 - g1 + two * d2))
      else x1 - (x1 - x2) * ((g1 + d2 - d1) / (g1 - g2 + two * d2))
    pyMin (pyMax minimizer lower) upper
  else (lower + upper) / two

/-- A point of the line search: the step length, the loss there, its gradient and the slope of the
gradient along the direction. -/
structure Point (α V : Type) where
  /-- The step length `t`. -/
  step : α
  /-- The loss at `x + t d`. -/
  loss : α
  /-- The gradient at `x + t d`. -/
  gradient : V
  /-- The gradient's dot product with the direction `d`. -/
  slope : α

/-- The loss and gradient at `x + t d`, the parameters put back to `x` afterwards (torch's
`_directional_evaluate`). -/
def directional (space : Space α V) (objective : Objective α V) (x : V) (t : α) (d : V) :
    IO (α × V) := do
  objective.setParameters (space.axpy x d t)
  let result ← objective.evaluate
  objective.setParameters x
  pure result

/--
Torch's `_strong_wolfe` from the parameters `x` along `d`, starting at the step length `t`, with
the loss `f`, gradient `g` and slope `gtd` at `x`, and at most `maxSearch` evaluations after the
first: the bracketing phase, then the zoom phase, which refines the bracket by cubic
interpolation until a point satisfies the strong Wolfe conditions of `wolfe`, the bracket is
narrower than `wolfe.toleranceChange` over the largest magnitude of `d`, or the evaluations are
spent. It returns the loss, the gradient and the step length of the bracket's low point and the
number of evaluations. The parameters are `x` again when it returns.
-/
def strongWolfe (space : Space α V) (wolfe : StrongWolfe α) (objective : Objective α V)
    (x : V) (t : α) (d : V) (f : α) (g : V) (gtd : α) (maxSearch : ℕ) : IO (α × V × α × ℕ) := do
  let tenth : α := Rat.cast (1 / 10)
  let hundredth : α := Rat.cast (1 / 100)
  let directionNorm ← space.maxAbs d
  let sufficient (t f' : α) : Bool := Context.isGreater f' (f + wolfe.c1 * t * gtd)
  let flat (slope : α) : Bool := lessEq (Algebraic.abs slope) (-wolfe.c2 * gtd)
  let (f₀, g₀) ← directional space objective x t d
  let mut current : Point α V :=
    { step := t, loss := f₀, gradient := g₀, slope := (← space.dot g₀ d) }
  let mut evaluations := 1
  let mut previous : Point α V := { step := 0, loss := f, gradient := g, slope := gtd }
  let mut bracket : Array (Point α V) := #[]
  let mut done := false
  let mut searches := 0
  -- Bracketing.
  while searches < maxSearch do
    if sufficient current.step current.loss ||
        (searches > 1 && (Context.isGreater current.loss previous.loss ||
          current.loss == previous.loss)) then
      bracket := #[previous, current]
      break
    if flat current.slope then
      bracket := #[current]
      done := true
      break
    if Context.isGreater current.slope 0 || current.slope == 0 then
      bracket := #[previous, current]
      break
    let minStep := current.step + hundredth * (current.step - previous.step)
    let maxStep := current.step * (10 : α)
    let next := cubicInterpolate previous.step previous.loss previous.slope current.step
      current.loss current.slope (some (minStep, maxStep))
    previous := current
    let (f', g') ← directional space objective x next d
    evaluations := evaluations + 1
    current := { step := next, loss := f', gradient := g', slope := (← space.dot g' d) }
    searches := searches + 1
  if searches == maxSearch then
    bracket := #[{ step := 0, loss := f, gradient := g, slope := gtd }, current]
  -- Zoom.
  let lowFirst (points : Array (Point α V)) : Bool := match points[0]?, points.back? with
    | some first, some last => lessEq first.loss last.loss
    | _, _ => true
  let mut low := if lowFirst bracket then 0 else 1
  let mut high := 1 - low
  let mut insufficientProgress := false
  while !done && searches < maxSearch do
    let (some a, some b) := (bracket[0]?, bracket[1]?) | break
    let width := Algebraic.abs (b.step - a.step)
    if Context.isGreater wolfe.toleranceChange (width * directionNorm) then
      break
    let mut trial := cubicInterpolate a.step a.loss a.slope b.step b.loss b.slope
    let largest := pyMax a.step b.step
    let smallest := pyMin a.step b.step
    let margin := tenth * (largest - smallest)
    if Context.isGreater margin (pyMin (largest - trial) (trial - smallest)) then
      if insufficientProgress || lessEq largest trial || lessEq trial smallest then
        trial := if Context.isGreater (Algebraic.abs (trial - smallest))
            (Algebraic.abs (trial - largest)) then largest - margin else smallest + margin
        insufficientProgress := false
      else
        insufficientProgress := true
    else
      insufficientProgress := false
    let (f', g') ← directional space objective x trial d
    evaluations := evaluations + 1
    let point : Point α V :=
      { step := trial, loss := f', gradient := g', slope := (← space.dot g' d) }
    searches := searches + 1
    let lowPoint := if low == 0 then a else b
    let highPoint := if low == 0 then b else a
    if sufficient trial f' || lessEq lowPoint.loss f' then
      bracket := bracket.set! high point
      let (some a', some b') := (bracket[0]?, bracket[1]?) | break
      low := if lessEq a'.loss b'.loss then 0 else 1
      high := 1 - low
    else
      if flat point.slope then
        done := true
      else if (let span := highPoint.step - lowPoint.step
          Context.isGreater (point.slope * span) 0 || point.slope * span == 0) then
        bracket := bracket.set! high lowPoint
      bracket := bracket.set! low point
  let some best := bracket[low]? <|> bracket[0]?
    | throw <| IO.userError "L-BFGS: the line search has no bracket"
  pure (best.loss, best.gradient, best.step, evaluations)

/--
The search direction of the iteration that `state.iterations` counts, from the gradient `g` there,
and the state with its history updated: at the first iteration of all, `-g` with the history
cleared and the Hessian scale `1`; afterwards the pair `y = g - g_prev`, `s = d t` of the last
iteration is stored when `y · s > 1e-10`, dropping the oldest pair beyond `historySize`, with the
Hessian scale `(y · s) / (y · y)`, and the direction is the two-loop recursion's product of the
inverse Hessian approximation with `-g` (torch's "compute gradient descent direction").
-/
def direction (space : Space α V) (historySize : ℕ) (state : State α V) (g : V) :
    IO (State α V × V) := do
  if state.iterations == 1 then
    let cleared : State α V :=
      { state with differences := #[], steps := #[], inverseCurvatures := #[], hessianScale := 1 }
    return (cleared, space.neg g)
  let (some previous, some last) := (state.previousGradient?, state.direction?)
    | throw <| IO.userError "L-BFGS: the state of a later iteration has no previous gradient"
  let y := space.sub g previous
  let s := space.scale last state.stepSize
  let ys ← space.dot y s
  let mut state := state
  if Context.isGreater ys (Rat.cast (1 / 10000000000)) then
    let keep : {β : Type} → Array β → Array β := fun xs =>
      if xs.size ≥ historySize then xs.extract (xs.size + 1 - historySize) xs.size else xs
    state := { state with
      differences := (keep state.differences).push y
      steps := (keep state.steps).push s
      inverseCurvatures := (keep state.inverseCurvatures).push (1 / ys)
      hessianScale := ys / (← space.dot y y) }
  let history := (state.steps.zip state.differences).zip state.inverseCurvatures
  let mut q := space.neg g
  let mut coefficients : Array α := #[]
  for ((step, difference), inverse) in history.reverse do
    let coefficient := (← space.dot step q) * inverse
    coefficients := coefficients.push coefficient
    q := space.axpy q difference (-coefficient)
  let mut r := space.scale q state.hessianScale
  for (((step, difference), inverse), coefficient) in history.zip coefficients.reverse do
    let correction := (← space.dot difference r) * inverse
    r := space.axpy r step (coefficient - correction)
  pure (state, r)

/--
One step of L-BFGS, torch's `LBFGS.step(closure)`: it returns the loss before the step and the
next state. It evaluates the objective, stops at once when the largest gradient magnitude is at
most `toleranceGrad`, and otherwise runs at most `maxIter` iterations. Each iteration takes the
direction of `direction`, the step length `min(1, 1 / Σ|g|) lr` at the first iteration of all and
`lr` afterwards, stops when the slope along the direction exceeds `-toleranceChange`, and moves
the parameters by `t d`: with `t` from `strongWolfe` given the evaluations left, or with `t` fixed
and one evaluation at the new parameters, which the last iteration skips. It stops after
`maxIter` iterations or `maxEval` evaluations, when the largest gradient magnitude is at most
`toleranceGrad`, when the largest entry of `t d` is at most `toleranceChange`, or when the loss
changed by less than `toleranceChange`. A step whose objective throws leaves the parameters where
the failed evaluation found them and returns no state.
-/
def step (space : Space α V) (options : Options α) (objective : Objective α V)
    (state : State α V) : IO (α × State α V) := do
  let (initialLoss, initialGradient) ← objective.evaluate
  let mut state := { state with evaluations := state.evaluations + 1 }
  if lessEq (← space.maxAbs initialGradient) options.toleranceGrad then
    return (initialLoss, state)
  let maxEval := options.maxEval
  let mut loss := initialLoss
  let mut gradient := initialGradient
  let mut evaluations := 1
  let mut parameters ← objective.parameters
  let mut iteration := 0
  for _ in [0:options.maxIter] do
    iteration := iteration + 1
    state := { state with iterations := state.iterations + 1 }
    let (next, d) ← direction space options.historySize state gradient
    let previousLoss := loss
    let t ← if next.iterations == 1 then do
        let inverse := 1 / (← space.sumAbs gradient)
        pure ((if Context.isGreater 1 inverse then inverse else 1) * options.lr)
      else pure options.lr
    state := { next with
      direction? := some d, stepSize := t, previousGradient? := some gradient
      previousLoss? := some loss }
    let slope ← space.dot gradient d
    if Context.isGreater slope (-options.toleranceChange) then break
    let mut searched := 0
    let mut optimal := false
    match options.lineSearch? with
    | some wolfe =>
      let (loss', gradient', t', count) ← strongWolfe space wolfe objective parameters t d loss
        gradient slope (maxEval - evaluations)
      loss := loss'
      gradient := gradient'
      state := { state with stepSize := t' }
      searched := count
      parameters := space.axpy parameters d t'
      objective.setParameters parameters
      optimal := lessEq (← space.maxAbs gradient) options.toleranceGrad
    | none =>
      parameters := space.axpy parameters d t
      objective.setParameters parameters
      if iteration != options.maxIter then
        let (loss', gradient') ← objective.evaluate
        loss := loss'
        gradient := gradient'
        optimal := lessEq (← space.maxAbs gradient) options.toleranceGrad
        searched := 1
    evaluations := evaluations + searched
    state := { state with evaluations := state.evaluations + searched }
    if iteration == options.maxIter || evaluations ≥ maxEval || optimal then break
    if lessEq (← space.maxAbs (space.scale d state.stepSize)) options.toleranceChange then break
    if Context.isGreater options.toleranceChange (Algebraic.abs (loss - previousLoss)) then break
  pure (initialLoss, state)

end LBFGS

end optim
end TorchLean
