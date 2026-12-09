/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Constructors

/-!
# Core Reinforcement-Learning Definitions

Bellman-style backups, discounted returns and generalized advantage estimation (GAE) are the small
mathematical definitions beneath TorchLean's RL development. They are spec-level definitions, and
runtime code such as the PPO rollout calls them.

## Numerical Containers

Trajectories use `Tensor α [horizon]`, including when the horizon is chosen at runtime. Rewards,
values and termination markers share that index, so mismatched trajectories cannot be silently
truncated. The trajectory recurrences run from right to left with `Tensor.scanrM`.

Primary references:

- Sutton, "Learning to Predict by the Methods of Temporal Differences" (1988):
  https://doi.org/10.1023/A:1022633531479
- Watkins and Dayan, "Q-learning" (1992): https://doi.org/10.1007/BF00992698
- Sutton and Barto, *Reinforcement Learning: An Introduction* (2nd ed.):
  http://incompleteideas.net/book/the-book-2nd.html
- Schulman et al., "High-Dimensional Continuous Control Using Generalized Advantage Estimation"
  (2015): https://arxiv.org/abs/1506.02438
- TorchRL documentation (rollouts, tensordicts, and GAE-style objectives):
  https://pytorch.org/rl/
-/

@[expose] public section

namespace TorchLean
namespace RL

variable {α : Type}

/-! ## Labelled arithmetic

The return, TD residual and GAE recurrences are written once, below, as programs over the
operations of a `LabelledArithmetic`, and run in three arithmetics: `LabelledArithmetic.plain`, the
arithmetic of `α` itself, defines the specs of this file; `RL.Checked.arithmetic` fails at the
first non-finite result of a configured FloatLib format; and `RL.Checked.intervalArithmetic`
encloses each result in an outward-rounded interval. Every arithmetic performs the operations in
the same order and takes the same branches, so none of them reads a value that a mask discards.
Each operation receives the name of its routine and its own name, such as `"gae"` and
`"mul(gamma,lam)"`; only the checked arithmetic uses them, in its error messages. The arithmetics
share the program, not the results: a successful checked result equals the spec evaluated with the
format's own operations (`RL.Checked.discountedBackup_eq_ok`), and an interval only encloses a
result.

`discountedBackup` and `tdResidual` state their formulas, and the plain programs equal these specs
by `rfl` (`LabelledArithmetic.plain_discountedBackup`,
`LabelledArithmetic.WithSub.plain_tdResidual`). The roundoff analysis works on the formulas rather
than on the programs: analyzed through the plain program, its mixed bound of the TD residual would
assume three finite intermediate values, while on the formula it assumes two finite inputs.
-/

/-- The operations of the RL recurrences in a monad `m`, on values of type `β` computed from inputs
of type `α`. Each operation takes the name of its routine and its own name. -/
structure LabelledArithmetic (m : Type → Type) (α β : Type) where
  /-- The value of an input. -/
  lift : α → β
  /-- Pass an input value through unchanged; a checked arithmetic checks that it is finite. -/
  check : String → String → β → m β
  /-- The sum of two values. -/
  add : String → String → β → β → m β
  /-- The product of two values. -/
  mul : String → String → β → β → m β

/-- A `LabelledArithmetic` with the difference that the TD residual and GAE also take. -/
structure LabelledArithmetic.WithSub (m : Type → Type) (α β : Type)
    extends LabelledArithmetic m α β where
  /-- The difference of two values. -/
  sub : String → String → β → β → m β

namespace LabelledArithmetic

/-- The arithmetic of `α`, in `Id`: an input is its own value, and no operation checks anything or
reads its labels. -/
def plain [Add α] [Mul α] : LabelledArithmetic Id α α where
  lift x := x
  check _ _ x := pure x
  add _ _ x y := pure (x + y)
  mul _ _ x y := pure (x * y)

/-- `plain` with the difference of `α`. -/
def WithSub.plain [Add α] [Mul α] [Sub α] : WithSub Id α α :=
  { LabelledArithmetic.plain with sub := fun _ _ x y => pure (x - y) }

variable {m : Type → Type} [Monad m] {β : Type}

/-- One step of the return recursion in the arithmetic `A`, labelled with `routine`: the reward at a
terminal step, otherwise `reward + gamma * bootstrap`, the product first. A terminal step reads
neither `gamma` nor `bootstrap`. -/
def discountedBackup (A : LabelledArithmetic m α β) (routine : String) (reward gamma : α)
    (bootstrap : β) (done : Bool) : m β :=
  if done then A.check routine "reward" (A.lift reward)
  else do
    let future ← A.mul routine "mul(gamma,bootstrap)" (A.lift gamma) bootstrap
    A.add routine "add(reward,future)" (A.lift reward) future

/-- Discounted returns in the arithmetic `A`: `discountedBackup` from the last reward back, from
`bootstrap`, with step `i` terminal when `dones` holds at `i`. Labelled `"discountedReturns"`. -/
def discountedReturns [Storage α] [Storage β] (A : LabelledArithmetic m α β) {n : Nat}
    (gamma : α) (rewards : Tensor α [n]) (bootstrap : α) (dones : Option (Tensor Bool [n])) :
    m (Tensor β [n]) :=
  let indices : Tensor (Fin n) [n] := Tensor.ofFn id
  Tensor.scanrM (fun i future =>
      A.discountedBackup "discountedReturns" rewards[i] gamma future (dones.any (·[i])))
    (A.lift bootstrap) indices

/-- In `Id`, the discounted returns of an arithmetic are the right scan of its backup over the
indices. -/
theorem discountedReturns_eq_scanr [Storage α] [Storage β] (A : LabelledArithmetic Id α β)
    {n : Nat} (gamma : α) (rewards : Tensor α [n]) (bootstrap : α)
    (dones : Option (Tensor Bool [n])) :
    A.discountedReturns gamma rewards bootstrap dones =
      Tensor.scanr (β := β) (fun (i : Fin n) future =>
          A.discountedBackup "discountedReturns" rewards[i] gamma future (dones.any (·[i])))
        (A.lift bootstrap) (Tensor.ofFn id) := rfl

namespace WithSub

/-- The TD residual in the arithmetic `A`, labelled with `routine`: `discountedBackup` of
`nextValue`, then `value`, then their difference. -/
def tdResidual (A : WithSub m α β) (routine : String) (value reward gamma nextValue : α)
    (done : Bool) : m β := do
  let target ← A.discountedBackup routine reward gamma (A.lift nextValue) done
  let value ← A.check routine "value" (A.lift value)
  A.sub routine "sub(target,value)" target value

/-- $\operatorname{GAE}(\lambda)$ in the arithmetic `A`, labelled `"gae"`, from the last step back
from an advantage of `0`: the `tdResidual` of each step, plus `gamma * lam` times the next
advantage unless the step is a boundary. -/
def gae [Zero α] [Storage α] [Storage β] (A : WithSub m α β) {n : Nat} (gamma lam : α)
    (rewards values nextValues : Tensor α [n]) (terminated boundaries : Tensor Bool [n]) :
    m (Tensor β [n]) :=
  let indices : Tensor (Fin n) [n] := Tensor.ofFn id
  Tensor.scanrM (fun i nextAdvantage => do
    let delta ← A.tdResidual "gae" values[i] rewards[i] gamma nextValues[i] terminated[i]
    if boundaries[i] then return delta
    let discount ← A.mul "gae" "mul(gamma,lam)" (A.lift gamma) (A.lift lam)
    let continuation ← A.mul "gae" "mul(discount,advNext)" discount nextAdvantage
    A.add "gae" "add(delta,continuation)" delta continuation) (A.lift 0) indices

/-- In `Id`, the GAE of an arithmetic is the right scan of its TD residual plus, off a boundary,
the product of `gamma * lam` and the next advantage. -/
theorem gae_eq_scanr [Zero α] [Storage α] [Storage β] (A : WithSub Id α β) {n : Nat}
    (gamma lam : α) (rewards values nextValues : Tensor α [n])
    (terminated boundaries : Tensor Bool [n]) :
    A.gae gamma lam rewards values nextValues terminated boundaries =
      Tensor.scanr (β := β) (fun (i : Fin n) nextAdvantage =>
          let delta := A.tdResidual "gae" values[i] rewards[i] gamma nextValues[i] terminated[i]
          if boundaries[i] then delta
          else
            A.add "gae" "add(delta,continuation)" delta
              (A.mul "gae" "mul(discount,advNext)"
                (A.mul "gae" "mul(gamma,lam)" (A.lift gamma) (A.lift lam)) nextAdvantage))
        (A.lift 0) (Tensor.ofFn id) := rfl

end WithSub
end LabelledArithmetic

/-! ## The specs -/

/--
Bellman-style one-step backup: the reward at a terminal step, otherwise
$r+\gamma\,\mathtt{bootstrap}$.

A terminal step does not read the bootstrap, so an infinite or NaN bootstrap cannot reach it.
-/
def discountedBackup [Add α] [Mul α]
    (reward gamma bootstrap : α) (done : Bool) : α :=
  if done then reward else reward + gamma * bootstrap

/-- The return step of the plain arithmetic is `discountedBackup`, at every routine label. -/
theorem LabelledArithmetic.plain_discountedBackup [Add α] [Mul α] (routine : String)
    (reward gamma bootstrap : α) (done : Bool) :
    LabelledArithmetic.plain.discountedBackup routine reward gamma bootstrap done =
      RL.discountedBackup reward gamma bootstrap done := rfl

/-- TD residual / Bellman error: `discountedBackup reward gamma nextValue done - value`.

Where `reward + gamma * nextValue` is close to `value` the difference is ill-conditioned, and in
floating point no order of evaluation in the input format fixes its sign at every input: binary32
`value = 1.5`, `reward = 0.1`, `gamma = 0.99` and `nextValue = 1.4141414` give `0`, where the
residual of these inputs is about `1.736e-8`. -/
def tdResidual [Add α] [Mul α] [Sub α]
    (value reward gamma nextValue : α) (done : Bool) : α :=
  discountedBackup (α := α) reward gamma nextValue done - value

/-- The TD residual of the plain arithmetic is `tdResidual`, at every routine label. -/
theorem LabelledArithmetic.WithSub.plain_tdResidual [Add α] [Mul α] [Sub α] (routine : String)
    (value reward gamma nextValue : α) (done : Bool) :
    LabelledArithmetic.WithSub.plain.tdResidual routine value reward gamma nextValue done =
      RL.tdResidual value reward gamma nextValue done := rfl

variable [Storage α]

/-! ## Shape-indexed trajectory calculations -/

/-- Discounted returns, evaluated from right to left with an optional far-right bootstrap.

The default bootstrap is `0`, representing a terminal trajectory. Without `dones` every step is
`reward + gamma * future`. With `dones := some d`, one termination marker per reward, each step is
`discountedBackup`, so a terminal step's return is its reward and a later episode's return never
reaches an earlier one.
-/
def discountedReturns [Zero α] [Add α] [Mul α] {n : Nat} (gamma : α)
    (rewards : Tensor α [n]) (bootstrap : α := 0) (dones : Option (Tensor Bool [n]) := none) :
    Tensor α [n] :=
  LabelledArithmetic.plain.discountedReturns gamma rewards bootstrap dones

/--
Generalized Advantage Estimation with separate termination and boundary masks.

The TD residual of step `t` is `tdResidual`, so `terminated[t]` drops the bootstrap value
`nextValues[t]`, and `boundaries[t]` stops the recursion from reading the advantage of step
`t + 1`. A time-limit truncation sets only `boundaries[t]`, so the step bootstraps from its
pre-reset next value without reading the next episode. Pass the same mask twice when every episode
end is a true termination. Neither branch multiplies an unused value by zero (`gae_eq_scanr`).
-/
def gae [Zero α] [Add α] [Mul α] [Sub α]
    {n : Nat} (gamma lam : α) (rewards values nextValues : Tensor α [n])
    (terminated boundaries : Tensor Bool [n]) : Tensor α [n] :=
  LabelledArithmetic.WithSub.plain.gae gamma lam rewards values nextValues terminated boundaries

/-- `gae` is the right scan of the TD residual plus, off a boundary, `gamma * lam` times the next
advantage. -/
theorem gae_eq_scanr [Zero α] [Add α] [Mul α] [Sub α]
    {n : Nat} (gamma lam : α) (rewards values nextValues : Tensor α [n])
    (terminated boundaries : Tensor Bool [n]) :
    gae gamma lam rewards values nextValues terminated boundaries =
      Tensor.scanr (fun i nextAdvantage =>
        let delta := tdResidual values[i] rewards[i] gamma nextValues[i] terminated[i]
        if boundaries[i] then delta else delta + gamma * lam * nextAdvantage) 0
        (Tensor.ofFn id) := rfl

/-- Lambda-returns `R_t = A_t + V_t`, with equal lengths enforced by the tensor shape. -/
def returnsFromAdvantages [Add α] {n : Nat} (advantages values : Tensor α [n]) : Tensor α [n] :=
  Tensor.ofFn fun i => advantages[i] + values[i]


end RL
end TorchLean
