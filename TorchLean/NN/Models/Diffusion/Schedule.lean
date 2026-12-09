/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Cumulative
public import TorchLean.Tensor.OfFn
public import TorchLean.Tensor.Context

/-!
# VP diffusion schedules (spec layer)

A discrete-time variance-preserving (VP) schedule for diffusion models, following the common
DDPM-style construction:

- choose $T$ steps and a sequence $\beta_0,\ldots,\beta_{T-1}$ with $0\le\beta_t<1$,
- define $\alpha_t:=1-\beta_t$,
- define the cumulative product $\bar\alpha_0:=1$ and
  $\bar\alpha_{t+1}:=\bar\alpha_t\alpha_t$.

`VPSchedule.noisyAlphaBars` computes $\bar\alpha_1,\ldots,\bar\alpha_T$ in one `Tensor.cumprod`
of the $\alpha_t$, and every schedule of `TorchLean.Diffusion` reads a state's coefficient from such
a table of noisy-state coefficients with `stateAlphaBar`, which gives the clean state zero the
coefficient one. `VPSchedule.alphaBar_succ` proves the recursion.

`VPSchedule` stores the coefficients without a range proof, and the inequalities are assumptions
of the probabilistic interpretation. Under them the forward noising kernel is (informally):

$$
x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\varepsilon,
\qquad \varepsilon\sim\mathcal{N}(0,I).
$$

The schedule is scalar-polymorphic (`Context α`), so the same definitions serve:

- `Float` / `Float32` (native runtime execution),
- `ExecFloat.Binary 8 23` (executable binary32 semantics),
- `FloatLib.Floats.ExecFloat.Binary` (CPU software arithmetic at a chosen precision),
- `FloatLib.Floats.Formats.Flocq.NF` (noncomputable rounded-real proofs), and
- `ℝ` (mathematical proofs).

We took the schedule from Ho, Jain and Abbeel and shifted the step index down by one. Their steps
run `1..T` and ours run `0..T-1`, so our `β_t` is their `β_{t+1}`, and `alphaBar t` is their
`ᾱ_t` for `1 ≤ t ≤ T`. Their experiments use `T = 1000` with `β` rising linearly from `1e-4` to
`0.02` (Section 4), and `linear 1000` with those two endpoints gives the same ramp, `1e-4` at
index `0` and `0.02` at index `999`.

References:

- Jonathan Ho, Ajay Jain, and Pieter Abbeel (2020), "Denoising Diffusion Probabilistic Models",
  NeurIPS 2020, arXiv:2006.11239, eq. (4) and Section 4.
-/

@[expose] public section

namespace TorchLean.Diffusion

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

/--
The cumulative coefficient of state `state` from a table of the `T` noisy-state coefficients.

State zero, the clean sample, has coefficient one, and state `index + 1` reads table entry
`index`, which also gives an empty table its single coefficient without indexing it.
`VPSchedule.alphaBar` reads a schedule's `noisyAlphaBars` this way, `ImageDDIM` a stored table, and
the runnable `Schedule.alphaBar` its validated table at the noisy state of a training step.
-/
def stateAlphaBar {T : Nat} (coefficients : Tensor α [T]) (state : Fin (T + 1)) : α :=
  Fin.cases 1 (fun index => Tensor.getScalar coefficients index) state

/-- State zero, the clean state, has coefficient one whatever the table holds. -/
@[simp] theorem stateAlphaBar_zero {T : Nat} (coefficients : Tensor α [T]) :
    stateAlphaBar coefficients 0 = 1 :=
  rfl

/-- Noisy state `index + 1` reads table entry `index`. -/
@[simp] theorem stateAlphaBar_succ {T : Nat} (coefficients : Tensor α [T]) (index : Fin T) :
    stateAlphaBar coefficients index.succ = Tensor.getScalar coefficients index :=
  rfl

/-- Discrete VP schedule with `T` diffusion steps. -/
structure VPSchedule (α : Type) (T : Nat) [Storage α] where
  /-- Per-step variances $\beta_t$ for $t=0,\ldots,T-1$. -/
  betas : Tensor α [T]

namespace VPSchedule

variable {T : Nat}

/-- Fetch $\beta_t$ as a scalar. -/
def beta (sched : VPSchedule α T) (t : Fin T) : α :=
  Tensor.getScalar sched.betas t

/-- $\alpha_t:=1-\beta_t$. -/
def alpha (sched : VPSchedule α T) (t : Fin T) : α :=
  1 - sched.beta t

/-- The cumulative coefficients $\bar\alpha_1,\ldots,\bar\alpha_T$ of the noisy states, the clean
coefficient left out, in one left-fold `Tensor.cumprod` of the $\alpha_t$: entry `t` multiplies
$\alpha_0,\ldots,\alpha_t$ into one in index order, as `torch.cumprod(1 - betas, 0)` does. -/
def noisyAlphaBars (sched : VPSchedule α T) : Tensor α [T] :=
  Tensor.cumprod (Tensor.ofFn sched.alpha) ⟨0, Nat.one_pos⟩

/-- $\bar\alpha_t$ for `t : Fin (T+1)`: one for the clean state `0`, and entry `t - 1` of
`noisyAlphaBars` for a noisy state `t`. -/
def alphaBar (sched : VPSchedule α T) (t : Fin (T + 1)) : α :=
  stateAlphaBar sched.noisyAlphaBars t

/-- The clean state has $\bar\alpha_0 = 1$. -/
@[simp] theorem alphaBar_zero (sched : VPSchedule α T) : sched.alphaBar 0 = 1 :=
  rfl

/-- The cumulative coefficients satisfy $\bar\alpha_{t+1}=\bar\alpha_t\alpha_t$ in every scalar
type, each product rounded as the scan rounds it. -/
theorem alphaBar_succ (sched : VPSchedule α T) (t : Fin T) :
    sched.alphaBar t.succ = sched.alphaBar t.castSucc * sched.alpha t := by
  -- Entry `k` of the scan folds `α_0, …, α_k` from one.
  have entry : ∀ k : Fin T, Tensor.getScalar sched.noisyAlphaBars k =
      Fin.foldl (k.val + 1) (fun acc i => acc * sched.alpha (Fin.castLE k.isLt i)) 1 := by
    intro k
    rw [Tensor.getScalar_eq_apply, noisyAlphaBars, Tensor.cumprod_apply, Tensor.foldl_ofFn,
      ← Fin.foldl_eq_foldl_finRange]
    simp only [Tensor.ofFn_apply]
    rfl
  obtain ⟨k, hk⟩ := t
  cases k with
  | zero =>
    rw [alphaBar, alphaBar, stateAlphaBar_succ, entry, Fin.foldl_succ_last, Fin.foldl_zero]
    rfl
  | succ k =>
    have hstate : (⟨k + 1, hk⟩ : Fin T).castSucc = (⟨k, by omega⟩ : Fin T).succ := rfl
    rw [alphaBar, alphaBar, hstate, stateAlphaBar_succ, stateAlphaBar_succ, entry, entry,
      Fin.foldl_succ_last]
    rfl

/--
Convert a discrete time index `t : Fin (T+1)` into a scalar time $t/T\in[0,1]$ (when $T>0$),
the exact ratio cast once into the scalar (binary backends round it once).

If $T=0$, we define the time as $0$ (the only index is $t=0$).
-/
def timeOfIndex (t : Fin (T + 1)) : α :=
  match T with
  | 0 => 0
  | Nat.succ _ => ((t.1 / T : Rat) : α)

/-!
## Simple constructors

Convenience constructors for examples, kept small and deterministic. Large-scale training
pipelines usually specify their own schedules.
-/

/--
Linear $\beta$ schedule over $T$ steps: $\beta_t$ interpolates from $\beta_{\mathrm{start}}$ to
$\beta_{\mathrm{end}}$. A one-step schedule holds only the start value $\beta_{\mathrm{start}}$.

Cosine schedules, common in the diffusion literature, have no constructor here. The
continuous-time linear schedule is `VPLinearSchedule` in
`TorchLean.NN.Models.Diffusion.PFODE`.
-/
def linearBetas (T : Nat) (β_start β_end : α) : Tensor α [T] :=
  match T with
  | 0 => Tensor.full [0] β_end
  | Nat.succ T' =>
      match T' with
      | 0 =>
          -- `T = 1`: the ramp's first entry.
          Tensor.full [1] β_start
      | Nat.succ T'' =>
          -- `T = T'' + 2`: interpolate using denominator `(T-1) = T'' + 1`.
          -- The last beta equals `β_end` in exact real arithmetic, and rounding can change it.
          Tensor.ofFn (fun i : Fin (Nat.succ (Nat.succ T'')) =>
            let denom : α := (Nat.succ T'' : α) -- = T - 1
            let frac : α := (i.1 : α) / denom
            β_start + frac * (β_end - β_start))

/-- Build a schedule from a linear beta ramp. -/
def linear (T : Nat) (β_start β_end : α) : VPSchedule α T :=
  { betas := linearBetas (α := α) T β_start β_end }

end VPSchedule

end TorchLean.Diffusion
