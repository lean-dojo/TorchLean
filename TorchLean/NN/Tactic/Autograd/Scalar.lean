/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Tactic.Init
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public meta import Mathlib.Tactic.Ring

/-!
# Scalar derivative rules

The scalar rules reuse mathlib's calculus lemmas and then normalize the resulting derivative
algebraically. The derivative lemmas sit in their own rule set, apart from the tensor rules, so the
normalization step cannot call itself recursively. Because they are unindexed, the rules also
match eta-reduced functions such as `(3 * ·)`. They match at instance transparency, as the `OpDeriv`
rules do, so a failed match does not unfold the goal's functions (`Real.sin` to `Complex.exp`, for
instance). Strict recursive ring normalization identifies equivalent arguments inside nonlinear
functions, such as `tanh (x*x)` and `tanh (x^2)`, before the derivative formulas are compared.
-/

public meta section

attribute [aesop safe apply (rule_sets := [AutogradDeriv]) (index := [unindexed])
    (transparency := instances)]
  hasDerivAt_id' hasDerivAt_const
  HasDerivAt.fun_add HasDerivAt.fun_sub HasDerivAt.fun_neg
  HasDerivAt.fun_mul HasDerivAt.fun_div HasDerivAt.fun_pow HasDerivAt.inv
  HasDerivAt.exp HasDerivAt.log HasDerivAt.sqrt HasDerivAt.sin HasDerivAt.cos
  HasDerivAt.sinh HasDerivAt.cosh
  HasDerivAt.cexp HasDerivAt.csin HasDerivAt.ccos HasDerivAt.csinh HasDerivAt.ccosh

-- Division by a constant needs no hypothesis, so it goes before the quotient rule, whose
-- nonzero denominator a numeral cannot discharge at instance transparency.
attribute [aesop safe 0 apply (rule_sets := [AutogradDeriv]) (index := [unindexed])
    (transparency := instances)]
  HasDerivAt.div_const

namespace TorchLean

/-- Register a derivative lemma or an autograd certificate for `autograd`.

Rules are applied with backtracking, and they match goals at instance transparency, like the
built-in rules. Prefer a conclusion that names the operation being proved, and state domain
restrictions as hypotheses of the rule.
-/
macro "autograd" : attr =>
  `(attr| aesop unsafe 90% apply
    (rule_sets := [$(Lean.mkIdent `AutogradDeriv):ident, $(Lean.mkIdent `Autograd):ident])
    (index := [unindexed]) (transparency := instances))

/-- Register a proved rewrite that the autograd simplifier applies inside expressions, leaving the
default simp set unchanged. Orient jet laws from mathematical jets to runtime operations, and keep
domain conditions in the hypotheses.
-/
macro "autograd" " simp" : attr => `(attr| autograd_simps)

open Lean in
/-- The number of distinct subterms of `term`, counting each shared subterm once. -/
partial def distinctSubterms (term : Expr) : StateM (Std.HashSet Expr) Unit := do
  if (← get).contains term then return
  modify (·.insert term)
  match term with
  | .app function argument => distinctSubterms function; distinctSubterms argument
  | .lam _ type body _ | .forallE _ type body _ => distinctSubterms type; distinctSubterms body
  | .letE _ type value body _ =>
      distinctSubterms type; distinctSubterms value; distinctSubterms body
  | .mdata _ body | .proj _ _ body => distinctSubterms body
  | _ => pure ()

open Lean Elab Tactic in
/-- Prove a scalar derivative goal with the `AutogradDeriv` rules alone. The search budgets of
`aesop` grow with the goal: the depth of rule applications by the goal's count of distinct
subterms and the number of rule applications by four per subterm, above `aesop`'s defaults of 30
and 200, so a sum of 32 terms or a composition nested 32 deep, which need more than 30 nested rule
applications, is not cut off by the default depth. -/
elab "autograd_deriv" : tactic => withMainContext do
  let target ← instantiateMVars (← getMainTarget)
  let size := ((distinctSubterms target).run {}).2.size
  let depth := Syntax.mkNumLit (toString (30 + size))
  let applications := Syntax.mkNumLit (toString (200 + 4 * size))
  evalTactic (← `(tactic| aesop
    (config := {
      terminal := true, enableSimp := false
      maxRuleApplicationDepth := $depth, maxRuleApplications := $applications })
    (rule_sets := [$(mkIdent `AutogradDeriv):ident, -default])))

add_aesop_rules safe tactic (rule_sets := [Autograd]) (by
  apply HasDerivAt.congr_deriv
  · autograd_deriv
  · first | ring1_nf | (simp <;> ring1))

end TorchLean
