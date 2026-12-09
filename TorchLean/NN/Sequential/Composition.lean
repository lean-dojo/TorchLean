/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Layer.Activation
public import TorchLean.NN.Sequential

/-!
# Execution of composed models

Sequential composition preserves the order of model state, forward calls, and buffer updates.
The `forwardState` equations keep the execution monad and scalar backend abstract, so they apply to
graph recording as well as eager execution without expanding either backend's operation instance.
At `m := Id` they are the equations of the meaning of a model, and at `m := Except String` those
of the pure call `nn.Sequential.functionalCall`, which is the checked run on a model that passes
`validate` (`functionalCall_of_validate`) and returns the validation error on one that does not
(`functionalCall_of_validate_error`). `forwardState_fromLayer_op` evaluates a one-operator layer
`Layer.op` by the rule of its operator, and `forwardState_fromLayer_op_checked` shows that the
checked run returns the same value where the operator's checks pass.
-/

public section

open TorchLean.Ops

namespace TorchLean.nn.Sequential

/-- Composed models retain the state of the first model followed by the second model's state. -/
@[simp] theorem stateShapes_comp {σ τ υ : Shape} (first : Sequential σ τ)
    (second : Sequential τ υ) :
    stateShapes (comp first second) = stateShapes first ++ stateShapes second := by
  induction first with
  | id => rfl
  | cons layer rest ih => simp only [comp, stateShapes, ih, List.append_assoc]

/-- Applying a model's curried program passes its state and input to the sequential evaluator. -/
theorem forward_apply {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops m α] {σ τ : Shape}
    (model : Sequential σ τ) (mode : Mode)
    (state : Pack (Ref (m := m) (α := α)) (stateShapes model))
    (x : Ref (m := m) (α := α) σ) :
    CurriedRef.uncurry (forward model mode (α := α) (m := m))
      (state.append (.cons x .nil)) = forwardState model mode state x := by
  simp only [forward]
  -- The program's type ends in the empty data telescope, which reduces only by unfolding.
  erw [CurriedRef.uncurry_curry]
  rw [← Pack.snoc_eq_append, Pack.unsnoc_snoc]

/-- A single-layer model in evaluation mode runs that layer without its buffer effect. -/
theorem forwardState_fromLayer_eval {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [LawfulMonad m] [Ops m α] {σ τ : Shape}
    (layer : Layer σ τ) (state : Pack (Ref (m := m) (α := α)) layer.stateShapes)
    (x : Ref (m := m) (α := α) σ) :
    forwardState (fromLayer layer) .eval
      (state.append .nil) x = layer.forwardRef .eval state x := by
  simp [fromLayer, forwardState]
  congr 1
  exact congrArg Prod.fst (Pack.split_append state (.nil))

private theorem forwardState_cons {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [LawfulMonad m] [Ops m α] {σ τ υ : Shape}
    (layer : Layer σ τ) (rest : Sequential τ υ) (mode : Mode)
    (state : Pack (Ref (m := m) (α := α)) layer.stateShapes)
    (restState : Pack (Ref (m := m) (α := α)) (stateShapes rest))
    (x : Ref (m := m) (α := α) σ) :
    forwardState (.cons layer rest) mode (state.append restState) x = (do
      let y ← forwardState (fromLayer layer) mode (state.append .nil) x
      forwardState rest mode restState y) := by
  dsimp only [fromLayer, forwardState, stateShapes]
  rw [Pack.split_append state restState, Pack.split_append state (.nil)]
  simp only [bind_assoc]
  congr 1
  funext y
  simp

private theorem append_assoc_cast {Ref : Shape → Type} {a b c d : List Shape}
    (h : b ++ c = d) (xs : Pack Ref a) (ys : Pack Ref b) (zs : Pack Ref c) :
    ((List.append_assoc a b c).trans (congrArg (a ++ ·) h) ▸
      Pack.append (Pack.append xs ys) zs) = Pack.append xs (h ▸ Pack.append ys zs) := by
  cases h
  exact eq_of_heq ((eqRec_heq _ _).trans (Pack.append_assoc_heq xs ys zs))

/-- Composed model execution is monadic composition, with the original state and effect order.

In training mode this includes each layer's buffer effect after its forward. The proof uses only
monad laws and neither commutes effects nor assumes algebraic laws on numerical operations.
-/
theorem forwardState_comp {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [LawfulMonad m] [Ops m α] {σ τ υ : Shape}
    (first : Sequential σ τ) (second : Sequential τ υ) (mode : Mode)
    (firstState : Pack (Ref (m := m) (α := α)) (stateShapes first))
    (secondState : Pack (Ref (m := m) (α := α)) (stateShapes second))
    (x : Ref (m := m) (α := α) σ) :
    forwardState (comp first second) mode
      ((stateShapes_comp first second).symm ▸ firstState.append secondState) x =
      (forwardState first mode firstState x >>= forwardState second mode secondState) := by
  induction first with
  | id =>
      cases firstState
      simp [comp, forwardState]
      rfl
  | @cons σ τ υ layer rest ih =>
      obtain ⟨state, restState, hstate⟩ : ∃ state restState,
          Pack.append state restState = firstState :=
        ⟨(Pack.split (ss₁ := layer.stateShapes) firstState).1,
          (Pack.split (ss₁ := layer.stateShapes) firstState).2,
          Pack.append_split firstState⟩
      subst firstState
      have hcast : ((stateShapes_comp (.cons layer rest) second).symm ▸
          (state.append restState).append secondState) =
          state.append ((stateShapes_comp rest second).symm ▸ restState.append secondState) := by
        exact append_assoc_cast (stateShapes_comp rest second).symm state restState secondState
      dsimp only [comp, stateShapes] at hcast ⊢
      rw [hcast, forwardState_cons, forwardState_cons]
      simp only [bind_assoc]
      congr 1
      funext y
      exact ih second restState secondState y

/-- The pure call of a model that passes `validate` is its forward under the checked pure
interpreter. -/
theorem functionalCall_of_validate {α : Type} [Storage α] [Context α] {σ τ : Shape}
    {model : Sequential σ τ} (h : validate model = .ok ())
    (params : TensorPack α (stateShapes model)) (x : Tensor α σ) (mode : Mode) :
    functionalCall model params x mode = forwardState (m := Except String) model mode params x := by
  unfold functionalCall
  rw [h]
  rfl

/-- The pure call of a model that fails `validate` returns the validation error. -/
theorem functionalCall_of_validate_error {α : Type} [Storage α] [Context α] {σ τ : Shape}
    {model : Sequential σ τ} {message : String} (h : validate model = .error message)
    (params : TensorPack α (stateShapes model)) (x : Tensor α σ) (mode : Mode) :
    functionalCall model params x mode = .error message := by
  unfold functionalCall
  rw [h]
  rfl

/-- A one-operator layer evaluates to the first output of the operator's rule at the empty
capability record, or to zeros when the table has no rule for it. -/
theorem forwardState_fromLayer_op {α : Type} [Storage α] [Context α]
    {σ τ : Shape} {rest : List Port}
    (o : Op [.value σ] (.value τ :: rest)) (h : o.need = .none) (x : Tensor α σ) :
    forwardState (m := Id) (fromLayer (Layer.op o h)) .eval .nil x =
      match @Op.rule? α _ _ Op.Need.Supplied.empty.caps _ _ o with
      | some rule => (rule.forward (x, ())).1
      | none => Tensor.full τ 0 := by
  let supported : Op.Supported α o := ⟨Op.Need.Supplied.empty.caps, by rw [h]; trivial⟩
  change (Ops.pureApplyAll (supported := supported) o (x, ())).1 = _
  cases hr : @Op.rule? α _ _ Op.Need.Supplied.empty.caps _ _ o with
  | some rule =>
    exact congrArg Prod.fst (Ops.pureApplyAll_of_rule?_eq_some (supported := supported) o _ hr)
  | none =>
    exact congrArg Prod.fst (Ops.pureApplyAll_of_rule?_eq_none (supported := supported) o _ hr)

/-- Under the checked pure interpreter, a one-operator layer whose attributes pass `Op.check`, whose
operator has the rule `rule` at the empty capability record and whose input passes that rule's
value-domain check evaluates to the first output of the rule, its value under `Ops Id`
(`forwardState_fromLayer_op`). -/
theorem forwardState_fromLayer_op_checked {α : Type} [Storage α] [Context α]
    {σ τ : Shape} {rest : List Port}
    (o : Op [.value σ] (.value τ :: rest)) (h : o.need = .none) (x : Tensor α σ)
    {rule : Op.Rule α [.value σ] (.value τ :: rest)} (hc : o.check = .ok ())
    (hr : @Op.rule? α _ _ Op.Need.Supplied.empty.caps _ _ o = some rule)
    (hv : rule.validate (x, ()) = .ok ()) :
    forwardState (m := Except String) (fromLayer (Layer.op o h)) .eval .nil x =
      .ok (rule.forward (x, ())).1 := by
  let supported : Op.Supported α o := ⟨Op.Need.Supplied.empty.caps, by rw [h]; trivial⟩
  have hok : Ops.checkedApplyAll (supported := supported) o (x, ()) =
      .ok (rule.forward (x, ())) := by
    unfold Ops.checkedApplyAll
    rw [@Op.checkedRule_of_rule?_eq_some α _ _ supported.caps _ _ _ _ _ hc hr]
    show (rule.validate (x, ()) >>= fun _ => pure (rule.forward (x, ()))) = _
    rw [hv]
    rfl
  show ((fun outs => outs.1) <$> (Port.Values.outs _ <$>
    Ops.checkedApplyAll (supported := supported) o (x, ())) >>= fun y =>
      (pure () : Except String Unit) >>= fun _ => pure y) = _
  rw [hok]
  rfl

end TorchLean.nn.Sequential
