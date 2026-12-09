/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Layers.StateSpace

/-!
# The entries of the selective scan as folds

`StateSpace.scanStates`, `scanAdjoints` and `scanTangents` build the states, adjoint states and
tangents of one fiber of `Tensor.selectiveScan` by a fold that pushes each new entry onto an array
(the states, `scalarAffineScan`) or a list. At every scalar, an entry of each is a fold over the
steps up to it:

- `scanStates_getD_eq_foldl`: the state after a step `k` folds the update `a i * h + b i * x i`
  over the first `k + 1` steps from `initial`.
- `scanTangents_getD_eq_foldl`: the tangent after a step `k` folds its update over the first
  `k + 1` steps from `dinitial`, with the state before each step folded over the steps before it.
- `scanAdjoints_getD_succ`: before the last step the adjoint states satisfy
  `λ t = g t + λ (t + 1) * a (t + 1)`, and the last is `g t`; `scanAdjoints_getD_eq_foldl` folds
  that recurrence down from the last step.

Each entry past the last step is zero. `TorchLean/NN/Op/Scan.lean` identifies the states with
the recursion `StateSpace.stateAt` through the first, at every scalar, and the adjoint states
through `scanAdjoints_getD_succ`, and the roundoff analysis expresses every entry of the scan
through these folds
(`TorchLean/Verify/RuntimeApprox/Roundoff/Rules/Scan.lean`).
-/

public section

namespace TorchLean.StateSpace

variable {α : Type} [Context α] {n : Nat}

/-- A fold that pushes each new state onto an array ends at the last state, with the states after
each step, in order, after the array. -/
private theorem foldl_push_eq_scanl {β γ : Type} (G : β → γ → β) (l : List γ) (h0 : β)
    (acc : Array β) :
    l.foldl (fun (p : β × Array β) t => (G p.1 t, p.2.push (G p.1 t))) (h0, acc) =
      (l.foldl G h0, acc ++ (l.scanl G h0).tail.toArray) := by
  induction l generalizing h0 acc with
  | nil => simp
  | cons t l ih =>
    rw [List.foldl_cons, ih, List.foldl_cons, List.scanl_cons, List.tail_cons]
    cases l <;> simp [List.scanl_cons]

/-- The same for a fold whose state is a pair, pushing its second component. -/
private theorem foldl_push_snd_eq_scanl {β δ γ : Type} (P : β × δ → γ → β × δ) (l : List γ)
    (h0 : β) (d0 : δ) (acc : List δ) :
    l.foldl (fun (p : β × δ × List δ) t =>
        ((P (p.1, p.2.1) t).1, (P (p.1, p.2.1) t).2, (P (p.1, p.2.1) t).2 :: p.2.2)) (h0, d0, acc) =
      ((l.foldl P (h0, d0)).1, (l.foldl P (h0, d0)).2,
        ((l.scanl P (h0, d0)).tail.map Prod.snd).reverse ++ acc) := by
  induction l generalizing h0 d0 acc with
  | nil => simp
  | cons t l ih =>
    rw [List.foldl_cons, ih, List.foldl_cons, List.scanl_cons, List.tail_cons]
    cases l <;> simp [List.scanl_cons]

/-- The first `k + 1` steps of a scan of length `n > k` are those of a scan of length `k + 1`. -/
private theorem take_finRange {k : Nat} (h : k < n) :
    (List.finRange n).take (k + 1) = (List.finRange (k + 1)).map (Fin.castLE h) := by
  apply List.ext_getElem
  · simp
    omega
  · intro i h₁ h₂
    simp

/-- At every scalar, the entry of `scanStates a b x initial` at a step `k` folds the update
`a i * h + b i * x i` over the first `k + 1` steps from `initial`, and is zero past the last
step. -/
theorem scanStates_getD_eq_foldl (a b x : Fin n → α) (initial : α) (k : Nat) :
    (scanStates a b x initial).getD k 0 =
      if h : k < n then
        (List.finRange (k + 1)).foldl (fun state i =>
          a (Fin.castLE h i) * state + b (Fin.castLE h i) * x (Fin.castLE h i)) initial
      else 0 := by
  have hscan : scanStates a b x initial = ((List.finRange n).foldl (fun (p : α × Array α) t =>
      (a t * p.1 + b t * x t, p.2.push (a t * p.1 + b t * x t))) (initial, #[])).2 := by
    rw [scanStates, scalarAffineScan, scanArray, scanArrayFrom, ← Array.foldl_toList,
      Array.toList_ofFn, List.ofFn_eq_map, List.foldl_map]
    rfl
  rw [hscan, foldl_push_eq_scanl (fun h t => a t * h + b t * x t), Array.empty_append,
    Array.getD_eq_getD_getElem?, List.getElem?_toArray]
  split_ifs with h
  · rw [List.getElem?_eq_getElem (by simpa using h), Option.getD_some, List.getElem_tail,
      List.getElem_scanl, take_finRange h, List.foldl_map]
  · rw [List.getElem?_eq_none (by simpa using h), Option.getD_none]

/-- At every scalar, the entry of `scanTangents a b x da db dx initial dinitial` at a step `k`
folds the tangent update over the first `k + 1` steps from `dinitial`, with the state before each
step `i` folded over the first `i` steps, and is zero past the last step. -/
theorem scanTangents_getD_eq_foldl (a b x da db dx : Fin n → α) (initial dinitial : α)
    (k : Nat) :
    (scanTangents a b x da db dx initial dinitial).getD k 0 =
      if h : k < n then
        (List.finRange (k + 1)).foldl (fun tangent i =>
          da (Fin.castLE h i) *
              (List.finRange i.val).foldl (fun state j =>
                a (Fin.castLE (by omega) j) * state +
                  b (Fin.castLE (by omega) j) * x (Fin.castLE (by omega) j)) initial +
            a (Fin.castLE h i) * tangent + db (Fin.castLE h i) * x (Fin.castLE h i) +
            b (Fin.castLE h i) * dx (Fin.castLE h i)) dinitial
      else 0 := by
  let P : α × α → Fin n → α × α := fun q t =>
    (a t * q.1 + b t * x t, da t * q.1 + a t * q.2 + db t * x t + b t * dx t)
  have hfold := foldl_push_snd_eq_scanl P (List.finRange n) initial dinitial []
  have hpair : ∀ (m : Nat) (hm : m ≤ n),
      (List.finRange m).foldl (fun q i => P q (Fin.castLE hm i)) (initial, dinitial) =
        ((List.finRange m).foldl (fun state j =>
            a (Fin.castLE hm j) * state + b (Fin.castLE hm j) * x (Fin.castLE hm j)) initial,
          (List.finRange m).foldl (fun tangent i =>
            da (Fin.castLE hm i) *
                (List.finRange i.val).foldl (fun state j =>
                  a (Fin.castLE (by omega) j) * state +
                    b (Fin.castLE (by omega) j) * x (Fin.castLE (by omega) j)) initial +
              a (Fin.castLE hm i) * tangent + db (Fin.castLE hm i) * x (Fin.castLE hm i) +
              b (Fin.castLE hm i) * dx (Fin.castLE hm i)) dinitial) := by
    intro m hm
    induction m with
    | zero => rfl
    | succ m ih =>
      rw [List.finRange_succ_last, List.foldl_append, List.foldl_map, List.foldl_append,
        List.foldl_map, List.foldl_append, List.foldl_map]
      have ih' := ih (by omega)
      simp only [Fin.castLE_castSucc] at ih' ⊢
      rw [ih']
      rfl
  show (((List.finRange n).foldl (fun (p : α × α × List α) t =>
      ((P (p.1, p.2.1) t).1, (P (p.1, p.2.1) t).2, (P (p.1, p.2.1) t).2 :: p.2.2))
      (initial, dinitial, [])).2.2.reverse).getD k 0 = _
  rw [hfold]
  split_ifs with h
  · rw [List.getD_eq_getElem?_getD, List.reverse_append, List.reverse_nil, List.nil_append,
      List.reverse_reverse, List.getElem?_eq_getElem (by simpa using h), Option.getD_some,
      List.getElem_map, List.getElem_tail, List.getElem_scanl, take_finRange h, List.foldl_map,
      hpair (k + 1) h]
  · rw [List.getD_eq_getElem?_getD, List.getElem?_eq_none (by simpa using h), Option.getD_none]

/-- One step of the adjoint scan of `scanAdjoints a g` at the step `t`. -/
private def adjointStep (a g : Fin n → α) (t : Fin n)
    (acc : Option (Fin n) × α × List α) : Option (Fin n) × α × List α :=
  let adjoint := match acc.1 with
    | none => g t
    | some later => g t + acc.2.1 * a later
  (some t, adjoint, adjoint :: acc.2.2)

/-- The adjoint scan of `scanAdjoints a g` over the steps from `k` on. -/
private def adjointsFrom (a g : Fin n → α) (k : ℕ) : Option (Fin n) × α × List α :=
  ((List.finRange n).drop k).foldr (adjointStep a g) (none, 0, [])

/-- The adjoint states of `scanAdjoints a g` are those of the adjoint scan over every step. -/
private theorem scanAdjoints_eq (a g : Fin n → α) :
    scanAdjoints a g = (adjointsFrom a g 0).2.2 := by
  rw [scanAdjoints, List.foldl_reverse]
  rfl

/-- Before the last step, the adjoint scan from `k` is the adjoint step at `k` after the adjoint
scan from `k + 1`. -/
private theorem adjointsFrom_of_lt (a g : Fin n → α) {k : ℕ} (hk : k < n) :
    adjointsFrom a g k = adjointStep a g ⟨k, hk⟩ (adjointsFrom a g (k + 1)) := by
  rw [adjointsFrom, List.drop_eq_getElem_cons (by simpa using hk), List.foldr_cons,
    List.getElem_finRange]
  rfl

/-- The adjoint scan over the steps from `n` on is the empty accumulator. -/
private theorem adjointsFrom_self (a g : Fin n → α) : adjointsFrom a g n = (none, 0, []) := by
  rw [adjointsFrom, List.drop_eq_nil_of_le (by simp)]
  rfl

/-- The adjoint scan from `k` records the step `k` when `k < n` and no step otherwise. -/
private theorem adjointsFrom_fst (a g : Fin n → α) {k : ℕ} (hk : k ≤ n) :
    (adjointsFrom a g k).1 = if h : k < n then some ⟨k, h⟩ else none := by
  rcases Nat.lt_or_eq_of_le hk with h | rfl
  · rw [adjointsFrom_of_lt a g h, dite_eq_left h]
    rfl
  · rw [adjointsFrom_self, dite_eq_right (lt_irrefl _)]

/-- The entry `t` of the adjoint states of the scan from `k` is the first adjoint state of the
scan from `k + t`. -/
private theorem getD_adjointsFrom (a g : Fin n → α) (k t : ℕ) (h : k + t ≤ n) :
    (adjointsFrom a g k).2.2.getD t 0 = (adjointsFrom a g (k + t)).2.2.getD 0 0 := by
  induction t generalizing k with
  | zero => rfl
  | succ t ih =>
    rw [adjointsFrom_of_lt a g (by omega : k < n), show k + (t + 1) = k + 1 + t by omega,
      ← ih (k + 1) (by omega)]
    simp only [adjointStep, List.getD_cons_succ]

/-- The first of the adjoint states of the scan from `k` is its current adjoint state. -/
private theorem getD_zero_adjointsFrom (a g : Fin n → α) {k : ℕ} (hk : k ≤ n) :
    (adjointsFrom a g k).2.2.getD 0 0 = (adjointsFrom a g k).2.1 := by
  rcases Nat.lt_or_eq_of_le hk with h | rfl
  · rw [adjointsFrom_of_lt a g h]
    simp only [adjointStep, List.getD_cons_zero]
  · rw [adjointsFrom_self]
    rfl

/-- The adjoint scan from `k` has one adjoint state for each step from `k` on. -/
private theorem length_adjointsFrom (a g : Fin n → α) (k : ℕ) :
    (adjointsFrom a g k).2.2.length = n - k := by
  have hlength : ∀ l : List (Fin n), (l.foldr (adjointStep a g) (none, 0, [])).2.2.length =
      l.length := by
    intro l
    induction l with
    | nil => rfl
    | cons t l ih => simp only [List.foldr_cons, adjointStep, List.length_cons, ih]
  rw [adjointsFrom, hlength, List.length_drop, List.length_finRange]

/-- At every scalar, the entry of `scanAdjoints a g` at a step `t` before the last is
`g t + λ (t + 1) * a (t + 1)` with the entry `λ (t + 1)` after it, and at the last step it is
`g t`. -/
theorem scanAdjoints_getD_succ (a g : Fin n → α) {t : ℕ} (ht : t < n) :
    (scanAdjoints a g).getD t 0 =
      if h : t + 1 < n then g ⟨t, ht⟩ + (scanAdjoints a g).getD (t + 1) 0 * a ⟨t + 1, h⟩
      else g ⟨t, ht⟩ := by
  have hget : ∀ k ≤ n, (scanAdjoints a g).getD k 0 = (adjointsFrom a g k).2.1 := fun k hk => by
    rw [scanAdjoints_eq, getD_adjointsFrom a g 0 k (by omega), Nat.zero_add,
      getD_zero_adjointsFrom a g hk]
  rw [hget t ht.le, hget (t + 1) (by omega), adjointsFrom_of_lt a g ht]
  simp only [adjointStep]
  rw [adjointsFrom_fst a g (by omega : t + 1 ≤ n)]
  split_ifs <;> rfl

/-- At every scalar, the entry of `scanAdjoints a g` at a step `k` folds the adjoint recurrence
`λ ↦ g j + λ * a (j + 1)` down from `g (n - 1)` at the last step over the steps `j` from `n - 2`
to `k`, and is zero past the last step. -/
theorem scanAdjoints_getD_eq_foldl (a g : Fin n → α) (k : Nat) :
    (scanAdjoints a g).getD k 0 =
      if h : k < n then
        (List.finRange (n - 1 - k)).foldl (fun adjoint j =>
          g ⟨n - 2 - j.val, by omega⟩ + adjoint * a ⟨n - 1 - j.val, by omega⟩)
          (g ⟨n - 1, by omega⟩)
      else 0 := by
  have hfold : ∀ (m : Nat) (hm : m < n),
      (List.finRange m).foldl (fun adjoint j =>
          g ⟨n - 2 - j.val, by omega⟩ + adjoint * a ⟨n - 1 - j.val, by omega⟩)
          (g ⟨n - 1, by omega⟩) = (scanAdjoints a g).getD (n - 1 - m) 0 := by
    intro m hm
    induction m with
    | zero =>
      rw [scanAdjoints_getD_succ a g (by omega), dite_eq_right (by omega)]
      rfl
    | succ m ih =>
      rw [List.finRange_succ_last, List.foldl_append, List.foldl_map]
      simp only [Fin.val_castSucc]
      rw [ih (by omega), List.foldl_cons, List.foldl_nil,
        scanAdjoints_getD_succ a g (by omega : n - 1 - (m + 1) < n), dite_eq_left (by omega)]
      simp only [Fin.val_last]
      have h₁ : n - 1 - (m + 1) + 1 = n - 1 - m := by omega
      have h₂ : n - 2 - m = n - 1 - (m + 1) := by omega
      congr 2 <;> simp only [h₁, h₂]
  split_ifs with h
  · rw [hfold (n - 1 - k) (by omega), show n - 1 - (n - 1 - k) = k by omega]
  · rw [List.getD_eq_getElem?_getD, List.getElem?_eq_none, Option.getD_none]
    rw [scanAdjoints_eq, length_adjointsFrom]
    omega

end TorchLean.StateSpace
