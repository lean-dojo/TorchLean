/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Mathlib.Data.List.Fold
public import Mathlib.Algebra.BigOperators.Group.Finset.Defs
public import Mathlib.Data.Fintype.Basic
public import Mathlib.Data.Finset.Lattice.Fold
import all Batteries.Data.List.Basic

/-!
# Lemmas about list folds, `mapM`, chunks and array prefixes

Generic lemmas about left folds over lists. A fold with `max` is bounded by any common upper bound,
dominates its initial accumulator and every visited value, and returns one of these values. Over a
list with the elements of a nonempty `Finset`, from an accumulator at most their `Finset.sup'`, it
is that `Finset.sup'`. A fold with `+` adds the sum of the terms to its initial accumulator, and
over `List.finRange n` in a commutative monoid that sum is the `Finset` sum. A fold over
`List.finRange n` for a positive `n` takes the step at index `0` first and then the others, the
indices `i + 1` for `i : Fin (n - 1)`.

An optional `mapM` over a list `l` keeps the length when it succeeds, and it returns `l'` when `l'`
has the length of `l` and the mapped function gives each entry of `l'` at its position. A successful
`mapM` in `Except` gives a successful optional `mapM`, with the converted results, for every reader
that agrees with it after the conversion. An array whose list is a prefix of another array's list
has the same entries at its indices, and `x` is entry `a.size` of every array whose list has the
list of `a.push x` as a prefix.

For a nonempty `l`, Batteries' `l.toChunks n` is `[l]` when `n = 0` and otherwise the first `n`
entries followed by the chunks of the rest. The chunks concatenate to `l`, and for `n > 0` each has
at most `n` entries and there are `⌈l.length / n⌉` of them.
-/

@[expose] public section

universe u v w x

section
open List
namespace TorchLean.List

/--
A left fold of `max` is at most `eps` when its initial accumulator and every `f i` are.
-/
theorem foldl_max_le_of_le {ι β : Type*} [LinearOrder β] (l : List ι) (f : ι → β) {acc eps : β}
    (hacc : acc ≤ eps) (hf : ∀ i ∈ l, f i ≤ eps) :
    l.foldl (fun a i => max a (f i)) acc ≤ eps := by
  exact List.foldlRecOn (motive := fun a => a ≤ eps) l _ hacc
    fun _ h i hi => max_le h (hf i hi)

/--
A left fold of `max` is at least its initial accumulator.
-/
theorem le_foldl_max_init {ι β : Type*} [LinearOrder β] (l : List ι) (f : ι → β) (acc : β) :
    acc ≤ l.foldl (fun a i => max a (f i)) acc := by
  exact List.foldlRecOn (motive := fun a => acc ≤ a) l _ (le_refl acc)
    fun a h i _ => h.trans (le_max_left a (f i))

/--
A left fold of `max` over `l` is at least `f i` for every `i ∈ l`.
-/
theorem le_foldl_max_of_mem {ι β : Type*} [LinearOrder β] (l : List ι) (f : ι → β) {acc : β} {i : ι}
    (hi : i ∈ l) :
    f i ≤ l.foldl (fun a j => max a (f j)) acc := by
  induction l generalizing acc with
  | nil =>
      cases hi
  | cons hd tl ih =>
      rcases (List.mem_cons.1 hi) with rfl | hiTail
      · have h1 : f i ≤ max acc (f i) := le_max_right _ _
        have h2 : max acc (f i) ≤ tl.foldl (fun a j => max a (f j)) (max acc (f i)) :=
          le_foldl_max_init tl f (max acc (f i))
        simpa [List.foldl] using le_trans h1 h2
      · simpa [List.foldl] using ih (acc := max acc (f hd)) hiTail

/-- A left fold of `max` returns its initial accumulator or one of the values `f i` it visits.
When the accumulator is itself one of the values, as the first logit is in stable softmax, the
maximum is attained, so one max-shifted exponential is `exp 0 = 1`. -/
theorem foldl_max_eq_init_or_mem {ι β : Type*} [LinearOrder β] (l : List ι) (f : ι → β) (acc : β) :
    l.foldl (fun a i => max a (f i)) acc = acc ∨
      ∃ i ∈ l, l.foldl (fun a j => max a (f j)) acc = f i := by
  induction l generalizing acc with
  | nil => simp
  | cons hd tl ih =>
      rcases ih (acc := max acc (f hd)) with hinit | ⟨i, hi, hvalue⟩
      · by_cases h : acc ≤ f hd
        · right
          refine ⟨hd, by simp, ?_⟩
          simpa [List.foldl, max_eq_right h] using hinit
        · left
          have hle : f hd ≤ acc := le_of_not_ge h
          simpa [List.foldl, max_eq_left hle] using hinit
      · right
        refine ⟨i, by simp [hi], ?_⟩
        simpa [List.foldl] using hvalue

/-- A left fold of `max` over a list with the elements of a nonempty finset `s`, from an
accumulator at most `s.sup' hs f`, is `s.sup' hs f`. -/
theorem foldl_max_eq_sup' {ι β : Type*} [LinearOrder β] (l : List ι) {s : Finset ι}
    (hs : s.Nonempty) (f : ι → β) {acc : β} (hl : ∀ i, i ∈ l ↔ i ∈ s)
    (hacc : acc ≤ s.sup' hs f) :
    l.foldl (fun a i => max a (f i)) acc = s.sup' hs f := by
  refine le_antisymm (foldl_max_le_of_le l f hacc fun i hi => Finset.le_sup' f ((hl i).1 hi)) ?_
  obtain ⟨i, hi, heq⟩ := Finset.exists_mem_eq_sup' hs f
  exact heq ▸ le_foldl_max_of_mem l f ((hl i).2 hi)

/-- In an additive monoid, a left fold of additions from `a` adds the sum of the terms; the order
of the terms is kept, so no commutativity is needed. -/
theorem foldl_add_eq_add_sum_map {ι β : Type*} [AddMonoid β] (f : ι → β) :
    ∀ (l : List ι) (a : β), l.foldl (fun acc e => acc + f e) a = a + (l.map f).sum
  | [], a => by simp
  | e :: l, a => by
      rw [List.foldl_cons, foldl_add_eq_add_sum_map f l, List.map_cons, List.sum_cons, add_assoc]

/-- In an additive commutative monoid, a left fold of `s + f i` over `List.finRange n` from `acc`
equals `acc + ∑ i, f i`. -/
theorem finRange_foldl_add_eq_add_sum {β : Type v} [AddCommMonoid β] {n : Nat}
    (f : Fin n → β) (acc : β) :
    (List.finRange n).foldl (fun s i => s + f i) acc =
      acc + (Finset.univ : Finset (Fin n)).sum f := by
  simpa only [List.foldl_map, add_zero, List.sum_eq_foldl, Finset.sum, Finset.val_univ_fin,
    Multiset.map_coe, Multiset.sum_coe] using
    List.foldl_assoc (op := (· + ·)) (ha := ⟨add_assoc⟩) (l := (List.finRange n).map f)
      (a₁ := acc) (a₂ := 0)

/-- A left fold over `finRange n` that adds `f i` exactly when `p i` holds adds the sum of the
guarded terms to the initial value. -/
theorem finRange_foldl_ite_add_eq_add_sum {β : Type v} [AddCommMonoid β] {n : Nat}
    (p : Fin n → Prop) [DecidablePred p] (f : Fin n → β) (acc : β) :
    (List.finRange n).foldl (fun s i => if p i then s + f i else s) acc =
      acc + ∑ i, if p i then f i else 0 := by
  have h : (fun (s : β) (i : Fin n) => if p i then s + f i else s) =
      fun s i => s + if p i then f i else 0 := by
    funext s i
    by_cases hi : p i
    · rw [ite_eq_left hi, ite_eq_left hi]
    · rw [ite_eq_right hi, ite_eq_right hi, add_zero]
  rw [h, finRange_foldl_add_eq_add_sum]

/-- Over a positive count `n`, a left fold over `List.finRange n` takes the step at index `0` and
then the steps at the indices `i + 1` for `i : Fin (n - 1)`. -/
theorem foldl_finRange_of_pos {β : Type*} {n : Nat} (hn : 0 < n) (f : β → Fin n → β)
    (start : β) :
    (List.finRange n).foldl f start =
      (List.finRange (n - 1)).foldl
        (fun acc (i : Fin (n - 1)) => f acc ⟨i + 1, Nat.add_lt_of_lt_sub i.2⟩)
        (f start ⟨0, hn⟩) := by
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
  rw [List.finRange_succ, List.foldl_cons, List.foldl_map]
  rfl

/-- If `R 0 a b` holds and step `j` of the two folds takes `R j` to `R (j + 1)`, then the two left
folds over `List.finRange n` end in `R n`. A single fold is the case of a constant second one. -/
theorem foldl_finRange_rel {σ τ : Type*} {n : Nat} (R : Nat → σ → τ → Prop)
    {f : σ → Fin n → σ} {g : τ → Fin n → τ} {a : σ} {b : τ} (h0 : R 0 a b)
    (hstep : ∀ (j : Fin n) x y, R j.val x y → R (j.val + 1) (f x j) (g y j)) :
    R n ((List.finRange n).foldl f a) ((List.finRange n).foldl g b) := by
  induction n with
  | zero => simpa using h0
  | succ n ih =>
    rw [List.finRange_succ_last, List.foldl_append, List.foldl_append, List.foldl_map,
      List.foldl_map]
    exact hstep (Fin.last n) _ _ (ih (fun j x y h => hstep j.castSucc x y h))

/-- Two folds over the indices below equal bounds agree when their steps agree at indices with
equal values. -/
theorem foldl_finRange_cast {β : Type} {m n : Nat} (h : m = n) (f : β → Fin m → β)
    (g : β → Fin n → β) (hfg : ∀ a i, f a i = g a (Fin.cast h i)) (b : β) :
    (List.finRange m).foldl f b = (List.finRange n).foldl g b := by
  subst h
  have : f = g := funext fun a => funext fun i => hfg a i
  rw [this]

/-- A successful list `mapM` in `Except` is a successful optional `mapM` of any reader that agrees
with it, after a conversion, on the successes of the list's entries. -/
theorem mapM_option_of_except {ε : Type u} {β : Type v} {γ : Type w} {δ : Type x}
    {check : β → Except ε γ}
    {read : β → Option δ} {convert : γ → δ} :
    ∀ {l : List β} {r : List γ}, (∀ x ∈ l, ∀ y, check x = .ok y → read x = some (convert y)) →
      l.mapM check = .ok r → l.mapM read = some (r.map convert)
  | [], r, _, h => by
      simp only [List.mapM_nil, pure, Except.pure, Except.ok.injEq] at h
      subst h; rfl
  | x :: xs, r, hread, h => by
      rw [List.mapM_cons] at h
      cases hx : check x with
      | error e => simp [hx, bind, Except.bind] at h
      | ok y =>
        cases hxs : xs.mapM check with
        | error e => simp [hx, hxs, bind, Except.bind] at h
        | ok ys =>
          simp only [hx, hxs, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at h
          subst h
          rw [List.mapM_cons, hread x (by simp) y hx,
            TorchLean.List.mapM_option_of_except (fun z hz => hread z (by simp [hz])) hxs]
          rfl

/-- A successful optional `mapM` keeps the length. -/
theorem mapM_some_length {β : Type v} {γ : Type w} {f : β → Option γ} :
    ∀ {l : List β} {l' : List γ}, l.mapM f = some l' → l'.length = l.length
  | [], l', h => by
      simp only [List.mapM_nil, pure, Option.some.injEq] at h
      subst h; rfl
  | x :: xs, l', h => by
      simp only [List.mapM_cons, Option.bind_eq_bind, Option.bind_eq_some_iff, pure,
        Option.some.injEq] at h
      obtain ⟨y, -, ys, hys, rfl⟩ := h
      simp [TorchLean.List.mapM_some_length hys]

/-- An optional `mapM` succeeds with `l'` when it gives each entry of `l'` at its position. -/
theorem mapM_some_of_getElem {β : Type v} {γ : Type w} {f : β → Option γ} :
    ∀ {l : List β} {l' : List γ}, l.length = l'.length →
      (∀ m (hm : m < l.length), f l[m] = l'[m]?) → l.mapM f = some l'
  | [], [], _, _ => rfl
  | [], _ :: _, hlen, _ => by simp at hlen
  | _ :: _, [], hlen, _ => by simp at hlen
  | x :: xs, y :: ys, hlen, h => by
      have h0 : f x = some y := h 0 (by simp)
      have hrest := TorchLean.List.mapM_some_of_getElem (f := f) (l := xs) (l' := ys)
          (by simpa using hlen)
        (fun m hm => h (m + 1) (by simp; omega))
      rw [List.mapM_cons, h0, hrest]
      rfl

/-- The loop of `toChunks n` with the chunk `acc₁` in progress and the finished chunks `acc₂` fills
`acc₁` up to `n` entries and continues with the chunks of the rest. -/
private theorem toChunks_go {β : Type v} {n : Nat} (hn : 0 < n) :
    ∀ (l : List β) (acc₁ : Array β) (acc₂ : Array (List β)), 0 < acc₁.size → acc₁.size ≤ n →
      List.toChunks.go n l acc₁ acc₂ =
        acc₂.toList ++ (acc₁.toList ++ l.take (n - acc₁.size)) ::
          List.toChunks n (l.drop (n - acc₁.size))
  | [], acc₁, acc₂, _, _ => by simp [List.toChunks.go, List.toChunks]
  | x :: xs, acc₁, acc₂, h0, hle => by
      obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
      unfold List.toChunks.go
      by_cases hsize : acc₁.size = m + 1
      · rw [ite_eq_left (by simp [hsize]), TorchLean.List.toChunks_go hn xs _ _ (by simp) (by simp)]
        simp [hsize, List.toChunks, TorchLean.List.toChunks_go hn xs #[x] #[] (by simp) (by simp)]
      · rw [ite_eq_right (by simpa using hsize),
          TorchLean.List.toChunks_go hn xs _ _ (by simp) (by simp; omega)]
        have hk : m + 1 - acc₁.size = (m + 1 - (acc₁.size + 1)) + 1 := by omega
        simp [hk]

/-- `l.toChunks n` is empty for the empty list, `[l]` for `n = 0`, and otherwise the first `n`
entries followed by the chunks of the rest. -/
theorem toChunks_eq_ite {β : Type v} (n : Nat) (l : List β) :
    l.toChunks n =
      if l = [] then [] else if n = 0 then [l] else l.take n :: (l.drop n).toChunks n := by
  match n, l with
  | _, [] => simp [List.toChunks]
  | 0, x :: xs => simp [List.toChunks]
  | m + 1, x :: xs =>
      simp only [List.toChunks, reduceCtorEq, ite_false, Nat.add_one_ne_zero]
      rw [toChunks_go (Nat.succ_pos m) xs #[x] #[] (by simp) (by simp)]
      simp [List.toChunks]

/-- The chunks concatenate to the list. -/
theorem flatten_toChunks {β : Type v} (n : Nat) (l : List β) :
    (l.toChunks n).flatten = l := by
  induction l using WellFounded.induction (r := InvImage (· < ·) List.length)
    (InvImage.wf _ Nat.lt_wfRel.wf) with
  | h l ih =>
    rw [toChunks_eq_ite]
    split_ifs with hl hn
    · simp [hl]
    · simp
    · have : 0 < l.length := List.length_pos_iff.mpr hl
      rw [List.flatten_cons, ih (l.drop n) (by simp only [InvImage, List.length_drop]; omega),
        List.take_append_drop]

/-- For `n > 0` every chunk has at most `n` entries. -/
theorem length_le_of_mem_toChunks {β : Type v} {n : Nat} (hn : 0 < n) (l : List β) :
    ∀ chunk ∈ l.toChunks n, chunk.length ≤ n := by
  induction l using WellFounded.induction (r := InvImage (· < ·) List.length)
    (InvImage.wf _ Nat.lt_wfRel.wf) with
  | h l ih =>
    rw [toChunks_eq_ite]
    split_ifs with hl hn'
    · simp
    · omega
    · intro chunk hchunk
      rcases List.mem_cons.mp hchunk with rfl | hchunk
      · simp
      · have : 0 < l.length := List.length_pos_iff.mpr hl
        exact ih (l.drop n) (by simp only [InvImage, List.length_drop]; omega) chunk hchunk

/-- For `n > 0` a list of `m` entries has `⌈m / n⌉` chunks. -/
theorem length_toChunks {β : Type v} {n : Nat} (hn : 0 < n) (l : List β) :
    (l.toChunks n).length = (l.length + n - 1) / n := by
  induction l using WellFounded.induction (r := InvImage (· < ·) List.length)
    (InvImage.wf _ Nat.lt_wfRel.wf) with
  | h l ih =>
    rw [toChunks_eq_ite]
    split_ifs with hl hn'
    · subst hl
      simp only [List.length_nil, List.length_nil, Nat.zero_add]
      exact (Nat.div_eq_of_lt (by omega)).symm
    · omega
    · have hpos : 0 < l.length := List.length_pos_iff.mpr hl
      rw [List.length_cons, ih (l.drop n) (by simp only [InvImage, List.length_drop]; omega),
        List.length_drop]
      rcases Nat.lt_or_ge l.length n with hlt | hge
      · rw [Nat.sub_eq_zero_of_le hlt.le, Nat.zero_add, Nat.div_eq_of_lt (by omega)]
        exact (Nat.div_eq_of_lt_le (by omega) (by omega)).symm
      · have : l.length + n - 1 = l.length - n + n - 1 + n := by omega
        rw [this, Nat.add_div_right _ hn]

end TorchLean.List
end

namespace TorchLean.Array

/-- An entry of an array whose list is a prefix of another's is the other's entry. -/
theorem getElem?_of_toList_prefix {β : Type v} {a b : Array β} (h : a.toList <+: b.toList)
    {j : Nat} {x : β} (hx : a[j]? = some x) : b[j]? = some x := by
  have hj : j < a.toList.length := by simpa using (Array.getElem?_eq_some_iff.mp hx).1
  obtain ⟨t, ht⟩ := h
  rw [← Array.getElem?_toList] at hx ⊢
  rw [← ht, List.getElem?_append_left hj]
  exact hx

/-- The entry an array push appends is the entry at its index in any extension. -/
theorem getElem?_of_push_toList_prefix {β : Type v} {a b : Array β} {x : β}
    (h : (a.push x).toList <+: b.toList) : b[a.size]? = some x := by
  obtain ⟨t, ht⟩ := h
  rw [← Array.getElem?_toList, ← ht]
  simp

end TorchLean.Array
