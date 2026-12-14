/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Std.Data.HashSet.Lemmas

/-!
# Deciding `List.Nodup` in linear time

`nodupB l` decides `l.Nodup` in one pass with a hash set of the entries seen, so in time linear in
the length of `l`; the `Decidable` instance of `List.Nodup` compares every pair. `nodupB_iff`
proves it equal to `List.Nodup` for every type with a lawful `BEq` and a lawful `Hashable`.

The kernel cannot evaluate a hash, so a proof of `l.Nodup` by `decide +kernel` goes through the
pairwise instance. `nodupKeys key l` is a check the kernel evaluates in `O(n log n)` comparisons of
natural numbers: it maps each entry once to a number by `key`, sorts the numbers by merging
(`Keys.sort`) and checks that they strictly increase. For every `key`, `nodup_of_nodupKeys` proves
`l.Nodup` from a `true` check, and for an injective `key` every list without repeats passes
(`nodupKeys_of_nodup`). `stringKey`, the UTF-8 bytes of a string as digits in base 257, is injective
(`stringKey_injective`), so `nodup_of_nodupKeys stringKey (by decide +kernel)` proves a written
list of distinct strings distinct.
-/

@[expose] public section

universe u

namespace TorchLean.List

/-- Whether no entry of `l` appears twice, in one pass with a hash set of the entries seen. -/
def nodupB {β : Type u} [BEq β] [Hashable β] (l : List β) : Bool := go ∅ l
where
  /-- No entry of the list appears twice, and none is in `seen`. -/
  go (seen : Std.HashSet β) : List β → Bool
    | [] => true
    | x :: xs =>
      let r := seen.containsThenInsert x
      !r.1 && go r.2 xs

/-- `nodupB` decides `List.Nodup`: by induction, the loop from `seen` accepts exactly a list without
repeats none of whose entries is in `seen`. -/
theorem nodupB_iff {β : Type u} [BEq β] [LawfulBEq β] [Hashable β] [LawfulHashable β]
    {l : List β} : nodupB l = true ↔ l.Nodup := by
  have go : ∀ (seen : Std.HashSet β) (l : List β),
      nodupB.go seen l = true ↔ l.Nodup ∧ ∀ x ∈ l, seen.contains x = false := by
    intro seen l
    induction l generalizing seen with
    | nil => simp [nodupB.go]
    | cons x xs ih =>
      simp only [nodupB.go, Std.HashSet.containsThenInsert_fst, Std.HashSet.containsThenInsert_snd,
        Bool.and_eq_true, Bool.not_eq_eq_eq_not, Bool.not_true, ih,
        List.nodup_cons, List.mem_cons, forall_eq_or_imp, Std.HashSet.contains_insert,
        Bool.or_eq_false_iff, beq_eq_false_iff_ne]
      constructor
      · rintro ⟨h1, h2, h3⟩
        exact ⟨⟨fun hx => (h3 x hx).1 rfl, h2⟩, h1, fun y hy => (h3 y hy).2⟩
      · rintro ⟨⟨h1, h2⟩, h3, h4⟩
        exact ⟨h3, h2, fun y hy => ⟨fun h => h1 (h ▸ hy), h4 y hy⟩⟩
  rw [nodupB, go]
  simp

/-! ## A check the kernel evaluates -/

namespace Keys

/-- `x :: xs` merged with `ys`, where `rest` merges `xs` with a list: the inner loop of `merge`. -/
def mergeCons (x : Nat) (xs : List Nat) (rest : List Nat → List Nat) : List Nat → List Nat
  | [] => x :: xs
  | y :: ys => if x ≤ y then x :: rest (y :: ys) else y :: mergeCons x xs rest ys

/-- Core's `List.merge` of two lists of naturals (`merge_eq`) by structural recursion on both
lists, which the kernel unfolds one entry at a time; core's definition recurses on the sum of the
lengths. -/
def merge : List Nat → List Nat → List Nat
  | [], ys => ys
  | x :: xs, ys => mergeCons x xs (merge xs) ys

/-- Merge the lists in consecutive pairs; a last list without a partner stays as it is. -/
def mergePairs : List (List Nat) → List (List Nat)
  | a :: b :: rest => merge a b :: mergePairs rest
  | l => l

/-- Merge pairs `fuel` times or until one list is left; with fuel at least the number of lists
less one, one list is left. -/
def mergeAll : Nat → List (List Nat) → List Nat
  | _, [] => []
  | _, [a] => a
  | 0, l => l.flatten
  | fuel + 1, l => mergeAll fuel (mergePairs l)

/-- Bottom-up merge sort: `n` lists of one entry, merged in `⌈log₂ n⌉` rounds of pairs. -/
def sort (l : List Nat) : List Nat := mergeAll l.length (l.map fun x => [x])

/-- Whether each entry is smaller than the next. -/
def increasing : List Nat → Bool
  | x :: y :: rest => Nat.blt x y && increasing (y :: rest)
  | _ => true

/-- `mergeCons x xs rest` is core's merge of `x :: xs` when `rest` merges `xs` with every list. -/
theorem mergeCons_eq (x : Nat) (xs : List Nat) {rest : List Nat → List Nat}
    (hrest : ∀ ys, rest ys = xs.merge ys) : ∀ ys, mergeCons x xs rest ys = (x :: xs).merge ys
  | [] => by simp [mergeCons]
  | y :: ys => by
    rw [mergeCons, List.cons_merge_cons, hrest, mergeCons_eq x xs hrest ys]
    simp

/-- `merge` is core's `List.merge` at `≤`. -/
theorem merge_eq : ∀ xs ys : List Nat, merge xs ys = xs.merge ys
  | [], _ => by simp [merge]
  | x :: xs, ys => mergeCons_eq x xs (merge_eq xs) ys

/-- Merging in pairs keeps the entries of all the lists, up to order. -/
theorem perm_mergePairs : ∀ l : List (List Nat), (mergePairs l).flatten.Perm l.flatten
  | [] => by simp [mergePairs]
  | [_] => by simp [mergePairs]
  | a :: b :: rest => by
    simp only [mergePairs, List.flatten_cons, ← List.append_assoc, merge_eq]
    exact List.Perm.append (List.merge_perm_append _) (perm_mergePairs rest)

/-- `mergeAll` keeps the entries of all the lists, up to order, at every fuel. -/
theorem perm_mergeAll : ∀ (fuel : Nat) (l : List (List Nat)), (mergeAll fuel l).Perm l.flatten
  | _, [] => by simp [mergeAll]
  | _, [_] => by simp [mergeAll]
  | 0, _ :: _ :: _ => by simp [mergeAll]
  | fuel + 1, a :: b :: rest => by
    simp only [mergeAll]
    exact (perm_mergeAll fuel _).trans (perm_mergePairs _)

/-- `sort l` is a permutation of `l`. -/
theorem perm_sort (l : List Nat) : (sort l).Perm l :=
  (perm_mergeAll _ _).trans (List.Perm.of_eq (by induction l <;> simp_all))

/-- Merging sorted lists in pairs gives sorted lists. -/
theorem sorted_mergePairs : ∀ l : List (List Nat), (∀ a ∈ l, a.Pairwise (· ≤ ·)) →
    ∀ a ∈ mergePairs l, a.Pairwise (· ≤ ·)
  | [], _ => by simp [mergePairs]
  | [_], h => by simpa [mergePairs] using h
  | a :: b :: rest, h => by
    simp only [mergePairs, List.mem_cons, forall_eq_or_imp] at h ⊢
    refine ⟨?_, sorted_mergePairs rest h.2.2⟩
    rw [merge_eq]
    have := List.pairwise_merge (le := fun a b => decide (a ≤ b))
      (fun _ _ _ hab hbc => by simp only [decide_eq_true_eq] at *; omega)
      (fun a b => by simpa using Nat.le_total a b) a b
      (h.1.imp fun hab => by simpa using hab) (h.2.1.imp fun hab => by simpa using hab)
    exact this.imp fun hab => by simpa using hab

/-- Merging in pairs halves the number of lists, rounding up. -/
theorem length_mergePairs : ∀ l : List (List Nat), (mergePairs l).length = (l.length + 1) / 2
  | [] => rfl
  | [_] => by simp [mergePairs]
  | _ :: _ :: rest => by
    simp only [mergePairs, List.length_cons, length_mergePairs rest]
    omega

/-- With fuel at least the number of lists less one, `mergeAll` of sorted lists is sorted. -/
theorem sorted_mergeAll : ∀ (fuel : Nat) (l : List (List Nat)), l.length ≤ fuel + 1 →
    (∀ a ∈ l, a.Pairwise (· ≤ ·)) → (mergeAll fuel l).Pairwise (· ≤ ·)
  | _, [], _, _ => by simp [mergeAll]
  | _, [a], _, h => by simpa [mergeAll] using h
  | 0, _ :: _ :: _, hl, _ => by simp at hl
  | fuel + 1, a :: b :: rest, hl, h => by
    simp only [mergeAll]
    refine sorted_mergeAll fuel _ ?_ (sorted_mergePairs _ h)
    rw [length_mergePairs]
    simp only [List.length_cons] at hl ⊢
    omega

/-- `sort l` is increasing. -/
theorem sorted_sort (l : List Nat) : (sort l).Pairwise (· ≤ ·) :=
  sorted_mergeAll _ _ (by simp) (by simp)

/-- `increasing` decides that each entry is below every later one. -/
theorem increasing_eq : ∀ l : List Nat, increasing l = decide (l.Pairwise (· < ·))
  | [] => by simp [increasing]
  | [_] => by simp [increasing]
  | x :: y :: rest => by
    rw [increasing, increasing_eq (y :: rest)]
    refine Bool.eq_iff_iff.2 ?_
    simp only [Bool.and_eq_true, Nat.blt_eq, decide_eq_true_eq]
    constructor
    · rintro ⟨hxy, hrest⟩
      refine List.pairwise_cons.2 ⟨fun z hz => ?_, hrest⟩
      rcases List.mem_cons.1 hz with rfl | hz
      · exact hxy
      · exact Nat.lt_trans hxy ((List.pairwise_cons.1 hrest).1 z hz)
    · intro h
      exact ⟨(List.pairwise_cons.1 h).1 y List.mem_cons_self, (List.pairwise_cons.1 h).2⟩

end Keys

/-- Whether the numbers `key x` of the entries of `l` are distinct: sorted by merging, they strictly
increase. The kernel evaluates it in `O(n log n)` comparisons of natural numbers and `n` calls of
`key`. -/
def nodupKeys {β : Type u} (key : β → Nat) (l : List β) : Bool :=
  Keys.increasing (Keys.sort (l.map key))

/-- Distinct keys give distinct entries, for every `key`. -/
theorem nodup_of_nodupKeys {β : Type u} (key : β → Nat) {l : List β}
    (h : nodupKeys key l = true) : l.Nodup := by
  rw [nodupKeys, Keys.increasing_eq, decide_eq_true_eq] at h
  have hkeys : (l.map key).Nodup := (Keys.perm_sort _).nodup_iff.1 (h.imp Nat.ne_of_lt)
  exact hkeys.of_map key fun _ _ hne heq => hne (congrArg key heq)

/-- For an injective `key`, the check accepts every list without repeats, so with
`nodup_of_nodupKeys` it decides `List.Nodup`. -/
theorem nodupKeys_of_nodup {β : Type u} {key : β → Nat} (hkey : Function.Injective key)
    {l : List β} (h : l.Nodup) : nodupKeys key l = true := by
  have hkeys : (Keys.sort (l.map key)).Nodup :=
    (Keys.perm_sort _).nodup_iff.2 (h.map key fun _ _ hne heq => hne (hkey heq))
  rw [nodupKeys, Keys.increasing_eq, decide_eq_true_eq]
  exact (List.pairwise_and_iff.2 ⟨Keys.sorted_sort _, hkeys⟩).imp
    fun ⟨hle, hne⟩ => Nat.lt_of_le_of_ne hle hne

/-- A list of bytes as a natural number: the bytes plus one are its digits in base 257, the first
byte the least significant, so distinct lists give distinct numbers (`bytesKey_injective`). -/
def bytesKey : List UInt8 → Nat
  | [] => 0
  | b :: bs => b.toNat + 1 + 257 * bytesKey bs

/-- Distinct lists of bytes have distinct keys. -/
theorem bytesKey_injective : Function.Injective bytesKey := by
  intro bs cs h
  induction bs generalizing cs with
  | nil =>
    cases cs with
    | nil => rfl
    | cons c cs => simp only [bytesKey] at h; omega
  | cons b bs ih =>
    cases cs with
    | nil => simp only [bytesKey] at h; omega
    | cons c cs =>
      simp only [bytesKey] at h
      have hb := b.toNat_lt
      have hc := c.toNat_lt
      have hbc : b.toNat = c.toNat := by omega
      rw [UInt8.toNat_inj.1 hbc, ih (cs := cs) (by omega)]

/-- A string as a natural number: `bytesKey` of its UTF-8 bytes. -/
def stringKey (s : String) : Nat := bytesKey s.toByteArray.data.toList

/-- Distinct strings have distinct keys. -/
theorem stringKey_injective : Function.Injective stringKey := fun _ _ h =>
  String.toByteArray_inj.1 (ByteArray.ext (Array.toList_inj.1 (bytesKey_injective h)))

end TorchLean.List
