/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.Op.CertSoundness
public import TorchLean.Verify.CROWN.Op.Certify

/-!
# Interval bound propagation at ℝ and the certificate

At `ℝ`, on a graph without tanh, sigmoid, sine and cosine (`NoBackendEnclosure`), the engine's table
has every box of the certificate (`runIBP_of_certify`). The engine's rules for those four
(`BackendEnclosure`) are the backend's enclosures, while the certificate rule `cert?` keeps endpoint
min-max and clipped midpoints. For every other operator `cert?` is the shared rule `shared?`
(`cert?_eq_shared?`), and `shared?` is monotone: a box it computes on a table is also computed on
every extension of that table (`Extends`, and `shared?_mono`, in `TorchLean.Verify.CROWN.Op.Cert`).
On a graph without those four, each box of the certificate is the engine's box at its node and
encloses the node's flat value in every successful real run whose inputs the seed boxes enclose
(`runIBP_encloses_of_run`).

The engine's table is in general not a certificate (`CertFixpoint` is equality with the certificate
step at every node): it has boxes where the certificate has none, at reshape, softmax or layer
norm and their consumers. On a graph whose every operator has kind `shared` or `unsupported`
(`SharedOnly`), the two tables are equal (`runIBP_eq_certify`), so on a sorted such graph the
engine's table is a certificate (`certFixpoint_runIBP`). Nothing here is about a rounded scalar.
-/

@[expose] public section

namespace TorchLean.CROWN.Op


noncomputable section

/-- No operator node of the graph is tanh, sigmoid, sine or cosine. -/
def NoBackendEnclosure (G : IR.Graph) : Prop :=
  ∀ (id : Nat) (o : IR.Operator) (refs : Array IR.Ref),
    G.nodes[id]? = some (.op o refs) → ¬ BackendEnclosure o

/-- `c'` has every box of `c`, at the same node. -/
def Extends {β : Type} (c c' : Array (Option β)) : Prop :=
  ∀ (j : Nat) (x : β), c[j]? = some (some x) → c'[j]? = some (some x)

/-- An extension `c'` of `c` keeps the box `c` assigns to a reference `r`. -/
theorem Extends.box?_eq_some {β : Type} {c c' : Array (Option β)} (h : Extends c c') {r : IR.Ref}
    {x : β} (hr : box? c r = some x) : box? c' r = some x := by
  unfold box? at hr ⊢
  split at hr
  · rename_i h0
    simp only [h0, ↓reduceIte]
    cases hc : c[r.node]? with
    | none => simp [hc] at hr
    | some y =>
      simp only [hc, Option.join_some] at hr
      subst hr
      simp [h r.node _ hc]
  · cases hr

variable {G : IR.Graph} {P : IR.Payload ℝ}

/-- On a graph without tanh, sigmoid, sine and cosine: if the certificate step on table `c` gives
node `id` the box `B`, the engine's step at ℝ gives `B` on every extension `c'` of `c`. -/
theorem step?_ibp?_of_step?_cert? {seeds : Nat → Option (FlatBox ℝ)}
    (hG : NoBackendEnclosure G)
    {c c' : Array (Option (FlatBox ℝ))} (hc : Extends c c') {id : Nat} {B : FlatBox ℝ}
    (h : step? G P (cert? G P) seeds c id = some B) :
    step? G P (ibp? (α := ℝ) G P) seeds c' id = some B := by
  unfold step? at h ⊢
  obtain ⟨h, hp⟩ := Option.filter_eq_some_iff.mp h
  refine Option.filter_eq_some_iff.mpr ⟨?_, hp⟩
  cases hn : G.nodes[id]? with
  | none => simp [hn] at h
  | some n =>
    rw [hn] at h
    cases n with
    | input _ _ => exact h
    | const _ => exact h
    | op o refs =>
      simp only at h ⊢
      split at h
      · rename_i hall
        obtain ⟨hk, hs⟩ := shared?_of_cert? (hG id o refs hn) h
        simp only [hall, ↓reduceIte, ibp?_eq_shared? hk,
          shared?_mono (fun _ _ _ => hc.box?_eq_some) hs]
      · cases h

/-- Tables computed node by node: if `g c' id` returns every box that `f c id` returns whenever
`c'` extends `c`, then the table of `g` extends the table of `f`. -/
theorem tabulate_extends {β : Type} {f g : Array (Option β) → Nat → Option β}
    (hstep : ∀ (c c' : Array (Option β)) (id : Nat) (x : β), Extends c c' → f c id = some x →
      g c' id = some x) :
    ∀ k, Extends (tabulate f k) (tabulate g k)
  | 0 => fun j x h => by simp [tabulate] at h
  | k + 1 => fun j x h => by
      have ih := tabulate_extends hstep k
      by_cases hj : j < k
      · rw [tabulate_getElem?_of_lt hj (Nat.le_succ k)] at h ⊢
        exact ih j x h
      · by_cases hjk : j = k
        · subst hjk
          rw [tabulate_getElem?_self (Nat.lt_succ_self j), Option.some.injEq] at h ⊢
          exact hstep _ _ j x ih h
        · rw [Array.getElem?_eq_none (by rw [size_tabulate]; omega)] at h
          cases h

/-- At ℝ, on a graph without tanh, sigmoid, sine and cosine, the engine computes the certificate's
box wherever the certificate has one. -/
theorem runIBP_of_certify (seeds : Nat → Option (FlatBox ℝ))
    (hG : NoBackendEnclosure G) :
    Extends (certify G P seeds) (runIBP (α := ℝ) G P seeds) := by
  unfold certify runIBP
  exact tabulate_extends (f := step? G P (cert? G P) seeds)
    (g := step? G P (ibp? (α := ℝ) G P) seeds)
    (fun _ _ id _ hc h => step?_ibp?_of_step?_cert? (id := id) hG hc h) G.nodes.size

/-- At ℝ, on a graph without tanh, sigmoid, sine and cosine, every box `B` of the certificate is
the engine's box at its node. `B` encloses the node's flat value in every successful real run
whose inputs the seed boxes enclose. -/
theorem runIBP_encloses_of_run (seeds : Nat → Option (FlatBox ℝ))
    (inputs : List (ErasedValue ℝ)) (values : Array (List (ErasedValue ℝ)))
    (hG : NoBackendEnclosure G)
    (hin : ∀ id k p, G.nodes[id]? = some (.input k p) → ∀ B, seeds id = some B →
      ∀ x y v, inputs[k]? = some x → p.read x = .ok y → flatOf ⟨p, y⟩ = some v →
        Directed.Encloses B v)
    (hrun : G.run P inputs = .ok values) :
    ∀ id, id < G.nodes.size → ∀ (B : FlatBox ℝ), (certify G P seeds)[id]! = some B →
      (runIBP (α := ℝ) G P seeds)[id]! = some B ∧
        ∀ v, runValue? values id = some v → Directed.Encloses B v := by
  intro id hid B hB
  have hc : (certify G P seeds)[id]? = some (some B) := by
    rw [Array.getElem?_eq_getElem (by simp [certify, size_tabulate, hid])]
    rw [getElem!_pos _ id (by simp [certify, size_tabulate, hid])] at hB
    rw [hB]
  have he := runIBP_of_certify seeds hG id B hc
  have hB' : (runIBP (α := ℝ) G P seeds)[id]! = some B := by
    rw [getElem!_pos _ id (by simp [runIBP, size_tabulate, hid])]
    rw [Array.getElem?_eq_getElem (by simp [runIBP, size_tabulate, hid])] at he
    exact Option.some.inj he
  exact ⟨hB', fun v hv => Directed.encloses_of_step G P P cert?_encloses seeds inputs values
    (Directed.realPayload_self P) hin hrun (certify G P seeds)
    (fun _ hj => by unfold certify; exact ⟨_, tabulate_getElem! hj⟩) id hid B v hB hv⟩

/-- The operators of kind `shared` or `unsupported` in `intervalRule`, at which the engine's rule is
the certificate rule `cert?` (`ibp?_eq_cert?`). At kind `unsupported` neither rule gives a box. -/
def SharedRule (o : IR.Operator) : Prop :=
  (intervalRule o).kind = .shared ∨ (intervalRule o).kind = .unsupported

/-- At every operator node of the graph the engine's rule is the certificate rule (`SharedRule`). -/
def SharedOnly (G : IR.Graph) : Prop :=
  ∀ (id : Nat) (o : IR.Operator) (refs : Array IR.Ref),
    G.nodes[id]? = some (.op o refs) → SharedRule o

/-- At ℝ the engine's rule for an operator of kind `shared` or `unsupported` is the certificate
rule. -/
theorem ibp?_eq_cert? {c : Array (Option (FlatBox ℝ))} {o : IR.Operator}
    {refs : List IR.Ref} (h : SharedRule o) :
    ibp? (α := ℝ) G P c o refs = cert? G P c o refs := by
  rcases h with h | h
  · rw [ibp?_eq_shared? h, cert?_eq_shared? h]
  · simp only [ibp?, cert?, h, readBoxes_none]

/-- On a graph whose every operator has kind `shared` or `unsupported` (`SharedOnly`), the engine's
step at ℝ is the certificate step. -/
theorem step?_ibp?_eq_step?_cert? {seeds : Nat → Option (FlatBox ℝ)} (hG : SharedOnly G)
    (c : Array (Option (FlatBox ℝ))) (id : Nat) :
    step? G P (ibp? (α := ℝ) G P) seeds c id = step? G P (cert? G P) seeds c id := by
  unfold step?
  refine congrArg (Option.filter _) ?_
  cases hn : G.nodes[id]? with
  | none => rfl
  | some n =>
    cases n with
    | input _ _ => rfl
    | const _ => rfl
    | op o refs =>
      simp only
      split
      · exact ibp?_eq_cert? (hG id o refs hn)
      · rfl

/-- On a graph whose every operator has kind `shared` or `unsupported` (`SharedOnly`), the engine's
table at ℝ is the certificate. -/
theorem runIBP_eq_certify (seeds : Nat → Option (FlatBox ℝ)) (hG : SharedOnly G) :
    runIBP (α := ℝ) G P seeds = certify G P seeds := by
  unfold runIBP certify
  congr 1
  funext c id
  exact step?_ibp?_eq_step?_cert? hG c id

/-- On a sorted graph whose every operator has kind `shared` or `unsupported` (`SharedOnly`), the
engine's table at ℝ is a certificate (`CertFixpoint`). -/
theorem certFixpoint_runIBP (seeds : Nat → Option (FlatBox ℝ))
    (htopo : IR.Graph.TopologicallySorted G)
    (hG : SharedOnly G) : CertFixpoint G P seeds (runIBP (α := ℝ) G P seeds) := by
  rw [runIBP_eq_certify seeds hG]
  exact certFixpoint_certify htopo

end

end TorchLean.CROWN.Op
