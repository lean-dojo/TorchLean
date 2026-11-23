/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.Kernel.Expr

/-!
# Structured kernel target

`lower` turns an `Expr` into a `Block` whose primitive operands are atoms (constants and
variables), so every read and every arithmetic step has its own binding and their order is fixed
before CUDA rendering. Branches and loops keep their own blocks, which means lowering can neither
hoist a failing read out of a branch nor reassociate a sequential accumulation.

The atoms `Atom α ν` are the CUDA emitter's too: the target names its variables by their addresses
`Var Γ`, the emitter by its locals, and `Atom.eval_map` proves that renaming keeps values in both.

`Block.eval` specifies blocks independently of `Expr.eval`, and `eval_lower` proves that lowering
keeps results and errors. The theorem is about this representation: NVIDIA's compiler and the
execution of rendered text are outside it.
-/

@[expose] public section

namespace TorchLean.UInt64

/-- Incrementing below an unsigned loop bound cannot wrap, even at the largest bound. -/
theorem toNat_add_one_of_lt {i count : UInt64} (h : i < count) :
    (i + 1).toNat = i.toNat + 1 := by
  rw [UInt64.toNat_add, UInt64.toNat_one, Nat.mod_eq_of_lt]
  have hi := UInt64.lt_iff_toNat_lt.mp h
  have hc := UInt64.toNat_lt count
  omega

end TorchLean.UInt64

namespace TorchLean.Kernel

/-- Constants and typed local variables, with no effects or arithmetic. A variable of type `t` is
named by `ν t`: by its address `Var Γ t` in the scoped target, and by its CUDA local in the
emitter (`CUDA.Name`). -/
inductive Atom (α : Type) (ν : Ty → Type) : Ty → Type where
  /-- A scalar constant. -/
  | scalar (value : α) : Atom α ν .scalar
  /-- An index constant. -/
  | index (value : UInt64) : Atom α ν .index
  /-- A Boolean constant. -/
  | predicate (value : Bool) : Atom α ν .predicate
  /-- A local variable of type `t`. -/
  | var {t : Ty} (name : ν t) : Atom α ν t

/-- The value of an atom, with `values` the value of each variable. -/
def Atom.eval {α : Type} {ν : Ty → Type} {t : Ty}
    (values : {s : Ty} → ν s → s.Value α) : Atom α ν t → t.Value α
  | .scalar x => x
  | .index i => i
  | .predicate p => p
  | .var name => values name

/-- Rename the variables of an atom by `f`, keeping its constants. -/
def Atom.map {α : Type} {ν μ : Ty → Type} {t : Ty} (f : {s : Ty} → ν s → μ s) :
    Atom α ν t → Atom α μ t
  | .scalar x => .scalar x
  | .index i => .index i
  | .predicate p => .predicate p
  | .var name => .var (f name)

/-- Renaming keeps the value of an atom when each renamed variable has the value of the variable it
renames. This is how renaming in the scoped target and naming locals in the emitter keep values. -/
theorem Atom.eval_map {α : Type} {ν μ : Ty → Type} {t : Ty} (f : {s : Ty} → ν s → μ s)
    (values : {s : Ty} → μ s → s.Value α) (values' : {s : Ty} → ν s → s.Value α)
    (h : ∀ {s : Ty} (v : ν s), values (f v) = values' v) (atom : Atom α ν t) :
    (atom.map f).eval values = atom.eval values' := by
  cases atom <;> simp [map, eval, h]

end TorchLean.Kernel

namespace TorchLean.Kernel.Target

/-- One primitive operation whose operands have already been evaluated. -/
inductive Primitive (α : Type) : List Ty → Ty → Type where
  /-- A read of input `operand` at `index` through the reader. -/
  | load {Γ : List Ty} (operand : Nat) (index : Atom α (Var Γ) .index) : Primitive α Γ .scalar
  /-- A binary scalar operation. -/
  | binary {Γ : List Ty} (op : ScalarOp) (x y : Atom α (Var Γ) .scalar) : Primitive α Γ .scalar
  /-- Scalar negation. -/
  | neg {Γ : List Ty} (x : Atom α (Var Γ) .scalar) : Primitive α Γ .scalar
  /-- A fused multiply-add `x * y + z` with one rounding. -/
  | fma {Γ : List Ty} (x y z : Atom α (Var Γ) .scalar) : Primitive α Γ .scalar
  /-- A binary index operation with the semantics of `UInt64`. -/
  | indexBinary {Γ : List Ty} (op : IndexOp) (x y : Atom α (Var Γ) .index) : Primitive α Γ .index
  /-- The index of a scalar atom. -/
  | toIndex {Γ : List Ty} (x : Atom α (Var Γ) .scalar) : Primitive α Γ .index
  /-- The scalar of an index atom. -/
  | ofIndex {Γ : List Ty} (x : Atom α (Var Γ) .index) : Primitive α Γ .scalar
  /-- A comparison of two scalar atoms. -/
  | compare {Γ : List Ty} (op : Compare) (x y : Atom α (Var Γ) .scalar) : Primitive α Γ .predicate
  /-- A comparison of two index atoms. -/
  | indexCompare {Γ : List Ty} (op : Compare) (x y : Atom α (Var Γ) .index) :
      Primitive α Γ .predicate

/-- Scoped statement blocks. A binding finishes its value block before entering its body. -/
inductive Block (α : Type) : List Ty → Ty → Type where
  /-- The value of an atom. -/
  | result {Γ : List Ty} {t : Ty} (value : Atom α (Var Γ) t) : Block α Γ t
  /-- The result of one primitive. -/
  | compute {Γ : List Ty} {t : Ty} (operation : Primitive α Γ t) : Block α Γ t
  /-- Run `value`, then `body` with its result as the newest variable. -/
  | bind {Γ : List Ty} {s t : Ty} (value : Block α Γ s)
      (body : Block α (s :: Γ) t) : Block α Γ t
  /-- Run the block that `p` selects. -/
  | branch {Γ : List Ty} {t : Ty} (p : Atom α (Var Γ) .predicate)
      (yes no : Block α Γ t) : Block α Γ t
  /-- Fold `body` over the indices below `count` in increasing order, starting from `initial`. -/
  | loop {Γ : List Ty} (count : Atom α (Var Γ) .index) (initial : Atom α (Var Γ) .scalar)
      (body : Block α (.scalar :: .index :: Γ) .scalar) : Block α Γ .scalar

/-- Evaluate one primitive operation. A failed load returns the reader's error. -/
def Primitive.eval {α : Type} (arithmetic : Arithmetic α) (read : Reader α)
    {Γ : List Ty} {t : Ty} (env : Env α Γ) :
    Primitive α Γ t → Except Error (t.Value α)
  | .load operand i => read operand (i.eval env.get)
  | .binary op x y => .ok (arithmetic.binary op (x.eval env.get) (y.eval env.get))
  | .neg x => .ok (arithmetic.neg (x.eval env.get))
  | .fma x y z => .ok (arithmetic.fma (x.eval env.get) (y.eval env.get) (z.eval env.get))
  | .indexBinary op x y => .ok (op.eval (x.eval env.get) (y.eval env.get))
  | .toIndex x => .ok (arithmetic.toIndex (x.eval env.get))
  | .ofIndex x => .ok (arithmetic.ofIndex (x.eval env.get))
  | .compare op x y => .ok (arithmetic.compare op (x.eval env.get) (y.eval env.get))
  | .indexCompare op x y => .ok (op.isTrueForIndices (x.eval env.get) (y.eval env.get))

/-- Sequential block semantics, with lazy branches and increasing-index loop accumulation: a loop
runs `iterate` for `count.toNat` steps from index `0`, stopping at the first error. -/
def Block.eval {α : Type} (arithmetic : Arithmetic α) (read : Reader α)
    {Γ : List Ty} {t : Ty} (env : Env α Γ) : Block α Γ t → Except Error (t.Value α)
  | .result value => .ok (value.eval env.get)
  | .compute operation => operation.eval arithmetic read env
  | .bind value body => do
      let value ← value.eval arithmetic read env
      body.eval arithmetic read (env.push value)
  | .branch p yes no =>
      match p.eval env.get with
      | true => yes.eval arithmetic read env
      | false => no.eval arithmetic read env
  | .loop count initial body =>
      iterate (fun i acc => body.eval arithmetic read
        (Env.push (t := .scalar) acc (Env.push (t := .index) i env)))
        (count.eval env.get).toNat 0 (initial.eval env.get)

/-- Rename only the already-evaluated operands of a primitive. -/
def Primitive.rename {α : Type} {Γ Δ : List Ty} {t : Ty} (ρ : Renaming Γ Δ) :
    Primitive α Γ t → Primitive α Δ t
  | .load operand i => .load operand (i.map ρ)
  | .binary op x y => .binary op (x.map ρ) (y.map ρ)
  | .neg x => .neg (x.map ρ)
  | .fma x y z => .fma (x.map ρ) (y.map ρ) (z.map ρ)
  | .indexBinary op x y => .indexBinary op (x.map ρ) (y.map ρ)
  | .toIndex x => .toIndex (x.map ρ)
  | .ofIndex x => .ofIndex (x.map ρ)
  | .compare op x y => .compare op (x.map ρ) (y.map ρ)
  | .indexCompare op x y => .indexCompare op (x.map ρ) (y.map ρ)

/-- Rename a block without changing its sequencing or control-flow regions. -/
def Block.rename {α : Type} {Γ Δ : List Ty} {t : Ty} (ρ : Renaming Γ Δ) :
    Block α Γ t → Block α Δ t
  | .result value => .result (value.map ρ)
  | .compute operation => .compute (operation.rename ρ)
  | .bind value body => .bind (value.rename ρ) (body.rename ρ.lift)
  | .branch p yes no => .branch (p.map ρ) (yes.rename ρ) (no.rename ρ)
  | .loop count initial body => .loop (count.map ρ) (initial.map ρ)
      (body.rename (Renaming.lift (s := .scalar) (Renaming.lift (s := .index) ρ)))

/-- Renaming cannot change primitive results or failed reads. -/
theorem Primitive.eval_rename {α : Type} {Γ Δ : List Ty} {t : Ty}
    (operation : Primitive α Γ t) (arithmetic : Arithmetic α) (read : Reader α)
    (ρ : Renaming Γ Δ) (env : Env α Δ) :
    (operation.rename ρ).eval arithmetic read env =
      operation.eval arithmetic read (env.pull ρ) := by
  cases operation <;>
    simp only [rename, eval, Atom.eval_map ρ env.get (env.pull ρ).get fun _ => rfl]

/-- Renaming scoped statements preserves both values and errors. -/
theorem Block.eval_rename {α : Type} {Γ : List Ty} {t : Ty} (block : Block α Γ t)
    (arithmetic : Arithmetic α) (read : Reader α) {Δ : List Ty}
    (ρ : Renaming Γ Δ) (env : Env α Δ) :
    (block.rename ρ).eval arithmetic read env = block.eval arithmetic read (env.pull ρ) := by
  induction block generalizing Δ with
  | result value =>
      simp only [rename, eval, Atom.eval_map ρ env.get (env.pull ρ).get fun _ => rfl]
  | compute operation => simp only [rename, eval, Primitive.eval_rename]
  | bind value body hv hb => simp only [rename, eval, hv, hb, Env.pull_push]
  | branch p yes no hy hn =>
      simp only [rename, eval, Atom.eval_map ρ env.get (env.pull ρ).get fun _ => rfl, hy, hn]
  | loop count initial body hb =>
      simp only [rename, eval, Atom.eval_map ρ env.get (env.pull ρ).get fun _ => rfl]
      apply iterate_congr
      intro i acc
      rw [hb, Env.pull_push, Env.pull_push]

/-- Lower source expressions to blocks with atomic primitive operands. -/
def lower {α : Type} {Γ : List Ty} {t : Ty} : Expr α Γ t → Block α Γ t
  | .scalar x => .result (.scalar x)
  | .index i => .result (.index i)
  | .predicate p => .result (.predicate p)
  | .var v => .result (.var v)
  | .load operand i => .bind (lower i) (.compute (.load operand (.var .zero)))
  | .binary op x y => .bind (lower x) (.bind ((lower y).rename Var.succ)
      (.compute (.binary op (.var (.succ .zero)) (.var .zero))))
  | .neg x => .bind (lower x) (.compute (.neg (.var .zero)))
  | .fma x y z => .bind (lower x) (.bind ((lower y).rename Var.succ)
      (.bind ((lower z).rename (fun v => .succ (.succ v)))
        (.compute (.fma (.var (.succ (.succ .zero))) (.var (.succ .zero)) (.var .zero)))))
  | .toIndex x => .bind (lower x) (.compute (.toIndex (.var .zero)))
  | .ofIndex x => .bind (lower x) (.compute (.ofIndex (.var .zero)))
  | .indexBinary op x y => .bind (lower x) (.bind ((lower y).rename Var.succ)
      (.compute (.indexBinary op (.var (.succ .zero)) (.var .zero))))
  | .compare op x y => .bind (lower x) (.bind ((lower y).rename Var.succ)
      (.compute (.compare op (.var (.succ .zero)) (.var .zero))))
  | .indexCompare op x y => .bind (lower x) (.bind ((lower y).rename Var.succ)
      (.compute (.indexCompare op (.var (.succ .zero)) (.var .zero))))
  | .cond p yes no => .bind (lower p)
      (.branch (.var .zero) ((lower yes).rename Var.succ) ((lower no).rename Var.succ))
  | .letIn value body => .bind (lower value) (lower body)
  | .fold count initial body => .bind (lower count)
      (.bind ((lower initial).rename Var.succ)
        (.loop (.var (.succ .zero)) (.var .zero)
          ((lower body).rename
            (Renaming.lift (s := .scalar) (Renaming.lift (s := .index)
              (fun v => .succ (.succ v)))))))

private theorem pull_skip {α : Type} {Γ : List Ty} {s : Ty}
    (env : Env α Γ) (value : s.Value α) :
    (env.push value).pull Var.succ = env := rfl

/-- Lowering preserves results and failures without scalar associativity or field assumptions. -/
theorem eval_lower {α : Type} {Γ : List Ty} {t : Ty} (expr : Expr α Γ t)
    (arithmetic : Arithmetic α) (read : Reader α) (env : Env α Γ) :
    (lower expr).eval arithmetic read env = expr.eval arithmetic read env := by
  induction expr with
  | scalar | index | predicate | var => rfl
  | load operand i ih =>
      simp only [lower, Block.eval, Primitive.eval, Atom.eval, Expr.eval, ih, Env.push]
  | binary op x y hx hy =>
      simp only [lower, Block.eval, Block.eval_rename, Primitive.eval, Atom.eval,
        Expr.eval, hx, hy, Env.pull, Env.push]
      rfl
  | neg x hx =>
      simp only [lower, Block.eval, Primitive.eval, Atom.eval, Expr.eval, hx, Env.push]
      rfl
  | fma x y z hx hy hz =>
      simp only [lower, Block.eval, Block.eval_rename, Primitive.eval, Atom.eval,
        Expr.eval, hx, hy, hz, Env.pull, Env.push]
      rfl
  | toIndex x hx =>
      simp only [lower, Block.eval, Primitive.eval, Atom.eval, Expr.eval, hx, Env.push]
      rfl
  | ofIndex x hx =>
      simp only [lower, Block.eval, Primitive.eval, Atom.eval, Expr.eval, hx, Env.push]
      rfl
  | indexBinary op x y hx hy =>
      simp only [lower, Block.eval, Block.eval_rename, Primitive.eval, Atom.eval,
        Expr.eval, hx, hy, Env.pull, Env.push]
      rfl
  | compare op x y hx hy =>
      simp only [lower, Block.eval, Block.eval_rename, Primitive.eval, Atom.eval,
        Expr.eval, hx, hy, Env.pull, Env.push]
      rfl
  | indexCompare op x y hx hy =>
      simp only [lower, Block.eval, Block.eval_rename, Primitive.eval, Atom.eval,
        Expr.eval, hx, hy, Env.pull, Env.push]
      rfl
  | cond p yes no hp hy hn =>
      simp only [lower, Block.eval, Block.eval_rename, Atom.eval, Expr.eval,
        hp, hy, hn, pull_skip, cond]
      simp only [Env.push]
      cases p.eval arithmetic read env with
      | error error => rfl
      | ok value => cases value <;> rfl
  | letIn value body hv hb => simp only [lower, Block.eval, Expr.eval, hv, hb]
  | fold count initial body hc hi hb =>
      simp only [lower, Block.eval, Block.eval_rename, Atom.eval, Expr.eval,
        hc, hi, hb, Env.pull_push, pull_skip]
      rfl

end TorchLean.Kernel.Target
