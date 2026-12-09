/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.Tree.Derive
public import TorchLean.Tensor.Random

/-!
# Sample tree types

Binary trees with a scalar at each node, rose trees with a scalar and a list of children at each
node, and arithmetic terms with variables, described to the tree kernels by
`deriving Sig.Inductive`. The generators build perfect trees, caterpillars, and pseudorandom trees
and terms of a given number of nodes for the tests and the benchmarks.
-/

@[expose] public section

namespace TorchLeanExamples.Tree.Types
open TorchLean

open TorchLean.Random (splitmix64)

/-- Binary trees with a scalar at each node. -/
inductive BTree (α : Type) where
  | leaf
  | node (l : BTree α) (x : α) (r : BTree α)
  deriving Repr, Inhabited, DecidableEq, Tree.Sig.Inductive

namespace BTree

variable {α β : Type}

/-- The tree with `f` applied to each scalar. -/
def map (f : α → β) : BTree α → BTree β
  | .leaf => .leaf
  | .node l x r => .node (l.map f) (f x) (r.map f)

/-- The perfect tree of depth `d`, with `2 ^ d - 1` nodes whose scalars are `x`. -/
def perfect (x : α) : Nat → BTree α
  | 0 => .leaf
  | d + 1 => .node (perfect x d) x (perfect x d)

/-- The caterpillar of `n` nodes: a left spine of nodes with scalars `x`, each with a leaf on the
right, so that the tree has depth `n`. -/
def caterpillar (x : α) : Nat → BTree α
  | 0 => .leaf
  | n + 1 => .node (caterpillar x n) x .leaf

/-- A pseudorandom tree of `n` nodes from `seed`: the left subtree gets `splitmix64 seed % n` of
the other `n - 1` nodes, and node scalars are `scalar` of pseudorandom words. As `splitmix64`
permutes the words, under a uniform seed each of the `n` shares has a probability within `2⁻⁶⁴` of
`1 / n`, not exactly `1 / n`: the `2 ^ 64` words fall into the residues as evenly as they can. -/
def random (scalar : UInt64 → α) : (n : Nat) → (seed : UInt64) → BTree α
  | 0, _ => .leaf
  | n + 1, seed =>
    let k := (splitmix64 seed).toNat % (n + 1)
    .node (random scalar k (splitmix64 (seed ^^^ 1))) (scalar (splitmix64 (seed ^^^ 2)))
      (random scalar (n - k) (splitmix64 (seed ^^^ 3)))
termination_by n => n
decreasing_by
  · exact Nat.mod_lt _ (Nat.succ_pos n)
  · omega

end BTree

/-- Rose trees: a scalar and a list of children at each node. -/
inductive Rose (α : Type) where
  | node (x : α) (cs : List (Rose α))
  deriving Repr, Inhabited, BEq, Tree.Sig.Inductive

namespace Rose

variable {α β : Type}

mutual
/-- The tree with `f` applied to each scalar. -/
def map (f : α → β) : Rose α → Rose β
  | .node x cs => .node (f x) (mapList f cs)

/-- The trees with `f` applied to each scalar. -/
def mapList (f : α → β) : List (Rose α) → List (Rose β)
  | [] => []
  | c :: cs => c.map f :: mapList f cs
end

/-- The forest of a binary tree read with first children on the left and next siblings on the
right. -/
def ofBTree : BTree α → List (Rose α)
  | .leaf => []
  | .node l x r => .node x (ofBTree l) :: ofBTree r

/-- A pseudorandom rose tree of `n + 1` nodes from `seed`, with node scalars `scalar` of
pseudorandom words. -/
def random (scalar : UInt64 → α) (n : Nat) (seed : UInt64) : Rose α :=
  .node (scalar seed) (ofBTree (BTree.random scalar n (splitmix64 seed)))

end Rose

/-- Arithmetic terms over scalars: literals, variables that name an element of an environment,
sums, products and negations. -/
inductive Term (α : Type) where
  | lit (x : α)
  | var (v : UInt64)
  | add (a b : Term α)
  | mul (a b : Term α)
  | neg (a : Term α)
  deriving Repr, Inhabited, BEq, Tree.Sig.Inductive

namespace Term
open TorchLean

variable {α : Type}

/-- A pseudorandom term with `n` sums and products from `seed`: the left operand gets
`splitmix64 seed % n` of the other `n - 1` operations, each share with a probability within `2⁻⁶⁴`
of `1 / n` as in `BTree.random`, and a leaf is a literal `scalar w` of a pseudorandom word `w` or,
with even odds, a variable whose index is a pseudorandom word modulo `vars`. With no variables
(`vars = 0`) every leaf is a literal. -/
def random (scalar : UInt64 → α) (vars : UInt64) : (n : Nat) → (seed : UInt64) → Term α
  | 0, seed =>
    let z := splitmix64 seed
    if z % 2 = 0 || vars = 0 then .lit (scalar (splitmix64 z)) else .var (splitmix64 z % vars)
  | n + 1, seed =>
    let k := (splitmix64 seed).toNat % (n + 1)
    let a := random scalar vars k (splitmix64 (seed ^^^ 1))
    let b := random scalar vars (n - k) (splitmix64 (seed ^^^ 3))
    if splitmix64 (seed ^^^ 2) % 2 = 0 then .add a b else .mul a b
termination_by n => n
decreasing_by
  · exact Nat.mod_lt _ (Nat.succ_pos n)
  · omega

end Term

end TorchLeanExamples.Tree.Types
