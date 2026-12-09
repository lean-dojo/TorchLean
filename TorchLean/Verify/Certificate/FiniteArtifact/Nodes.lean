/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Eval
public import TorchLean.Tensor.Op.Table.Elementwise
public import TorchLean.Tensor.Op.Table.Linear

/-! Operator-graph node equations for the vector linear/ReLU fragment, at any scalar. The input
node equation is the evaluator's `IR.Node.eval_input`. -/

public section

namespace TorchLean.IR.Node
open TorchLean.IR (Node Ref Payload)

variable {α : Type} [Storage α] [Context α] [Op.Capabilities α]

/-- A vector linear node whose references read `weights`, `bias` and `x` applies the affine map
`weights · x + bias`. -/
theorem eval_linear {n m : Nat} (payload : Payload α) (inputs : List (ErasedValue α))
    (earlier : Array (List (ErasedValue α))) (id : Nat) (rW rb rx : Ref)
    (weights : Tensor α [m, n]) (bias : Tensor α [m]) (x : Tensor α [n])
    (hw : rW.read earlier = .ok ⟨.value [m, n], weights⟩)
    (hb : rb.read earlier = .ok ⟨.value [m], bias⟩)
    (hx : rx.read earlier = .ok ⟨.value [n], x⟩) :
    (Node.op ⟨_, _, Op.linear (lead := []) (inDim := n) (outDim := m)⟩
        #[rW, rb, rx]).eval payload inputs earlier id =
      .ok [⟨.value [m], Tensor.contract weights x _ _ [m] .matvec + bias⟩] :=
  IR.evalOp_eq _ rfl rfl (Op.rule?_linear (lead := [])) (payload := payload) (id := id)
    (values := [⟨.value [m, n], weights⟩, ⟨.value [m], bias⟩, ⟨.value [n], x⟩])
    (xs := (weights, bias, x, ()))
    (by simp [hw, hb, hx, pure, Except.pure, bind, Except.bind])
    (by simp [Port.Values.ofErased, Port.read_self, bind, Except.bind, pure, Except.pure])

/-- A ReLU node whose reference reads `x` returns `Tensor.relu x`, at any shape. -/
theorem eval_relu {s : Shape} (payload : Payload α) (inputs : List (ErasedValue α))
    (earlier : Array (List (ErasedValue α))) (id : Nat) (r : Ref) (x : Tensor α s)
    (hx : r.read earlier = .ok ⟨.value s, x⟩) :
    (Node.op ⟨_, _, Op.relu (s := s)⟩ #[r]).eval payload inputs earlier id =
      .ok [⟨.value s, Tensor.relu x⟩] :=
  IR.Node.eval_unary _ rfl rfl Op.rule?_relu hx

end TorchLean.IR.Node
