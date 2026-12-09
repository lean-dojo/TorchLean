# `TorchLean/Verify/CROWN`

Bound propagation in the style of CROWN and LiRPA: interval and affine passes over graphs of
registered operators (`IR.Graph`), the certificates they produce, and the theorems that turn a
computed box into a statement about the graph. Each soundness theorem holds on a successful real
run of the graph, and no pass promises a box for every graph.

## An example

```lean
import TorchLean.Verify.CROWN.Op.Exec
import TorchLean.Tensor.Literal
open TorchLean CROWN

-- The graph of `relu x + relu (-x)` for an input `x` of one coordinate.
def graph : IR.Graph :=
  { nodes := #[.input 0 (.value [1]),
      .op ⟨_, _, .relu (s := [1])⟩ #[⟨0, 0⟩],
      .op ⟨_, _, .neg (s := [1])⟩ #[⟨0, 0⟩],
      .op ⟨_, _, .relu (s := [1])⟩ #[⟨2, 0⟩],
      .op ⟨_, _, .add (s := [1])⟩ #[⟨1, 0⟩, ⟨3, 0⟩]]
    outputs := #[⟨4, 0⟩] }

-- The box of the output for `x` in `box`.
def outputBox (box : FlatBox Float) : Option (FlatBox Float) :=
  (Op.runIBP graph (α := Float) {} fun id => if id = 0 then some box else none)[4]?.join

def input : FlatBox Float := ⟨1, [-1.0], [1.0]⟩

#eval outputBox input
-- some { dim := 1, box := { lo := [-0.000000], hi := [2.000000] } }
#eval Graph.Refinement.bound outputBox input 1
-- some { dim := 1, box := { lo := [-0.000000], hi := [1.000000] } }
```

The output is `|x|`, whose range on `[-1, 1]` is `[0, 1]`. Interval propagation bounds the two
ReLUs separately and gets a box printed as `[0, 2]`. `Graph.Refinement.bound` with a budget of one
split cuts the input box at zero and gets a box printed as `[0, 1]`. The printed endpoints are
rounded to six decimals. Each `Float` endpoint operation rounds outward by one value, so the second
box is `[-2^-1074, 1 + 2^-51]`: it contains `[0, 1]`, and this calculation does not prove the upper
bound `1`.

## Building and using it

`scripts/lake.sh build TorchLean.Verify` builds the passes. `TorchLean.Verify.CROWN.Op.Exec` has
interval propagation (`CROWN.Op.runIBP`), `TorchLean.Verify.CROWN.Op.ExecCROWN` the backward CROWN
pass (`CROWN.Op.outputBoxCROWN?`) and the forward α-CROWN pass (`CROWN.Op.runAlphaCROWN`), and
`TorchLean.Verify.CROWN.Widget` the infoview panels `#crown_view` and `#bounds_tightness_view`.
`scripts/lake.sh exe verify -- torchlean-ibp`, `torchlean-crown-ops` and
`torchlean-transformer-ibp` run the passes on lowered models.

- `FlatBox.lean` and `FlatBox/`: boxes over flattened tensor values and their transfers.
- `BoundOps.lean` and `BoundOps/`: the endpoint operations of each scalar and their real laws.
- `Op.lean` and `Op/`: the passes over graphs of registered operators, the IBP certificate and the
  soundness theorems.
- `Conv/`, `LayerNorm/`, `Activation/` and `MLP/`: the transfers and enclosure proofs of
  convolution, layer norm, the activations and the two-layer ReLU MLP.

## Documentation

[docs/CROWN.md](../../../docs/CROWN.md) describes every file, the passes and their theorems, the
operators and shapes they bound, certificate acceptance, input subdivision and the panels. The
[Safety Verdicts](../../../docs/VERIFY.md#safety-verdicts) section of `docs/VERIFY.md` says which
verdicts a theorem over `ℝ` backs, and the guide's page [Neural Network Verification][guide] works
through the passes.

[guide]: https://lean-dojo.github.io/TorchLean/blueprint/Formal-Verification-and-Certificates/Neural-Network-Verification/
