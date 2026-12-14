# `TorchLean/Verify`

The verification layer: the checkers and workflows that turn a model, graph, certificate, dataset
or PDE residual into something Lean can check, and the theorems that say what an accepted check
means. External JSON is untrusted input. Acceptance means the file satisfied the predicate its
checker implements, and a stronger claim needs one of the soundness theorems.

## An example

This query asks whether `relu(x) + relu(-x) < 3/2` for every real `x` in `[-1, 1]`:

```json
{
  "format": "crown_query_v1",
  "input_dim": 1,
  "input": {"lo": ["-1"], "hi": ["1"]},
  "layers": [
    {"kind": "linear", "weights": [["1"], ["-1"]], "bias": ["0", "0"]},
    {"kind": "relu", "alpha": ["1/2", "1/2"]},
    {"kind": "linear", "weights": [["1", "1"]], "bias": ["0"]}
  ],
  "query": {"weights": [["1"]], "bias": ["-3/2"], "strict": true}
}
```

`scripts/lake.sh exe verify -- crown-query query.json` reports that the query is proved for every
real input in the box. The checker recomputes the CROWN bounds in exact rational arithmetic, each
chord slope rounded down to a multiple of `2⁻⁶⁴`, and
`Certificate.CROWNQuery.isTextAccepted_sound` proves that an accepted document's inequalities hold
for every real input in its box.

## Building and using it

`scripts/lake.sh build TorchLean.Verify` builds the layer. `scripts/lake.sh exe verify -- all` runs
the curated verification suite, and `scripts/lake.sh exe verify --help` lists the commands. A
trained model is checked with `trained.verify center (radius := r)` from
`TorchLean.Verify.Trainer`.

- [`CROWN/`](CROWN/README.md): IBP and CROWN bound propagation over graphs of registered
  operators, and its soundness theorems.
- `Certificate/`: JSON certificate formats and their checkers.
- [`RuntimeApprox/`](RuntimeApprox/README.md) and [`Floats/`](Floats/README.md): rounding-error
  theorems for runtime operators, and the rounded reals of a binary format.
- [`Robustness/`](Robustness/README.md), [`Approximation/`](Approximation/README.md) and
  [`LibTorch/`](LibTorch/README.md): Lipschitz and margin bounds, ReLU approximation in binary
  arithmetic, and the contract for native LibTorch arithmetic.
- `Coverage/`: the `#roundoff_coverage` runs over the operator specifications.
- `Reveal/`: rebuilds the binary tree a native sum adds along from its outputs on chosen inputs
  (`#reveal_order`). By `reveal_eq_canon`, when the labels read from the probes are the meet sizes
  of a binary tree without repeated leaves, the rebuilt tree is that tree up to the order of each
  node's children. `reveal_fold` proves that the labels have this form for a fold whose addition
  satisfies the probe laws; for a native kernel the revealed tree is a measurement.

## Documentation

[docs/VERIFY.md](../../docs/VERIFY.md) describes every directory, the workflows, which safety
verdicts rest on a theorem about the real semantics, the public imports and the certificate
formats. The [verification examples](../../TorchLeanExamples/Verification/README.md) run the
checkers, and the guide's page [Neural Network Verification][guide] works through them.

[guide]: https://lean-dojo.github.io/TorchLean/blueprint/Formal-Verification-and-Certificates/Neural-Network-Verification/
