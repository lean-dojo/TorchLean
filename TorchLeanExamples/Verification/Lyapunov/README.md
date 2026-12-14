# All-in-Lean Lyapunov pipeline

In Figure 7 (iii) of the TorchLean paper (arXiv:2602.22631), we learn both a controller and a
candidate Lyapunov function for a two-dimensional closed-loop system. The code is here and in
`TorchLeanExamples/Verification/Lyapunov.lean`. Both training stages and the final IBP and CROWN
bounds on the loss run in Lean under `Binary32`.

## An example

From the repository root:

```bash
scripts/lake.sh exe verify -- twostage-torchlean-cegis-van
```

```text
== TwoStage TorchLean CEGIS workflow (Binary32) ==
width=100 stage1Steps=1 stage2Rounds=1 pgdSteps=1
[stage1] step 0: loss=0.5624076
[stage2] round 0: loss=0.4209069
Stage 2 report: IBP and CROWN bounds of the scalar loss over a small box
lowered IR nodes: 64
[IBP] loss lo = [0]
[IBP] loss hi = [239.6935]
[CROWN] loss lo = [0]
[CROWN] loss hi = [239.6935]
```

Stage 1 trains on random states, and the `[stage1]` line gives the loss before that step's SGD
update. Stage 2 searches for a state of positive loss by projected gradient ascent and trains on
it, and the `[stage2]` line gives the loss at the state it found, before that update. The run ends
with IBP and CROWN bounds of the loss over the box of half-width 1/10 around the origin, or the
CROWN error message in place of the CROWN lines.

## Building and using it

- `TorchLeanExamples/Verification/Lyapunov.lean`: the shapes (a 2D state and one control input), the
  parameter shapes and `lossProgram`. The controller is `u = tanh(Wc x + bc)` and the candidate is
  `V = s(x)²` for a one-hidden-layer tanh network `s`. The dynamics are controlled van der Pol,
  `f = (x₂, -x₁ + (1 - x₁²) x₂ + u)`. With `∇V` in closed form, the loss is
  `relu(|x|²/10 - V) + relu(∇V·f + V/10)`. The same program is trained, differentiated for the state
  search and lowered to an IR graph.
- `Sampling.lean`: `sampleStateTensor`, which draws a state on a 24-bit grid in `[-rad, rad]²`
  from a `UInt64` key without using `Float`, `clampStateTensor`, and the defaults: learning rate
  1/20, PGD step size 1/20, sampling radius 2 and check-box half-width 1/10.
- `LossAnalysis.lean`: `projectedGradientAscentStep`, which moves the state along the loss gradient
  with the parameters fixed and clamps it to `[-radius, radius]²`, and `reportLossBox`, which runs
  IBP and CROWN on the loss over a box around the origin, prints the bounds and decides nothing.
- `AllInLean.lean`: the run, with hidden width 100 and Xavier-uniform weights and zero biases from
  the fixed seeds 0 to 5, cast from binary64 to binary32.

The command is not part of `verify -- all`. Its flags set the length of each stage:

| Flags | Stage-1 steps | Stage-2 rounds | PGD steps per round |
| --- | --- | --- | --- |
| none | 1 | 1 | 1 |
| `--two` | 2 | 1 | 1 |
| `--paper` | 10 | 10 | 10 |
| `--long` | 20 | 10 | 20 |

`--long` takes precedence over `--paper`, and `--paper` over `--two`. Any other argument is
ignored. Stage 1 prints its loss at steps 0, 5, 10 and 15 when they occur, and stage 2 at every
round. The fixed seeds and a sampler key that starts at 1 make a run reproducible from the source.

## Relation to `TorchLean.Lyapunov.Cert`

`TorchLean/Verify/Lyapunov.lean` holds `Cert` (a box `region` and the bounds `valueLower`,
`valueUpper`, `derivativeLower` and `derivativeUpper`), `Candidate` (the functions `value` and
`orbitalDerivative`) and `Cert.ValidFor`, the proposition that both functions stay within those
bounds at every point of the region. Given `ValidFor`, `Cert.value_pos` turns `0 < valueLower` into
`V > 0` and `Cert.orbitalDerivative_neg` turns `derivativeUpper < 0` into `V̇ < 0` at every point of
the region, and `Cert.sign_conditions` gives both. These are sign facts, not a stability theorem:
`Candidate` doesn't tie `V̇` to any dynamics.

The pipeline does not construct `Cert.ValidFor`, and no theorem connects the bounds it prints to
the certificate type: none of its modules imports `TorchLean.Verify.Lyapunov`. The IBP and CROWN
intervals are computed in `Binary32` arithmetic for the final parameters on one box, and the run
compares neither with zero.

## Documentation

The module docstrings of `AllInLean.lean` and `Lyapunov.lean` describe the pipeline and the loss,
and [`../README.md`](../README.md) lists the other verification examples.
