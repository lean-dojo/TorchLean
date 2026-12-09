# Checking an alpha-beta-CROWN leaf report

This directory holds the two fixtures of `verify -- abcrown-leaf`, which checks that the leaves of
a branch-and-bound report cover its input box and clear their thresholds. It loads no network and
does not recompute the reported lower bounds, so a pass shows that the report is consistent, not
that a network is robust.

## An example

From the repository root:

```bash
scripts/lake.sh exe verify -- abcrown-leaf
```

```text
[artifact] Checked 1 leaves: ok=1, bad=0
[artifact] consistent: the leaves cover the root and every leaf clears its threshold.
[artifact] The lower bounds are the producer's claims; TorchLean did not recompute them.
```

The bundled report has the root box `[-1, 1] × [-1, 1]` and one leaf on the same box, with a
claimed lower bound of `1`, an unsafe threshold of `0` and a margin of `1`. The checker confirms
that the leaf lies inside the root, that the leaves cover the root, that `1 > 0`, and that the
margin is within `1/1000000` of `1 - 0`. A made-up lower bound passes just as well. For a workflow
that computes bounds from a model, start with `scripts/lake.sh exe verify -- torchlean-ibp`.

## Building and using it

- `sample_abcrown_leaf_artifact_v0_1.json` is in TorchLean's schema, `abcrown_leaf_artifact_v0_1`,
  and is what `abcrown-leaf` reads when it is given no path.
- `example_raw_leaf_dump.json` uses field names an external search might write: a `domains` list
  with `x_L`, `x_U`, `lower_bounds` and `thresholds`.

alpha-beta-CROWN does not write TorchLean's schema, so
`scripts/verification/abcrown/export_leaf_artifact.py` converts a raw dump and accepts such
aliases. This converts the raw fixture and runs the checker on the result:

```bash
python3 scripts/verification/abcrown/export_leaf_artifact.py \
  --input TorchLeanExamples/Verification/AbCROWN/example_raw_leaf_dump.json \
  --out _external/abcrown/leaf_artifact.json \
  --check
```

A real run has to export its terminal leaves first. An instrumented verifier can call the adapter
after its search:

```python
from scripts.verification.abcrown.export_leaf_artifact import write_abcrown_leaf_artifact

write_abcrown_leaf_artifact(
    root_lo=original_property_lo,
    root_hi=original_property_hi,
    leaves=terminal_leaves,
    out_path="leaf_artifact.json",
)
```

Pass the original property box as the root for a robustness or safety claim. Without a root, the
converter takes the hull of the leaves and warns, and the check is then about that hull. Numbers
are copied exactly, a Python float as the binary rational it holds, since the checker compares
rationals. Without `out_path` the adapter writes to the path in `ABCROWN_ARTIFACT_OUT` and fails
when that is unset. The variable is only read by the adapter, so setting it does not make
alpha-beta-CROWN export anything.

## Documentation

The module docstring of `TorchLean/Verify/Certificate/AbCROWNLeaf.lean` states the checker's rules.
[`docs/VERIFY.md`](../../../docs/VERIFY.md#safety-verdicts) places `abcrown-leaf` among the other
verdicts, and [`../README.md`](../README.md) lists the other verification examples.
