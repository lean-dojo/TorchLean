# MLP state-dict example

`train_mlp.py` trains `Linear(2, 3) → ReLU → Linear(3, 1)` for 200 SGD updates on the single pair
`[0.5, 0.8] → [1.0]` and writes the float64 copy of its state dict to `mlp.json`. No dataset
download is needed.

## An example

From the repository root:

```bash
scripts/lake.sh exe torchlean pytorch_roundtrip --model mlp
```

The command reads `mlp.json` and prints the Lean output for `[0.5, 0.8]`, `[1.000000]`. It does
not compare it with PyTorch's.

## Building and using it

`python3 TorchLeanExamples/Interop/PyTorch/MLP/train_mlp.py` trains the module again and
overwrites `mlp.json`. Its names and shapes are:

| PyTorch name | Shape |
| --- | --- |
| `fc1.weight`, `fc1.bias` | `[3, 2]`, `[3]` |
| `fc2.weight`, `fc2.bias` | `[1, 3]`, `[1]` |

Weights have PyTorch's `(output, input)` orientation, which is also the orientation of the state of
`nn.linear`. `TorchLeanExamples/Interop/PyTorch/Roundtrip.lean` reads the four tensors by these
names into the state of `nn.Sequential![nn.linear 2 3, nn.op .relu, nn.linear 3 1]`.

## Documentation

The [round-trip README](../README.md) describes the fixture format and the importer.
