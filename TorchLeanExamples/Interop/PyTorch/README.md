# PyTorch state-dict round trips

`Roundtrip.lean` reads the PyTorch state dict of an MLP, a CNN or a Transformer encoder block into
the `TensorPack Float` of the same Lean model and prints the model's output on a fixed input.

## An example

From the repository root:

```bash
scripts/lake.sh exe torchlean pytorch_roundtrip --model cnn
```

```text
== CNN import example ==
Loaded: TorchLeanExamples/Interop/PyTorch/CNN/cnn.json
Output (executable `nn` module on CPU, Float):
[0.999962, 0.500014]
```

These are the two outputs of the trained CNN, whose training target is `[1.0, 0.5]`. The command
uses the checked-in state dict and runs the ordinary executable `nn` model on the CPU. It does not
run Python or train, and it does not compare its output with PyTorch's.

## Building and using them

`--model` takes `mlp`, `cnn` or `transformer`:

| Folder | Model and producer |
| --- | --- |
| `MLP/` | Two linear layers and ReLU. `train_mlp.py` fits one input/target pair. |
| `CNN/` | Two convolution/ReLU/pooling blocks and a linear head. `train_cnn.py` fits one image. |
| `Transformer/` | One seeded encoder block. `export_transformer.py` writes its initialization. |

Each folder's README lists its PyTorch names and shapes. The script beside each fixture trains or
initializes the PyTorch module and writes the float64 copy of its `state_dict()` with
`python/torchlean/state.py`, overwriting the fixture.

A fixture is a `torchlean.state` document holding, for each name, the dtype, the shape and the
binary word of every element. The importer, `TorchLean.PyTorch.loadStateDict` in
`TorchLean/NN/PyTorch/Import/State.lean`, reads each tensor under the name PyTorch gives it.
`Roundtrip.lean` accepts a document whose names are the names the Lean model lists, each entry with
the dtype `float64` of `Float` and the shape of its state tensor. The importer's messages for
missing keys, unexpected keys and shape mismatches follow PyTorch's `load_state_dict`.

## Documentation

[docs/PYTORCH.md](../../../docs/PYTORCH.md#import) describes state-dict import and the capture of
whole PyTorch graphs, and the site's [graph-import guide][verify] explains capture and reference
comparisons.

[verify]: https://lean-dojo.github.io/TorchLean/examples/verify/
