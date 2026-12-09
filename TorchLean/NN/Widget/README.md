# `TorchLean/NN/Widget`

Infoview panels for looking at tensors, graphs, tapes, training logs and floating-point values
while we work in Lean. They are inspection tools: rendering an object does not validate it, a
panel that runs a checker names it, and the runtime and proof modules do not import them.

## An example

```lean
import TorchLean.NN.Widget.Tensor
import TorchLean.Tensor.Literal
open TorchLean

-- Put the cursor on the command to see the panel in the infoview.
#tensor_view ([[1.0, -2.0], [0.5, 3.0]] : Tensor Float [2, 2])
```

## Building and using it

`scripts/lake.sh build TorchLean.NN` builds the panels. A file imports the panel modules it uses:

| Files | Views |
| --- | --- |
| `Tensor.lean`, `Docs.lean`, `UI.lean` | Tensors, docstrings, shared UI helpers |
| `IR/` | Graph structure, shape inference, rewrites, execution traces |
| `Autograd.lean`, `Training.lean` | Autograd tapes, training logs, confusion matrices |
| `Float32.lean` | Binary floating-point values, bits and rounding |
| `RL/` | PPO rollouts, transition contracts |
| `PyTorchTranslator.lean` | PyTorch constructor recognition and model sketches |

`#train_log_file_view` opens the JSON log that a training command writes. For example,
`scripts/lake.sh exe torchlean mlp --device cpu --steps 50`, after
`python3 scripts/datasets/download_example_data.py --auto-mpg`, writes
`data/examples/mlp_trainlog.json`. `--log PATH` picks another path and `--log off` writes none.

`#pytorch_translate_file "model.py"` matches the constructor lines of a PyTorch model and writes a
starting sketch of a TorchLean model. It does not follow Python control flow, and nothing proves
the sketch runs like the original. [The PyTorch capture](../PyTorch/README.md) is the route for
checking a model.

## Documentation

The [widget gallery](../../../TorchLeanExamples/DeepDives/WidgetGallery.lean) shows the commands
on small examples, and the guide's page [Widgets][guide] explains how to use them. The CROWN and
IBP panels are in [`TorchLean/Verify/CROWN`](../../Verify/CROWN/README.md).

[guide]: https://lean-dojo.github.io/TorchLean/blueprint/Modern-Architectures-and-Applications/Widgets/
