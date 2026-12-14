# `TorchLean/NN/PyTorch`

We can import a PyTorch model in two ways. If we've already defined the architecture in Lean, we
only need the weights. Otherwise, we can capture the computation itself. The Python package
`python/torchlean` captures a PyTorch module or function as a typed IR program that Lean checks,
and the Lean modules here read PyTorch `state_dict`s and write a TorchLean graph as PyTorch code.

## An example

```python
import torch
import torchlean


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2)
        )

    def forward(self, x):
        return self.layers(x)


report = torchlean.verify(Net().eval(), torch.randn(1, 4))
print(report["ok"])
```

`verify` captures the module at the example input, and Lean checks the captured program's
dependencies, shapes, element types and casts. With `checks=("types", "compare")` it also runs the
program in Lean and compares its outputs with PyTorch's on that input. PyTorch's kernels can sum
in another order than the IR, so the last bits of an output can differ, and the comparison fails
there. With `export="model.json"` it saves the capture document. `@torchlean.compile` on a module
class or a function captures and checks its graph when it is called, while PyTorch still runs it.

## Building and using it

From the repository root, `python -m pip install -e python` installs the package and
`scripts/lake.sh build verify` builds the checker it calls. `scripts/lake.sh build TorchLean.NN`
builds the Lean modules here.

- `python3 -m torchlean.export model.py Net graph.json --example-shape 1,4` writes the capture
  document of the model class `Net` of `model.py`, and `TorchLean.IR.loadFlow` loads it in Lean.
- `python/torchlean/state.py` writes a `state_dict` bit for bit, as the words of each tensor, and
  `TorchLean.PyTorch.readState` and `TorchLean.PyTorch.loadStateDict` (`Import/State.lean`) read
  it.
  `TorchLean.Checkpoint.Safetensors` (`Import/Safetensors.lean`) reads and writes the same states
  as safetensors files, and its name maps (`Import/Names.lean`, rendered for each architecture and
  convention by `Import/Conventions.lean`) read Hugging Face and Flax files of GPT-2, BERT and
  LLaMA and MLX files of GPT-2 and LLaMA into TorchLean's models and write them back:
  `scripts/lake.sh exe torchlean safetensors gpt2 DIR --tokens 464,3290` runs a Hugging Face
  model directory.
  `TorchLean.PyTorch.linearLayers` (`Import.lean`) reads the linear layers of a state dict of
  nested JSON arrays, each tensor with `TorchLean.Json.tensorOf TorchLean.Json.finiteFloat`
  (`TorchLean/NN/Json.lean`).
- `TorchLean.PyTorch.emit` (`Export/IR.lean`) writes a lowered graph (`TorchLean.IR.LoweredGraph`)
  as a PyTorch module.
- `python3 -m torchlean.onnx MODEL.onnx OUT.json` writes a static ONNX graph as a typed artifact.

## Documentation

[`docs/PYTORCH.md`](../../../docs/PYTORCH.md) is the reference: the capture, what each captured
operator means, the ONNX reader, the export to PyTorch and the `state_dict` readers;
[`docs/SAFETENSORS.md`](../../../docs/SAFETENSORS.md) covers safetensors files and name maps.
[`TorchLeanExamples/Interop/PyTorch`][examples] reads the `state_dict`s of an MLP, a CNN and a
Transformer block. The site's page on
[checking a captured computation](https://lean-dojo.github.io/TorchLean/examples/verify/) walks
through capture and comparison. The guide's page [PyTorch and JAX Interoperability][interop]
covers `state_dict` import, captured computations and the export to PyTorch, and
[Backend Selection][backend] describes the optional LibTorch execution provider.

[examples]: ../../../TorchLeanExamples/Interop/PyTorch/README.md
[interop]: https://lean-dojo.github.io/TorchLean/blueprint/PyTorch-JAX-and-StableHLO/PyTorch-and-JAX-Interoperability/
[backend]: https://lean-dojo.github.io/TorchLean/blueprint/GPU-Execution-and-Kernel-Generation/Backend-Selection/
