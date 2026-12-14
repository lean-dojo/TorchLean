# JAX, PyTorch, ONNX and safetensors interop

If you already have a trained model, you can load its weights from a PyTorch state dict or a
safetensors checkpoint. To work with the computation itself, start with the JAX example or load a
saved graph. Run the commands from the repository root.

## An example

```bash
python3 TorchLeanExamples/Interop/JAX/export.py /tmp/torchlean-jax-examples
scripts/lake.sh exe torchlean jaxpr /tmp/torchlean-jax-examples/sum_squares.json
```

`JAX/export.py` needs JAX in the running Python and writes one capture document per computation.
`torchlean jaxpr`, defined in `JAX.lean`, loads a document with `TorchLean.JAX.load`, runs its flow
of programs on the recorded arguments under the reference runtime and compares the element type,
shape and interchange words of every output with the recorded JAX output. A passing document
prints `bit-for-bit match for this input` for every output.

`JAX.lean` also proves that the real-valued evaluation of the `sum(x * x)` graph is unchanged by
every permutation of a vector of any length, and for a document holding that graph the runner
prints `matches the graph covered by sumSquaresGraph_permutation`.

## Building and using them

`JAX/export.py` captures a small MLP, sums and a mean, a transpose, a reshape, a broadcast, a
concatenation, a batched contraction, a polynomial, a comparison, a gradient, a function returning
three tensors, sums in float32, float16 and bfloat16, a mixed-precision product, a `cond`, a `scan`
and a `while` loop. It names every computation it cannot capture and writes the others.

The comparison covers the recorded arguments only. JAX fixes no order for a sum, a mean, a
contraction or a matrix product, so the capture writes each of them in the left fold, the field
`{"order": "leftFold"}` (`Tensor.ReduceOrder.leftFold`), and a match says that the left fold and
the order JAX ran agree on those arguments.

`JAX/mnist.py` fetches MNIST into `data/real/mnist`, checking each archive's MD5, trains a
two-layer classifier in JAX and replays its forward graph on one held-out test image through
`verify`, once each in `float32`, `float16` and `bfloat16`. It compares each replay with JAX, and
the `float16` and `bfloat16` replays with the `float32` one. When the largest logit difference is
below half the margin of the reference logits, it writes a Lean file proving that margin and that
the difference cannot change the predicted class, and checks the file with `lean`. Otherwise it
reports the decision as inconclusive. Training and test accuracy are measured, not proved.

```bash
scripts/lake.sh build verify TorchLean.Verify.Robustness.LipschitzCertified
uv run TorchLeanExamples/Interop/JAX/mnist.py /tmp/torchlean-mnist
```

`uv run` installs the JAX and NumPy versions the script declares. The output directory must not
exist. It receives the trained weights, the capture documents, the `verify` reports, the Lean files
and `summary.json`.

`PyTorch/` reads the PyTorch state dicts of an MLP, a CNN and a Transformer encoder block into the
ordinary `nn` models. Its [README](PyTorch/README.md) lists the models and the commands.

`Imported.lean` is `torchlean imported`: it loads a capture document, such as one written by
`torchlean.onnx`, as a model (`IR.Imported`), writes its output on a batch of inputs, or trains its
state with SGD through `Trainer.create` ([docs/ONNX.md](../../docs/ONNX.md)). `Safetensors.lean` is
`torchlean safetensors`: it builds TorchLean's GPT-2, BERT or LLaMA from a Hugging Face directory,
reads `model.safetensors` through the architecture's name map, runs the model on given tokens, and
inspects and copies safetensors files ([docs/SAFETENSORS.md](../../docs/SAFETENSORS.md)).

## Documentation

The site's [JAX page][jaxpr] walks through a capture and a proof about it.
[docs/IR.md](../../docs/IR.md#how-core-aten-and-jax-operators-enter-the-ir) describes how JAX
operators enter the IR, and [docs/PYTORCH.md](../../docs/PYTORCH.md) covers PyTorch capture and
import.

[jaxpr]: https://lean-dojo.github.io/TorchLean/examples/jaxpr/
