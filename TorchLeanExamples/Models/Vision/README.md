# Vision examples

These are image classifiers, from LeNet-5 to a small ViT. Three of them train on crops of the
prepared CIFAR-10 images, and the other six learn a synthetic two-class task, so they need no data.

## An example

```bash
scripts/lake.sh exe torchlean lenet5 --device cpu
```

```text
lenet5 (device=cpu): 8 samples, 30 steps, loss 0.471528 -> 0.000015
```

`lenet5` trains `CNN.Config.leNet5` on eight `32 × 32` grey images for 30 full-batch steps with
Adam on the cross-entropy, and prints the loss before and after. An image of class 0 is bright in
its left half, one of class 1 in its right half.

## Building and using them

| File | Commands | Data |
| --- | --- | --- |
| `CNN.lean` | `cnn` | the top-left `8 × 8` crop of CIFAR-10, through `nn.cnn` |
| `ResNet.lean` | `resnet` | the same crop, through a convolutional stem, two residual stages, global average pooling and a linear classifier |
| `ViT.lean` | `vit` | the top-left `4 × 4` crop, as four `2 × 2` patches and a class token through two Transformer blocks (`nn.vit`) |
| `Classic.lean` | `lenet5`, `alexnet`, `vgg11` | synthetic images: `32 × 32` grey for LeNet-5, `64 × 64` and `32 × 32` colour for AlexNet and VGG-11, whose channel counts are divided by 16 |
| `Efficient.lean` | `mobilenetv2`, `efficientnetb0`, `densenet121` | the same synthetic task on `3 × 32 × 32` images, through `nn.mbconvNet` and `nn.denseNet` with channel counts divided by 8 |

The CIFAR commands read the `.npy` arrays the download script writes under `data/real/cifar10/`:

```bash
python3 scripts/datasets/download_example_data.py --cifar10
scripts/lake.sh exe torchlean cnn --device cpu --n-total 1 --steps 1
scripts/lake.sh -Kcuda=true exe torchlean vit --device cuda --n-total 1 --steps 1
scripts/lake.sh -Kcuda=true exe torchlean mobilenetv2 --device cuda
```

`cnn`, `resnet` and `vit` take the data, training and runtime flags their `--help` lists, among them
`--log PATH` for the `TrainLog` JSON. The six synthetic commands take only the runtime flags:
`--device`, `--arithmetic`, `--precision`, `--mixed` and `--show-backend`.

## Documentation

The module docstring of each file describes its model and data. The CIFAR loader and its crop are in
`../RealData.lean`, and [`../README.md`](../README.md) lists the other model families.
