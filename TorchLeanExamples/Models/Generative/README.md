# Generative examples

These examples train an autoencoder, reconstruct masked image patches, generate images with
diffusion, and fit normalizing flows. Each uses a small model, and diffusion can write its samples
as PPM images.

## An example

```bash
scripts/lake.sh exe torchlean realnvp --device cpu
```

```text
realnvp (device=cpu): 64 samples, 200 steps, negative log-likelihood 2.363198 -> 1.122668
  max |f⁻¹(f(x)) - x| on the first batch: 0.000000
  sample 0: #[0.091822, 0.641457]
  sample 1: #[-0.849409, 0.333186]
  sample 2: #[0.442302, 0.037762]
  sample 3: #[0.373895, -0.464790]
```

`realnvp` fits `nn.realNVP` to 64 points of two moons, generated in Lean, with Adam on the exact
negative log-likelihood in nats per sample. It then checks that the inverse of the trained flow
returns the training points, and maps four standard normal draws back to samples. `glow` does the
same for `nn.glow` on 16 two-channel `4 × 4` images of crossed stripes.

## Building and using them

| File | Command | Training target |
| --- | --- | --- |
| `Autoencoder.lean` | `autoencoder` | the first 16 values of a flattened CIFAR-10 image, through a four-value latent |
| `MAE.lean` | `mae` | the masked coordinates of a `3 × 4 × 4` CIFAR-10 crop, through one Transformer block and a linear decoder |
| `Diffusion.lean` | `diffusion` | the injected noise at a sampled timestep, on ImageNet-style `64 × 64` images or `4 × 4` CIFAR-10 crops |
| `NormalizingFlow.lean` | `realnvp`, `glow` | the negative log-likelihood of data generated in Lean |

`autoencoder`, `mae` and `diffusion --dataset cifar10` read the CIFAR-10 arrays of the download
script. `diffusion` uses `--dataset imagenet64` when the flag is absent, and reads image folders
converted to `.npy`:

```bash
python3 scripts/datasets/download_example_data.py --cifar10
scripts/lake.sh exe torchlean autoencoder --device cpu --steps 1 --n-total 1
scripts/lake.sh exe torchlean diffusion --device cpu \
  --dataset cifar10 --n-total 1 --steps 1 --hidden-c 2 --T 2

python3 scripts/datasets/torchlean_data_convert.py image-folder \
  --input /path/to/imagenet/train \
  --x-output data/real/imagenet64/imagenet64_train_X.npy \
  --y-output data/real/imagenet64/imagenet64_train_y.npy \
  --height 64 --width 64 --labels-from-dirs --limit 800
```

A longer CUDA run of `diffusion` writes a clean, a noised, a reconstructed and a sampled image:

```bash
scripts/lake.sh -Kcuda=true exe torchlean diffusion --device cuda \
  --dataset cifar10 --n-total 800 --steps 200 --hidden-c 8 --T 100 --beta-end 0.12 \
  --reference-ppm data/examples/diffusion_reference.ppm \
  --noisy-ppm data/examples/diffusion_noisy.ppm \
  --reconstruct-ppm data/examples/diffusion_reconstruct.ppm \
  --sample-ppm data/examples/diffusion_sample.ppm \
  --log data/examples/diffusion_trainlog.json
```

A falling loss measures progress on the training task and nothing more. It does not certify image
quality, generalization, or agreement between the LibTorch CUDA backend and a mathematical model,
and the commands emit no certificates.

## Documentation

The module docstring of each file describes its model and data, and `Diffusion.lean`'s explains
what its small denoiser leaves out. [`../README.md`](../README.md) lists the other model families.
