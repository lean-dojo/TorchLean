/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.Models.Classical.KMeans
public import TorchLeanExamples.Models.Classical.Perceptron
public import TorchLeanExamples.Models.Graph.GAT
public import TorchLeanExamples.Models.Multimodal.CLIP
public import TorchLeanExamples.Models.Sequence.BERT
public import TorchLeanExamples.Models.Sequence.LLaMA
public import TorchLeanExamples.Models.Sequence.Word2Vec
public import TorchLeanExamples.Models.Supervised.MLP
public import TorchLeanExamples.Models.Supervised.KAN
public import TorchLeanExamples.Models.Supervised.LSTMRegression
public import TorchLeanExamples.Models.Supervised.TwoGPUs
public import TorchLeanExamples.Models.Vision.CNN
public import TorchLeanExamples.Models.Vision.Classic
public import TorchLeanExamples.Models.Vision.Efficient
public import TorchLeanExamples.Models.Vision.ResNet
public import TorchLeanExamples.Models.Vision.ViT
public import TorchLeanExamples.Models.Sequence.Recurrent
public import TorchLeanExamples.Models.Sequence.Transformer
public import TorchLeanExamples.Models.Sequence.GPT2Saved
public import TorchLeanExamples.Models.Sequence.TextGPT2
public import TorchLeanExamples.Models.Sequence.Mamba
public import TorchLeanExamples.Models.Sequence.GPTAdder
public import TorchLeanExamples.Models.Sequence.CharGPT
public import TorchLeanExamples.Models.Generative.Autoencoder
public import TorchLeanExamples.Models.Generative.MAE
public import TorchLeanExamples.Models.Generative.Diffusion
public import TorchLeanExamples.Models.Generative.NormalizingFlow
public import TorchLeanExamples.Models.Operators.ComplexRegression
public import TorchLeanExamples.Models.Operators.FNOBurgers
public import TorchLeanExamples.Models.Operators.PINNPoisson
public import TorchLeanExamples.Models.RL.PPOCartPole
public import TorchLeanExamples.Models.RL.PPOGridWorld
public import TorchLeanExamples.Models.RL.A2CGridWorld
public import TorchLeanExamples.Models.RL.OffPolicyPointMass
public import TorchLeanExamples.Models.RL.TreeSearchNim
public import TorchLeanExamples.Models.RL.DQNReplay
public import TorchLeanExamples.Models.RL.DynamicProgramming
public import TorchLeanExamples.Models.RL.TabularGridWorld
public import TorchLeanExamples.Models.RL.DQNGridWorld
public import TorchLeanExamples.Models.RL.Bandits
public import TorchLeanExamples.DeepDives.AutogradTransforms
public import TorchLeanExamples.DeepDives.Floats.Float32Semantics
public import TorchLeanExamples.DeepDives.GraphSemantics
public import TorchLeanExamples.DeepDives.IRAxisOps
public import TorchLeanExamples.DeepDives.Sequential
public import TorchLeanExamples.DeepDives.TorchIRPyTorch
public import TorchLeanExamples.Tree.Bench
public import TorchLeanExamples.Profiler.Overhead
public import TorchLeanExamples.Profiler.Train
public import TorchLeanExamples.Reveal.Order
public import TorchLeanExamples.Quickstart.Autograd
public import TorchLeanExamples.Quickstart.CustomOps
public import TorchLeanExamples.Quickstart.MLP
public import TorchLeanExamples.Quickstart.Tensors
public import TorchLeanExamples.Data.Loaders.CSV
public import TorchLeanExamples.Data.Loaders.NPY
public import TorchLeanExamples.Data.Loaders.CIFARImages
public import TorchLeanExamples.Interop.PyTorch.Roundtrip
public import TorchLeanExamples.Interop.JAX
public import TorchLeanExamples.Interop.Imported
public import TorchLeanExamples.Interop.Safetensors
public import TorchLeanExamples.Bench.Classify
public import TorchLeanExamples.Bench.FrozenLake
public import TorchLeanExamples.Bench.CharGPT
public import TorchLeanExamples.Bench.CharCNN
public import TorchLeanExamples.Bench.BurgersPINN
public import TorchLeanExamples.Bench.Image
public import TorchLeanExamples.Bench.Logits
public import TorchLeanExamples.Bench.Flow
public import TorchLeanExamples.Bench.FNO
public import TorchLeanExamples.Bench.ResNet20
public import TorchLeanExamples.Bench.GAT
public import TorchLeanExamples.Bench.PPO
public import TorchLeanExamples.Bench.Pendulum
public import TorchLeanExamples.Bench.Gemm
public import TorchLeanExamples.Bench.HeldOut
public import TorchLeanExamples.Bench.Step.Speed
public import TorchLeanExamples.Bench.Step.Wide

/-!
# TorchLean Example Runner

Command registry and dispatcher for the `torchlean` executable. Each example keeps its own
namespace, and the runner picks one by its subcommand name, such as `mlp` or `gpt2`. Run
`scripts/lake.sh exe torchlean --list` for every name. `TorchLeanExamples.RunnerMain` supplies the
global executable entry point.
-/

@[expose] public section

open System

namespace TorchLeanExamples.Runner
open TorchLean

/-- One runnable example, as the dispatcher sees it. -/
structure Command where
  /-- Subcommand typed by the user, for example `quickstart_mlp`. -/
  name : String
  /-- One-line summary shown next to the name in the usage text (`--list` prints names only). -/
  description : String
  /-- The example's entry point, whose return value becomes the process exit status. -/
  run : List String → IO UInt32
  /-- Whether the interactive chooser asks for a device: the example accepts `--device` and runs on
  more than one. CUDA-only examples take `--device cuda` themselves. -/
  offersDeviceChoice : Bool := false

/-- A titled section of the usage listing, so related examples appear together. -/
structure CommandGroup where
  /-- Section heading, for example "Quickstarts". -/
  title : String
  /-- Examples in this section, in the order they should be listed. -/
  commands : List Command

/--
Wrap an example whose `main` returns `Unit`: finishing without an exception counts as success.
-/
def unitCommand (name description : String) (run : List String → IO Unit)
    (offersDeviceChoice : Bool := false) : Command :=
  { name, description, offersDeviceChoice
    run := fun args => do
      run args
      pure 0 }

/--
Wrap an example that reports its own exit status, typically because it can fail a numeric check.
-/
def statusCommand (name description : String) (run : List String → IO UInt32)
    (offersDeviceChoice : Bool := false) : Command :=
  { name, description, run, offersDeviceChoice }

/-- The full example catalogue, in listing order.

An example is registered here and only here: `usage`, `--list` and the dispatcher all read this
list, so they cannot drift apart. -/
def commandGroups : List CommandGroup :=
  [
    { title := "Quickstarts"
      commands :=
        [ unitCommand "quickstart_tensors" "construct, transform, and print typed tensors"
            TorchLeanExamples.Quickstart.Tensors.main
        , unitCommand "quickstart_autograd" "differentiate tensor functions and model losses"
            TorchLeanExamples.Quickstart.Autograd.main
        , unitCommand "quickstart_mlp" "train and evaluate a small regression MLP"
            TorchLeanExamples.Quickstart.MLP.main (offersDeviceChoice := true)
        , unitCommand "quickstart_custom_ops" "declare your own operators and train with them"
            TorchLeanExamples.Quickstart.CustomOps.main (offersDeviceChoice := true)
        ] }
  , { title := "Famous models on small datasets"
      commands :=
        [ unitCommand "perceptron" "train Rosenblatt's perceptron on separable points"
            Models.Classical.Perceptron.main (offersDeviceChoice := true)
        , unitCommand "kmeans" "cluster points by k-means++ and Lloyd, then by gradient"
            Models.Classical.KMeans.main (offersDeviceChoice := true)
        , unitCommand "gat" "classify Zachary's karate club by a graph attention network"
            Models.Graph.GAT.main
        , unitCommand "clip" "align paired views by CLIP's contrastive two-tower model"
            Models.Multimodal.CLIP.main
        , unitCommand "bert" "pretrain BERT by masked-LM and next-sentence prediction"
            Models.Sequence.BERT.main
        , unitCommand "word2vec" "learn word vectors by skip-gram with negative sampling"
            Models.Sequence.Word2Vec.main
        , unitCommand "llama" "train a LLaMA-style decoder on arithmetic progressions"
            Models.Sequence.LLaMA.main
        ] }
  , { title := "Supervised and vision"
      commands :=
        [ statusCommand "mlp" "train an MLP on supervised CSV data"
            Models.Supervised.MLP.main (offersDeviceChoice := true)
        , statusCommand "kan" "train a Kolmogorov-Arnold network on CSV data"
            Models.Supervised.KAN.main (offersDeviceChoice := true)
        , statusCommand "lstm_regression" "forecast a scalar sequence with an LSTM"
            Models.Supervised.LSTMRegression.main (offersDeviceChoice := true)
        , unitCommand "two_gpus" "train on one GPU while a second evaluates snapshots"
            Models.Supervised.TwoGPUs.main
        , statusCommand "cnn" "train a convolutional image classifier"
            Models.Vision.CNN.main (offersDeviceChoice := true)
        , unitCommand "lenet5" "train LeNet-5 (nn.cnn) on synthetic images"
            Models.Vision.Classic.mainLeNet5 (offersDeviceChoice := true)
        , unitCommand "alexnet" "train a narrow AlexNet (nn.cnn) on synthetic images"
            Models.Vision.Classic.mainAlexNet (offersDeviceChoice := true)
        , unitCommand "vgg11" "train a narrow VGG-11 (nn.cnn) on synthetic images"
            Models.Vision.Classic.mainVGG11 (offersDeviceChoice := true)
        , unitCommand "mobilenetv2" "train a narrow MobileNetV2 (nn.mbconvNet) on synthetic images"
            Models.Vision.Efficient.mainMobileNetV2 (offersDeviceChoice := true)
        , unitCommand "efficientnetb0" "train a narrow EfficientNet-B0 (nn.mbconvNet)"
            Models.Vision.Efficient.mainEfficientNetB0 (offersDeviceChoice := true)
        , unitCommand "densenet121" "train a narrow DenseNet-121 (nn.denseNet) on synthetic images"
            Models.Vision.Efficient.mainDenseNet121 (offersDeviceChoice := true)
        , statusCommand "resnet" "train a residual image classifier"
            Models.Vision.ResNet.main (offersDeviceChoice := true)
        , statusCommand "vit" "train a compact vision transformer"
            Models.Vision.ViT.main (offersDeviceChoice := true)
        ] }
  , { title := "Sequence"
      commands :=
        [ statusCommand "rnn" "train a vanilla recurrent text model"
            (Models.Sequence.Recurrent.main .rnn) (offersDeviceChoice := true)
        , statusCommand "lstm" "train an LSTM text model"
            (Models.Sequence.Recurrent.main .lstm) (offersDeviceChoice := true)
        , statusCommand "transformer" "train a small transformer text model"
            Models.Sequence.Transformer.main (offersDeviceChoice := true)
        , statusCommand "chargpt" "train an indexed character-level GPT"
            Models.Sequence.CharGPT.main (offersDeviceChoice := true)
        , statusCommand "gpt2" "train and sample a byte-level GPT"
            Models.Sequence.GPT2.main (offersDeviceChoice := true)
        , statusCommand "gpt2_saved" "load a saved GPT checkpoint and generate text"
            Models.Sequence.GPT2Saved.main (offersDeviceChoice := true)
        , statusCommand "text_gpt2" "train a GPT on a GPT-2 BPE-tokenized text corpus"
            Models.Sequence.TextGPT2.main
        , statusCommand "gpt_adder" "train a GPT on digit addition"
            Models.Sequence.GPTAdder.main
        , statusCommand "mamba" "train a compact Mamba-style sequence model"
            Models.Sequence.Mamba.main (offersDeviceChoice := true)
        ] }
  , { title := "Generative and operator learning"
      commands :=
        [ statusCommand "autoencoder" "reconstruct a compact vector of CIFAR values"
            Models.Generative.Autoencoder.main (offersDeviceChoice := true)
        , statusCommand "mae" "train a masked image autoencoder"
            Models.Generative.MAE.main (offersDeviceChoice := true)
        , statusCommand "diffusion" "train and sample an image diffusion model"
            Models.Generative.Diffusion.main (offersDeviceChoice := true)
        , unitCommand "realnvp" "fit a RealNVP normalizing flow to two moons and sample it"
            Models.Generative.NormalizingFlow.realNVPMain (offersDeviceChoice := true)
        , unitCommand "glow" "fit a Glow normalizing flow to striped images and sample it"
            Models.Generative.NormalizingFlow.glowMain (offersDeviceChoice := true)
        , statusCommand "fno1d_burgers" "learn the one-dimensional Burgers operator"
            Models.Operators.FNOBurgers.main (offersDeviceChoice := true)
        , unitCommand "pinn" "train a neural field from an equation and boundary conditions"
            Models.Operators.PINNPoisson.main (offersDeviceChoice := true)
        , unitCommand "complex_regression" "fit complex parameters using a real loss"
            Models.Operators.ComplexRegression.main
        ] }
  , { title := "Reinforcement learning"
      commands :=
        [ statusCommand "ppo_cartpole" "train and evaluate PPO on CartPole"
            Models.RL.PPOCartPole.main (offersDeviceChoice := true)
        , statusCommand "ppo_gridworld" "train PPO against a checked GridWorld contract"
            Models.RL.PPOGridWorld.main (offersDeviceChoice := true)
        , statusCommand "a2c_gridworld" "train A2C, PPO without its clip, on the GridWorld"
            Models.RL.A2CGridWorld.main (offersDeviceChoice := true)
        , statusCommand "ddpg_point_mass" "train DDPG on a point mass"
            (Models.RL.OffPolicyPointMass.main .ddpg) (offersDeviceChoice := true)
        , statusCommand "td3_point_mass" "train TD3, twin critics and target smoothing, on it"
            (Models.RL.OffPolicyPointMass.main .td3) (offersDeviceChoice := true)
        , statusCommand "sac_point_mass" "train SAC, a squashed Gaussian with entropy, on it"
            (Models.RL.OffPolicyPointMass.main .sac) (offersDeviceChoice := true)
        , statusCommand "uct_nim" "play Nim by UCT, a tree search with random rollouts"
            (Models.RL.TreeSearchNim.main .uct)
        , statusCommand "alphazero_nim" "train AlphaZero, PUCT search and self-play, on Nim"
            (Models.RL.TreeSearchNim.main .alphaZero) (offersDeviceChoice := true)
        , statusCommand "dqn_replay" "print replay-buffer sizes and DQN minibatch losses"
            Models.RL.DQNReplay.main
        , statusCommand "dqn_gridworld" "train DQN on the 4x4 GridWorld"
            (Models.RL.DQNGridWorld.main false) (offersDeviceChoice := true)
        , statusCommand "double_dqn_gridworld" "train Double DQN on the 4x4 GridWorld"
            (Models.RL.DQNGridWorld.main true) (offersDeviceChoice := true)
        , statusCommand "dynamic_programming" "solve GridWorld by value and policy iteration"
            Models.RL.DynamicProgramming.main
        , statusCommand "tabular_gridworld" "learn GridWorld by Q-learning, SARSA and Double Q"
            Models.RL.TabularGridWorld.main
        , statusCommand "bandits" "compare epsilon-greedy, UCB1 and Thompson sampling"
            Models.RL.Bandits.main
        ] }
  , { title := "External graphs and weights"
      commands :=
        [ unitCommand "pytorch_roundtrip" "run Lean models on checked-in PyTorch state dicts"
            Interop.PyTorch.Roundtrip.main
        , unitCommand "jaxpr" "import captured JAX graphs and compare their Lean outputs"
            Interop.JAX.main
        , unitCommand "imported" "run or train an imported model (an ONNX import, say) on NPY data"
            Interop.Imported.main (offersDeviceChoice := true)
        , unitCommand "safetensors"
            "run Hugging Face GPT-2, BERT or LLaMA weights in the TorchLean model"
            Interop.Safetensors.main
        ] }
  , { title := "Data"
      commands :=
        [ unitCommand "data_csv" "load and validate supervised CSV tensors"
            Data.Loaders.CSV.main (offersDeviceChoice := true)
        , unitCommand "data_npy" "load and validate NumPy tensor files"
            Data.Loaders.NPY.main (offersDeviceChoice := true)
        , unitCommand "data_cifar10" "load prepared CIFAR-10 image tensors"
            Data.Loaders.CIFARImages.main (offersDeviceChoice := true)
        ] }
  , { title := "Deep dives"
      commands :=
        [ unitCommand "autograd_transforms" "run Jacobian, Hessian, JVP, HVP and detach examples"
            DeepDives.AutogradTransforms.main
        , unitCommand "float32_semantics" "inspect executable binary32 semantics"
            DeepDives.Floats.Float32Semantics.main
        , unitCommand "sequential" "evaluate a sequential model, then train it"
            DeepDives.Sequential.main (offersDeviceChoice := true)
        , unitCommand "ir_axis_ops" "evaluate axis operations as graphs of registered operators"
            DeepDives.IRAxisOps.main
        , unitCommand "graph_semantics"
            "evaluate a graph and propagate its interval bounds"
            DeepDives.GraphSemantics.main
        , unitCommand "torch_ir_pytorch" "export TorchLean IR for PyTorch execution"
            DeepDives.TorchIRPyTorch.main
        , statusCommand "tree_bench" "time tree arenas on the host and the device"
            TorchLeanExamples.Tree.Bench.main (offersDeviceChoice := true)
        , statusCommand "reveal_order" "reveal the order a kernel adds in from its outputs"
            TorchLeanExamples.Reveal.Order.main
        ] }
  , { title := "Benchmarks under the paired-training protocol"
      commands :=
        [ statusCommand "bench_mlp" "train a 784-256-256-10 MLP on MNIST or Fashion-MNIST"
            TorchLeanExamples.Bench.Classify.mainMLP (offersDeviceChoice := true)
        , statusCommand "bench_lenet5" "train LeNet-5 on MNIST or Fashion-MNIST"
            TorchLeanExamples.Bench.Classify.mainLeNet5 (offersDeviceChoice := true)
        , statusCommand "bench_frozenlake" "run value iteration on Gymnasium's FrozenLake table"
            TorchLeanExamples.Bench.FrozenLake.main
        , statusCommand "bench_gpt" "train Karpathy's character GPT on tiny Shakespeare"
            TorchLeanExamples.Bench.CharGPT.main (offersDeviceChoice := true)
        , statusCommand "bench_charcnn" "train Zhang et al.'s character CNN on AG News"
            TorchLeanExamples.Bench.CharCNN.main (offersDeviceChoice := true)
        , statusCommand "bench_pinn" "train Raissi et al.'s Burgers PINN (Adam, then L-BFGS)"
            TorchLeanExamples.Bench.BurgersPINN.main (offersDeviceChoice := true)
        , statusCommand "bench_vgg11" "train VGG-11 on CIFAR-10"
            TorchLeanExamples.Bench.Image.mainVGG11 (offersDeviceChoice := true)
        , statusCommand "bench_vit" "train a ViT of 4 x 4 patches on CIFAR-10"
            TorchLeanExamples.Bench.Image.mainViT (offersDeviceChoice := true)
        , statusCommand "bench_cifar_mlp" "train a 3072-1024-1024-10 MLP on CIFAR-10"
            TorchLeanExamples.Bench.Image.mainCIFARMLP (offersDeviceChoice := true)
        , statusCommand "bench_cifar_cnn" "train a three-stage CNN on CIFAR-10"
            TorchLeanExamples.Bench.Image.mainCIFARCNN (offersDeviceChoice := true)
        , statusCommand "bench_logits" "compare a classifier's logits across minibatch sizes"
            TorchLeanExamples.Bench.Logits.main (offersDeviceChoice := true)
        , statusCommand "bench_autoencoder" "train a dense autoencoder on MNIST"
            TorchLeanExamples.Bench.Image.mainAutoencoder (offersDeviceChoice := true)
        , statusCommand "bench_realnvp" "fit RealNVP to a two-dimensional density"
            TorchLeanExamples.Bench.Flow.main (offersDeviceChoice := true)
        , statusCommand "bench_fno" "train Li et al.'s FNO on Burgers' equation"
            TorchLeanExamples.Bench.FNO.main (offersDeviceChoice := true)
        , statusCommand "bench_resnet20" "train He et al.'s ResNet-20 on CIFAR-10"
            TorchLeanExamples.Bench.ResNet20.main (offersDeviceChoice := true)
        , statusCommand "bench_gat" "train Velickovic et al.'s GAT on Cora"
            TorchLeanExamples.Bench.GAT.main (offersDeviceChoice := true)
        , statusCommand "bench_ppo" "train PPO on Gymnasium's CartPole-v1 under the protocol"
            TorchLeanExamples.Bench.PPO.main (offersDeviceChoice := true)
        , statusCommand "bench_sac" "train SAC on Pendulum-v1 at rl-baselines3-zoo's settings"
            (TorchLeanExamples.Bench.Pendulum.main .sac) (offersDeviceChoice := true)
        , statusCommand "bench_td3" "train TD3 on Pendulum-v1 at rl-baselines3-zoo's settings"
            (TorchLeanExamples.Bench.Pendulum.main .td3) (offersDeviceChoice := true)
        , statusCommand "bench_gemm" "time the reproducible matrix product and compare its bits"
            TorchLeanExamples.Bench.Gemm.main
        , statusCommand "bench_step" "time one training step of five architectures on CUDA"
            TorchLeanExamples.Bench.Step.Speed.main
        , statusCommand "bench_wide" "time the seven models of the cross-framework comparison"
            TorchLeanExamples.Bench.Step.Wide.main
        , statusCommand "bench_heldout" "train twelve architectures written on the public API"
            TorchLeanExamples.Bench.HeldOut.main
        ] }
  , { title := "Profiling"
      commands :=
        [ unitCommand "profile_train" "profile a training loop under a schedule"
            TorchLeanExamples.Profiler.Train.main (offersDeviceChoice := true)
        , unitCommand "profile_overhead" "measure the profiler's cost on a training step"
            TorchLeanExamples.Profiler.Overhead.main (offersDeviceChoice := true)
        , statusCommand "profile" "compare two profiler summaries: profile compare BASE CAND"
            fun args => do
              match ← TorchLean.Profiler.route args with
              | some code => pure code
              | none =>
                IO.eprintln TorchLean.Profiler.Options.usage
                pure 2
        ] }
  ]

/-- Usage lines for one group: a blank separator, the heading, then one line per example. -/
def commandGroupUsage (group : CommandGroup) : List String :=
  [ "", group.title ++ ":" ] ++
    group.commands.map fun command => s!"  {command.name} - {command.description}"

/-- Every registered subcommand name, used by `--list`. -/
def commandNames : List String :=
  commandGroups.flatMap fun group => group.commands.map (·.name)

/-- The help text, assembled from `commandGroups` so it always matches what can actually be run. -/
def usage : String :=
  String.intercalate "\n"
    ([ "TorchLean runnable examples"
    , ""
    , "Usage:"
    , "  scripts/lake.sh exe torchlean <example> [flags...]"
    , "  scripts/lake.sh exe torchlean --choose <example> [flags...]"
    , "  scripts/lake.sh exe torchlean <example> --help"
    , "  scripts/lake.sh exe torchlean --list"
    , ""
    , "Start here:"
    , "  scripts/lake.sh exe torchlean quickstart_tensors"
    , "  scripts/lake.sh exe torchlean quickstart_autograd"
    , "  scripts/lake.sh exe torchlean quickstart_mlp --steps 20"
    ] ++ commandGroups.flatMap commandGroupUsage ++
    [ ""
    , "Runtime flags:"
    , "  --choose                         ask for a device when the example supports --device"
    , s!"  --device auto|{Backend.Device.choices}"
    , "  --arithmetic native|ieee|complex"
    , "      arithmetic availability depends on the example; check its --help"
    , "  --seed N"
    , "  --show-backend"
    , "  --profile[=DIR]                  profile the example into DIR (default profile), as"
    , "      DIR/trace-N.json and DIR/summary-N.json; TORCHLEAN_PROFILE=DIR does the same"
    , ""
    , "Verification commands live under `scripts/lake.sh exe verify -- list`."
    , "Use `scripts/lake.sh exe torchlean <example> --help` for command-specific flags."
    ])

/-- Runtime flags that consume the following command-line token. -/
def prefixFlagTakesValue (a : String) : Bool :=
  a == "--device" ||
  a == "--arithmetic" ||
  a == "--seed"

/--
Split CLI arguments into `(prefixFlags, command, commandArgs)`, or `none` if no command name
appears.

Runtime flags may come before the command name, so `torchlean mlp --device cpu` and
`torchlean --device cpu mlp` both work.
-/
def splitCommandArgs? (args : List String) : Option (List String × String × List String) :=
  let rec /-- Scan for the command name, with the flags before it in reverse in `prefixRev`. -/
  go (prefixRev : List String) : List String → Option (List String × String × List String)
    | .nil => none
    | a :: b :: rest =>
        if prefixFlagTakesValue a then
          go (b :: a :: prefixRev) rest
        else if a.startsWith "-" then
          go (a :: prefixRev) (b :: rest)
        else
          some (prefixRev.reverse, a, b :: rest)
    | a :: rest =>
        if a.startsWith "-" then
          go (a :: prefixRev) rest
        else
          some (prefixRev.reverse, a, rest)
  go [] args

/-- Whether the arguments already select a device, as `--device` or `--device=...`. -/
def hasDeviceFlag : List String → Bool
  | .nil => false
  | "--device" :: _ => true
  | a :: rest =>
      a.startsWith "--device=" || hasDeviceFlag rest

/-- Read one line, treating EOF as the default answer. -/
def readPromptLine : IO String := do
  try
    let line ← (← IO.getStdin).getLine
    pure line.trimAscii.toString
  catch _ =>
    pure ""

/-- Prompt for CPU or CUDA and return the matching `--device` arguments, asking again after any
other answer. An empty answer picks CPU. -/
partial def askDevice : IO (List String) := do
  IO.println "Runtime device:"
  IO.println "  1) CPU    portable default"
  IO.println "  2) CUDA   GPU runtime, requires `scripts/lake.sh -Kcuda=true exe ...`"
  IO.print "Select device [1]: "
  (← IO.getStdout).flush
  match (← readPromptLine).toLower with
  | "" | "1" | "cpu" => pure ["--device", "cpu"]
  | "2" | "cuda" => pure ["--device", "cuda"]
  | _ =>
      IO.println "Please choose 1/cpu or 2/cuda."
      askDevice

/-- Look up a subcommand across every group, taking the first match. -/
def findCommand (name : String) : List CommandGroup → Option Command
  | .nil => none
  | group :: rest =>
      match group.commands.find? (·.name == name) with
      | some command => some command
      | none => findCommand name rest

/-- Whether `--choose` should prompt for a device: the command is registered with
`offersDeviceChoice`, and the arguments hold no help flag and no device flag.

A `--device` with a missing value counts as a device flag, so the command's own parser reports it.
-/
def needsDeviceChoice (args : List String) : Bool :=
  if CLI.isHelpRequested args || hasDeviceFlag args then
    false
  else
    match splitCommandArgs? args with
    | none => false
    | some (_, name, _) =>
        match findCommand name commandGroups with
        | none => false
        | some command => command.offersDeviceChoice

/-- Prepend the chooser's device arguments when `needsDeviceChoice args` holds. -/
def applyDeviceChoice (args deviceArgs : List String) : List String :=
  if needsDeviceChoice args then deviceArgs ++ args else args

/-- Fill in a missing device choice for a registered command that supports `--device`.

Help requests, fixed-runtime commands, a missing command name and unknown names never prompt.
-/
def chooseDevice (args : List String) : IO (List String) := do
  if !needsDeviceChoice args then return args
  IO.println "TorchLean runtime chooser"
  pure (applyDeviceChoice args (← askDevice))

/-- Run one example by name, printing the usage text and failing if the name is unknown. -/
def runCommand (cmd : String) (args : List String) : IO UInt32 := do
  match findCommand cmd commandGroups with
  | some command => command.run args
  | none =>
      IO.eprintln s!"Unknown example: {cmd}"
      IO.eprintln ""
      IO.eprintln usage
      pure 1

/-- Run `action` under the profiler when `config?` asks for it, print the table of each saved
capture and say where the files went. -/
def profiled (config? : Option TorchLean.Profiler.Config) (action : IO UInt32) : IO UInt32 := do
  let some config := config? | action
  let (code, reports) ← TorchLean.Profiler.run config action
  for report in reports do
    IO.println report.table
  if let some dir := config.output?.orElse fun _ => config.summary? then
    IO.println s!"profile: {reports.size} captures written to {dir}"
  pure code

/-- Entry point of the `torchlean` executable.

The runner answers `--help` before the command name and a leading `--list` itself, and it drops
`--choose` and `--profile[=DIR]` wherever they appear. With `--profile`, or with
`TORCHLEAN_PROFILE=DIR` or `TORCHLEAN_PROFILE_SUMMARY=DIR` set, the example runs under
`TorchLean.Profiler.run`, configured by the other `TORCHLEAN_PROFILE_*` variables
(`Profiler.Config.fromEnv`). All other arguments
go to the example: runtime flags written before the command name come first, then the example's
own arguments. -/
def main (args : List String) : IO UInt32 := do
  let args := CLI.dropDashDash args
  let choose := args.contains "--choose" && !CLI.isHelpRequested args
  let args := args.filter (· != "--choose")
  let (profileDir, args) := TorchLean.Profiler.takeFlag args
  match args with
  | .nil =>
      IO.eprintln TorchLeanExamples.Runner.usage
      pure 1
  | "--help" :: _ | "-h" :: _ =>
      IO.println TorchLeanExamples.Runner.usage
      pure 0
  | "--list" :: _ =>
      commandNames.forM IO.println
      pure 0
  | _ =>
      let args ←
        if choose then
          TorchLeanExamples.Runner.chooseDevice args
        else
          pure args
      match TorchLeanExamples.Runner.splitCommandArgs? args with
      | none =>
          IO.eprintln TorchLeanExamples.Runner.usage
          pure 1
      | some (pref, cmd, commandArgs) =>
          if CLI.isHelpRequested pref then
            IO.println TorchLeanExamples.Runner.usage
            pure 0
          else
            -- `profile compare` reads profiles; it is never profiled itself.
            let config? ←
              if cmd == "profile" then pure none
              else do
                -- The flag's directory wins over `TORCHLEAN_PROFILE`; the other variables stay.
                let env ← TorchLean.Profiler.Config.fromEnv
                match TorchLean.Profiler.Config.ofDir? profileDir with
                | some flag => pure (some { env.getD flag with output? := flag.output? })
                | none => pure env
            profiled config? (runCommand cmd (pref ++ commandArgs))

end TorchLeanExamples.Runner
