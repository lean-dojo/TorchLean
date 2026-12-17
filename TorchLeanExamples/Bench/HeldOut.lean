/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.Bench.Step.Harness
public import TorchLeanExamples.Bench.Step.Synthetic
public import TorchLean.NN.Models.GCN.Sequential
public import TorchLean.NN.Models.GraphSAGE
public import TorchLean.NN.Models.UNet
public import TorchLean.NN.Models.T5
public import TorchLean.NN.CLI.Training.Command

/-!
# Held-out architectures (`bench_heldout`)

Architectures that TorchLean's library does not ship as models, written here only against its
public interface (`nn.Builder`, the library's layers, `nn.Layer.ofForward` with `nn.functional`
for the parts that are no library layer), trained for `--steps` updates on the CUDA device with
plain SGD from the weights TorchLean draws (`--save-init` writes them for the PyTorch twins), on
synthetic minibatches that every framework builds from the same SplitMix64 streams
(`Step.Synthetic`): minibatch `k` reads streams `1000 k + 1` (inputs) and `1000 k + 2` (labels).

Every update reads its loss back. For every update the record holds the loss and its binary32
word, the time from before the call to after `LibTorch.synchronize`, and the bytes copied from
the device to the host and the device values read on the host during the update
(`LibTorch.nativeCounter .downloadBytes` and `.hostReads`).

`bench_heldout --arch NAME [--steps 100] [--lr 0.01] [--save-init PATH] [--out FILE]
[--validate]`; `--validate` only builds the model and runs `nn.Sequential.validate` on the host,
and with `--out` writes the state shapes.
-/

@[expose] public section

open TorchLean
open scoped TorchLean.nn.Sequential

namespace TorchLeanExamples.Bench.HeldOut

open Step Step.Synthetic

/-- The command's name. -/
def exeName : String := "bench_heldout"

/-- The architectures, by their `--arch` names. -/
def architectures : List String :=
  ["mixer", "tcn", "node", "lstmlm", "gcn", "sage", "unet", "resnext50", "convnext_t", "perceiver",
    "t5", "swin_t"]

/-- Command-line options. -/
structure Opts where
  arch : String
  steps : Nat := 100
  lr : Float := 0.01
  saveInit? : Option System.FilePath := none
  out? : Option System.FilePath := none
  /-- Only build the model and run its checks (`nn.Sequential.validate`), on the host. -/
  validate : Bool := false
  /-- The runtime flags (`--seed`, `--show-backend`); the device is CUDA. -/
  runtime : Session.Config := {}

/-- Parse the command line. -/
def parse (args : List String) : Except String (Opts × List String) := do
  let (arch?, args) ← CLI.takeFlagValue? args "arch"
  let some arch := arch? | throw s!"{exeName}: --arch NAME is required, one of {architectures}"
  unless architectures.contains arch do
    throw s!"{exeName}: --arch must be one of {architectures}, got {arch}"
  -- Checked before the flags are taken: `--validate` only builds and checks the model.
  let validating := CLI.isFlagPresent args "validate"
  if validating && ["steps", "lr", "save-init"].any (CLI.isFlagPresent args ·) then
    throw s!"{exeName}: --validate builds and checks the model only; it takes no --steps, --lr or \
      --save-init"
  let (steps, args) ← CLI.takeNatFlag args "steps" (default := 100)
  let (lr, args) ← CLI.takePositiveFloatFlag args exeName "lr" (default := 0.01)
  let (saveInit?, args) ← CLI.takePathFlag? args "save-init"
  let (out?, args) ← CLI.takePathFlag? args "out"
  let (validate, args) ← CLI.takeBoolFlag args "validate"
  pure ({ arch, steps, lr, saveInit?, out?, validate }, args)

/-- Minibatch `k`'s input: stream `1000 k + 1`, uniform in `[-1, 1)`. -/
def inputAt (k : Nat) {s : Shape} : Tensor Float s := symmetricTensor (1000 * k + 1)

/-- Minibatch `k`'s one-hot targets over `classes` classes: row `r` is class
`draw (1000 k + 2) r % classes`. -/
def targetAt (k classes : Nat) {s : Shape} : Tensor Float s :=
  oneHotTensor classes (draw (1000 * k + 2))

/-- Minibatch `k`'s one-hot tokens over `vocab` tokens: position `p` holds token
`draw (1000 k + 3) p % vocab`. -/
def tokensAt (k vocab : Nat) {s : Shape} : Tensor Float s :=
  oneHotTensor vocab (draw (1000 * k + 3))

/-- The next tokens of `tokensAt k vocab` over rows of `seq` positions: the token at `p + 1` in
the row, and after the last position of row `b` entry `b` of stream `1000 k + 4`. -/
def nextTokensAt (k vocab seq : Nat) {s : Shape} : Tensor Float s :=
  oneHotTensor vocab fun p =>
    if (p + 1) % seq == 0 then draw (1000 * k + 4) (p / seq) else draw (1000 * k + 3) (p + 1)

/-- Minibatch `k`'s one-hot targets of a segmentation over `classes` classes on channel axis 1 of
`8 × classes × h × w`: pixel `(b, y, x)` is class
`draw (1000 k + 2) (b h w + y w + x) % classes`. -/
def pixelTargetAt (k classes : Nat) {h w : Nat} : Tensor Float [8, classes, h, w] :=
  Tensor.ofFlatFn fun i =>
    let pixels := h * w
    let b := i.val / (classes * pixels)
    let c := (i.val / pixels) % classes
    let p := i.val % pixels
    if draw (1000 * k + 2) (b * pixels + p) % classes == c then 1.0 else 0.0

/-- A tensor uniform in `±1 / √fanIn` from stream `stream`. -/
def scaled (stream fanIn : Nat) {s : Shape} : Tensor Float s :=
  Tensor.ofFlatFn fun i => (2.0 * uniform stream i.val - 1.0) / Float.sqrt fanIn.toFloat

/-! ## Train and record -/

/-- Train `model` for `o.steps` updates of plain SGD on CUDA with `objective` (cross-entropy over
the class axis against one-hot targets), minibatch `k` being `sample k`, and write the record. -/
def train {σ τ : Shape} (o : Opts) (objective : autograd.Model.Loss τ (.value τ))
    (model : nn.Builder (nn.Sequential σ τ))
    (sample : Nat → Sample.Supervised Float σ τ) : IO Unit := do
  if o.validate then
    let built := nn.build 0 model
    let shapes := nn.Sequential.stateShapes built
    match nn.Sequential.validate built with
    | .ok () =>
        IO.println s!"{o.arch}: valid, {shapes.length} state tensors, \
          {(shapes.map Shape.size).sum} values"
        if let some path := o.out? then IO.FS.writeFile path (jsonShapes shapes ++ "\n")
    | .error message => throw <| IO.userError s!"{o.arch}: {message}"
    return
  let trainer := Trainer.create model
    { o.runtime with
      objective := objective, optimizer := optim.sgd { lr := o.lr },
      backend := .maintained .cuda }
  let openStart ← IO.monoNanosNow
  let session ← trainer.open
  let openStop ← IO.monoNanosNow
  if let some path := o.saveInit? then session.save path
  let mut losses : Array Float := #[]
  let mut stepNs : Array Nat := #[]
  let mut downloads : Array Nat := #[]
  let mut hostReads : Array Nat := #[]
  for k in [0:o.steps] do
    let s := sample k
    LibTorch.synchronize
    let d0 ← LibTorch.nativeCounter .downloadBytes
    let h0 ← LibTorch.nativeCounter .hostReads
    let t0 ← IO.monoNanosNow
    let loss ← session.step s (loss := true)
    LibTorch.synchronize
    let t1 ← IO.monoNanosNow
    let d1 ← LibTorch.nativeCounter .downloadBytes
    let h1 ← LibTorch.nativeCounter .hostReads
    losses := losses.push loss
    stepNs := stepNs.push (t1 - t0)
    downloads := downloads.push (d1 - d0)
    hostReads := hostReads.push (h1 - h0)
  let shapes := nn.Sequential.stateShapes trainer.model
  let record := "{" ++ ",".intercalate [
    field "framework" (Trainer.jsonString "TorchLean"), field "arch" (Trainer.jsonString o.arch),
    field "steps" (toString o.steps), Trainer.jsonNumber "lr" o.lr,
    field "inputShape" (jsonNats σ), field "outputShape" (jsonNats τ),
    field "paramCount" (toString (shapes.map Shape.size).sum),
    field "paramShapes" (jsonShapes shapes),
    field "openNs" (toString (openStop - openStart)),
    field "losses" (jsonFloats losses),
    field "lossBits" (jsonNats (losses.toList.map fun x => x.toFloat32.toBits.toNat)),
    field "stepNs" (jsonNats stepNs.toList),
    field "downloadBytes" (jsonNats downloads.toList),
    field "hostReads" (jsonNats hostReads.toList)] ++ "}"
  match o.out? with
  | some path => IO.FS.writeFile path (record ++ "\n")
  | none => IO.println record

/-! ## Shapes checked when the model is built -/

/-- `m` at the shapes `σ' → τ'`, which it must have: a model whose shapes are not those is
`nn.Sequential.invalid` with both, so the trainer's validation reports the mismatch. Lets a block
be stated at the shapes it has without a proof about the window arithmetic of its layers. -/
def castSeq {σ τ : Shape} (σ' τ' : Shape) (kind : String) (m : nn.Sequential σ τ) :
    nn.Sequential σ' τ' :=
  if h : σ = σ' ∧ τ = τ' then by
    obtain ⟨rfl, rfl⟩ := h
    exact m
  else nn.Sequential.invalid σ' τ' kind s!"{kind}: built at {σ} → {τ}, used at {σ'} → {τ'}"

/-! ## Layers that are no library layer -/

/-- The parameter-free layer `x ↦ f x`. -/
def fn {σ τ : Shape} (kind : String)
    (f : ∀ {α : Type} [Storage α] [Context α] {m : Type → Type} [Monad m]
      [Ops (m := m) (α := α)], Ops.Ref (m := m) (α := α) σ → m (Ops.Ref (m := m) (α := α) τ)) :
    nn.Builder (nn.Sequential σ τ) :=
  pure <| nn.Sequential.fromLayer <| nn.Layer.ofForward kind [] .nil fun _ x => f x

/-- Swap the last two axes of `[a, b, c]`. -/
def swap12 (a b c : Nat) : nn.Builder (nn.Sequential [a, b, c] [a, c, b]) :=
  (nn.op (.permute (s := [a, b, c]) (Equiv.swap ⟨1, by simp⟩ ⟨2, by simp⟩) _ rfl)).map
    (castSeq _ _ "Transpose")

/-! ## MLP-Mixer -/

/-- One Mixer block on `batch × tokens × channels`: token mixing (LayerNorm, the tokens axis
through `tokens → tokenHidden → tokens` with GELU) and channel mixing (LayerNorm,
`channels → channelHidden → channels` with GELU), each with a residual connection. -/
def mixerBlock (batch tokens channels tokenHidden channelHidden : Nat) :
    nn.Builder (nn.Sequential [batch, tokens, channels] [batch, tokens, channels]) := do
  let tok ← nn.Sequential![
    nn.layerNorm (batchShape := [batch, tokens]) (normalized := [channels]),
    swap12 batch tokens channels,
    nn.linear tokens tokenHidden (batchShape := [batch, channels]),
    nn.activation .geluTanh,
    nn.linear tokenHidden tokens (batchShape := [batch, channels]),
    swap12 batch channels tokens]
  let ch ← nn.Sequential![
    nn.layerNorm (batchShape := [batch, tokens]) (normalized := [channels]),
    nn.linear channels channelHidden (batchShape := [batch, tokens]),
    nn.activation .geluTanh,
    nn.linear channelHidden channels (batchShape := [batch, tokens])]
  pure (nn.residual tok >>> nn.residual ch)

/-- MLP-Mixer on 8 images of 16 patches of 48 values (4 × 4 × 3): a linear patch embedding to 64
channels, two Mixer blocks (token hidden 32, channel hidden 128), LayerNorm, the mean over the
patches and a linear head of 10 classes. -/
def mixer : nn.Builder (nn.Sequential [8, 16, 48] [8, 10]) := do
  let embed ← nn.linear 48 64 (batchShape := [8, 16])
  let b1 ← mixerBlock 8 16 64 32 128
  let b2 ← mixerBlock 8 16 64 32 128
  let head ← nn.Sequential![
    nn.layerNorm (batchShape := [8, 16]) (normalized := [64]),
    fn (σ := [8, 16, 64]) (τ := [8, 64]) "MeanTokens" fun x =>
      nn.functional.mean x (some [⟨1, by simp⟩]),
    nn.linear 64 10 (batchShape := [8])]
  pure (embed >>> b1 >>> b2 >>> head)

/-! ## Temporal convolutional network -/

/-- A causal dilated convolution of `channels` channels over `length` steps: kernel 3, dilation
`d`, padding `2 d` before the sequence and none after. -/
def causalConv (channels length d : Nat) :
    nn.Builder (nn.Sequential [8, channels, length] [8, channels, length]) :=
  (nn.conv (inChannels := channels) (spatial := [length])
    { outChannels := channels, kernel := ![3], padLow := ![2 * d], padHigh := ![0],
      dilation := ![d] } (batchShape := [8])).map (castSeq _ _ "CausalConv1d")

/-- One TCN residual block (Bai et al. 2018, without weight normalization and dropout). -/
def tcnBlock (channels length d : Nat) :
    nn.Builder (nn.Sequential [8, channels, length] [8, channels, length]) := do
  let inner ← nn.Sequential![
    causalConv channels length d, nn.activation .relu,
    causalConv channels length d, nn.activation .relu]
  pure (nn.residual inner)

/-- A TCN on 8 sequences of 64 steps of 16 features: a 1 × 1 convolution to 32 channels, three
residual blocks of dilation 1, 2 and 4, the mean over time and a linear head of 10 classes. -/
def tcn : nn.Builder (nn.Sequential [8, 16, 64] [8, 10]) := do
  let stem ← (nn.conv (inChannels := 16) (spatial := [64]) { outChannels := 32, kernel := ![1] }
    (batchShape := [8])).map (castSeq [8, 16, 64] [8, 32, 64] "Conv1d")
  let b1 ← tcnBlock 32 64 1
  let b2 ← tcnBlock 32 64 2
  let b3 ← tcnBlock 32 64 4
  let head ← nn.Sequential![
    fn (σ := [8, 32, 64]) (τ := [8, 32]) "MeanTime" fun x =>
      nn.functional.mean x (some [⟨2, by simp⟩]),
    nn.linear 32 10 (batchShape := [8])]
  pure (stem >>> b1 >>> b2 >>> b3 >>> head)

/-! ## Neural ODE -/

/-- `dx/dt = tanh (W₂ tanh (W₁ x + b₁) + b₂)` on `[8, width]`, integrated over `[0, 1]` by four
classical Runge-Kutta steps of `1/4` (Chen et al. 2018 with a fixed-step solver), the four
tensors shared by every evaluation of the field. -/
def odeBlock (width : Nat) : nn.Builder (nn.Sequential [8, width] [8, width]) :=
  pure <| nn.Sequential.fromLayer <| nn.Layer.ofForward "NeuralODE(RK4, 4 steps)"
    [[width, width], [width], [width, width], [width]]
    (.cons (scaled 11 width) (.cons (Tensor.full _ 0) (.cons (scaled 12 width)
      (.cons (Tensor.full _ 0) .nil))))
    fun {α} _ _ {m} _ _ ps x => do
      let .cons w1 (.cons b1 (.cons w2 (.cons b2 .nil))) := ps
      let field (y : Ops.Ref (m := m) (α := α) [8, width]) :
          m (Ops.Ref (m := m) (α := α) [8, width]) := do
        let h ← nn.functional.linear (leadingShape := [8]) y w1 (some b1)
        let h ← Activation.Kind.forward .tanh h
        let h ← nn.functional.linear (leadingShape := [8]) h w2 (some b2)
        Activation.Kind.forward .tanh h
      let axpy (a : α) (u v : Ops.Ref (m := m) (α := α) [8, width]) :
          m (Ops.Ref (m := m) (α := α) [8, width]) := do
        let au ← nn.functional.affine u a 0
        nn.functional.add au v
      let quarter : α := Algebraic.divNat 1 4
      let eighth : α := Algebraic.divNat 1 8
      let sixth : α := Algebraic.divNat 1 24
      let two : α := Algebraic.divNat 2 1
      let mut y := x
      for _ in [0:4] do
        let k1 ← field y
        let k2 ← field (← axpy eighth k1 y)
        let k3 ← field (← axpy eighth k2 y)
        let k4 ← field (← axpy quarter k3 y)
        -- y + h/6 (k1 + 2 k2 + 2 k3 + k4)
        let s ← axpy two k2 k1
        let s ← axpy two k3 s
        let s ← nn.functional.add s k4
        y ← axpy sixth s y
      pure y

/-- A neural ODE classifier on 8 vectors of 32 features: linear to 64, the ODE block, linear to
10 classes. -/
def node : nn.Builder (nn.Sequential [8, 32] [8, 10]) := do
  let up ← nn.linear 32 64 (batchShape := [8])
  let ode ← odeBlock 64
  let head ← nn.linear 64 10 (batchShape := [8])
  pure (up >>> ode >>> head)

/-! ## LSTM language model with tied embeddings -/

/-- An LSTM language model over a vocabulary of 64 on 8 rows of 32 one-hot tokens: the token
table `E : [64, 128]` embeds the tokens (`onehot · E`), one LSTM layer of width 128
(`nn.lstm`), and the logits are `h · Eᵀ`, the same table (Press and Wolf 2017). The state is `E`
followed by the LSTM's. -/
def lstmLM : nn.Builder (nn.Sequential [8, 32, 64] [8, 32, 64]) := do
  let lstm ← nn.lstm 32 128 128 (batchShape := [8])
  pure <| nn.Sequential.fromLayer <| nn.Layer.ofForward "TiedLSTMLM"
    ([64, 128] :: nn.Sequential.stateShapes lstm)
    (.cons (scaled 21 1) (nn.Sequential.initState lstm))
    fun {α} _ _ {m} _ _ ps x => do
      let .cons e rest := ps
      let et ← Ops.apply (m := m) (α := α)
        (.permute (s := [64, 128]) (Equiv.swap ⟨0, by simp⟩ ⟨1, by simp⟩) [128, 64] (by rfl))
        (e, ())
      let embedded ← nn.functional.linear (leadingShape := [8, 32]) x et
      let h ← nn.Sequential.forwardState lstm .train rest embedded
      nn.functional.linear (leadingShape := [8, 32]) h e

/-! ## Graph networks -/

/-- 128 nodes on a ring with chords: node `i` is joined to `i + 1` and `i + 7` (mod 128), each
edge listed both ways. -/
def ringGraph : nn.Graph 128 :=
  nn.Graph.ofList 128 <| (List.range 128).flatMap fun i =>
    [(i, (i + 1) % 128), ((i + 1) % 128, i), (i, (i + 7) % 128), ((i + 7) % 128, i)]

/-- Kipf and Welling's two-layer GCN on `ringGraph`: 32 input features, 16 hidden with ReLU,
7 classes. -/
def gcn : nn.Builder (nn.Sequential [128, 32] [128, 7]) := do
  let g := ringGraph.gcn
  let relu ← nn.activation (s := [128, 16]) .relu
  pure (nn.Sequential.fromLayer (GCN.layer g 32 16 0) >>> relu >>>
    nn.Sequential.fromLayer (GCN.layer g 16 7 1))

/-- PyTorch Geometric's two-layer GraphSAGE (mean aggregation) on `ringGraph`: 32 input
features, 16 hidden with ReLU, 7 classes. -/
def sage : nn.Builder (nn.Sequential [128, 32] [128, 7]) :=
  nn.graphSAGE (inChannels := 32) ringGraph { hiddenChannels := 16, outChannels := 7 }

/-- A 2-d convolution of `8 × c × h × w` to `8 × o × h' × w'`: kernel `k`, stride `s`, padding
`p`, `g` groups, with or without bias. -/
def conv2 (c h w o h' w' k s p : Nat) (g : Nat := 1) (bias : Bool := true) :
    nn.Builder (nn.Sequential [8, c, h, w] [8, o, h', w']) :=
  (nn.conv (inChannels := c) (spatial := [h, w])
    { outChannels := o, kernel := ![k, k], stride := ![s, s], padLow := ![p, p], groups := g,
      bias := bias } (batchShape := [8])).map (castSeq _ _ "Conv2d")

/-- Batch normalization of `8 × c × h × w` (momentum 0.1, epsilon `1e-5`). -/
def bn2 (c h w : Nat) : nn.Builder (nn.Sequential [8, c, h, w] [8, c, h, w]) :=
  (nn.batchNorm (channels := c) (spatial := [h, w]) (batchShape := [8])).map
    (castSeq _ _ "BatchNorm2d")

/-- ReLU at shape `s`. -/
def relu (s : Shape) : nn.Builder (nn.Sequential s s) := nn.activation (s := s) .relu

/-! ## U-Net -/

/-- The library's one-level U-Net (`nn.unet`, Ronneberger et al. 2015 with same padding) on 8
images of `3 × 32 × 32`, base width 32, 2 × 2 pooling and up-convolution, and a 1 × 1
projection to 10 classes at every pixel. -/
def unet : nn.Builder (nn.Sequential [8, 3, 32, 32] [8, 10, 32, 32]) :=
  (nn.unet (d := 2)
    { inChannels := 3, baseChannels := 32, outChannels := 10, spatial := [32, 32],
      pooling := { kernel := ![2, 2], stride := ![2, 2] },
      upsampling := { kernel := ![2, 2], stride := ![2, 2] } } (batchShape := [8])).map
    (castSeq _ _ "UNet")

/-! ## ResNeXt-50 -/

/-- A ResNeXt bottleneck (Xie et al. 2017, 32 groups) on `8 × c × h × h` with grouped width `w`,
`o` output channels and stride `s` (`h' = h / s`): 1 × 1, BN, ReLU, grouped 3 × 3 of stride `s`,
BN, ReLU, 1 × 1, BN, added to the shortcut (a strided 1 × 1 convolution and BN when `project`),
then ReLU. Convolutions without bias, as in torchvision. -/
def bottleneck (c w o h h' s : Nat) (project : Bool) :
    nn.Builder (nn.Sequential [8, c, h, h] [8, o, h', h']) := do
  let branch ← nn.Sequential![
    conv2 c h h w h h 1 1 0 (bias := false), bn2 w h h, relu [8, w, h, h],
    conv2 w h h w h' h' 3 s 1 (g := 32) (bias := false), bn2 w h' h', relu [8, w, h', h'],
    conv2 w h' h' o h' h' 1 1 0 (bias := false), bn2 o h' h']
  let combined ← if project then do
      let shortcut ← nn.Sequential![conv2 c h h o h' h' 1 s 0 (bias := false), bn2 o h' h']
      pure (nn.addBranches branch shortcut (kind := "Bottleneck"))
    else pure (castSeq _ _ "Bottleneck"
      (nn.residual (castSeq [8, c, h, h] [8, c, h, h] "Bottleneck" branch)))
  let out ← relu [8, o, h', h']
  pure (combined >>> out)

/-- `n` bottlenecks from `c` channels at `h × h` to `o` channels at `h' × h'`, the first of stride
`s` with the projection shortcut. -/
def resnextStage (n c w o h h' s : Nat) :
    nn.Builder (nn.Sequential [8, c, h, h] [8, o, h', h']) := do
  let first ← bottleneck c w o h h' s true
  let mut rest : nn.Sequential [8, o, h', h'] [8, o, h', h'] := .id _
  for _ in [1:n] do
    let b ← bottleneck o w o h' h' 1 false
    rest := rest >>> b
  pure (first >>> rest)

/-- ResNeXt-50 (32 × 4d) on 8 CIFAR-sized images, 10 classes: the 7 × 7 stride-2 stem with BN,
ReLU and a 3 × 3 stride-2 max pool, stages of 3, 4, 6 and 3 bottlenecks of grouped width 128, 256,
512 and 1024 and output 256, 512, 1024 and 2048, global average pooling and a linear head. -/
def resnext50 : nn.Builder (nn.Sequential [8, 3, 32, 32] [8, 10]) := do
  let stem ← nn.Sequential![
    conv2 3 32 32 64 16 16 7 2 3 (bias := false), bn2 64 16 16, relu [8, 64, 16, 16],
    (nn.maxPool (channels := 64) (spatial := [16, 16])
      { kernel := ![3, 3], stride := ![2, 2], padLow := ![1, 1] } (batchShape := [8])).map
      (castSeq [8, 64, 16, 16] [8, 64, 8, 8] "MaxPool2d")]
  let s1 ← resnextStage 3 64 128 256 8 8 1
  let s2 ← resnextStage 4 256 256 512 8 4 2
  let s3 ← resnextStage 6 512 512 1024 4 2 2
  let s4 ← resnextStage 3 1024 1024 2048 2 1 2
  let head ← nn.Sequential![
    (nn.globalAvgPool (channels := 2048) (spatial := [1, 1]) (batchShape := [8])).map
      (castSeq [8, 2048, 1, 1] [8, 2048] "AdaptiveAvgPool2d"),
    nn.linear 2048 10 (batchShape := [8])]
  pure (stem >>> s1 >>> s2 >>> s3 >>> s4 >>> head)

/-! ## ConvNeXt-T -/

/-- Axis `i` of the result is axis `toLastPerm i` of `[b, c, h, w]`: `[b, h, w, c]`. -/
def toLastPerm : Equiv.Perm (Fin 4) := (Equiv.swap 2 3).trans (Equiv.swap 1 2)

/-- The inverse of `toLastPerm`: `[b, h, w, c]` to `[b, c, h, w]`. -/
def toFirstPerm : Equiv.Perm (Fin 4) := (Equiv.swap 1 2).trans (Equiv.swap 2 3)

/-- `8 × c × h × w` to `8 × h × w × c`. -/
def toChannelsLast (c h w : Nat) : nn.Builder (nn.Sequential [8, c, h, w] [8, h, w, c]) :=
  (nn.op (.permute (s := [8, c, h, w]) toLastPerm _ rfl)).map
    (castSeq _ _ "ChannelsLast")

/-- `8 × h × w × c` to `8 × c × h × w`. -/
def toChannelsFirst (c h w : Nat) : nn.Builder (nn.Sequential [8, h, w, c] [8, c, h, w]) :=
  (nn.op (.permute (s := [8, h, w, c]) toFirstPerm _ rfl)).map
    (castSeq _ _ "ChannelsFirst")

/-- LayerNorm over the channels of `8 × c × h × w` (ConvNeXt's `channels_first` LayerNorm,
epsilon `1e-6`). -/
def channelNorm (c h w : Nat) : nn.Builder (nn.Sequential [8, c, h, w] [8, c, h, w]) :=
  nn.Sequential![toChannelsLast c h w,
    nn.layerNorm (batchShape := [8, h, w]) (normalized := [c]) (eps := 1e-6),
    toChannelsFirst c h w]

/-- GELU at shape `s`, with the tanh approximation: the exact GELU's operator needs a capability
that a generic layer does not supply (`Op.Supported α (Op.gelu .none)`). -/
def geluExact (s : Shape) : nn.Builder (nn.Sequential s s) :=
  nn.activation (s := s) .geluTanh

/-- A learned per-channel scale `γ ⊙ x` on `8 × h × w × c`, started at `1e-6`. -/
def layerScale (h w c : Nat) : nn.Builder (nn.Sequential [8, h, w, c] [8, h, w, c]) :=
  pure <| nn.Sequential.fromLayer <| nn.Layer.ofForward "LayerScale" [[c]]
    (.cons (Tensor.full _ 1e-6) .nil) fun ps x => do
      let .cons g .nil := ps
      nn.functional.mul x g

/-- A ConvNeXt block (Liu et al. 2022) on `8 × c × h × h`: 7 × 7 depthwise convolution, LayerNorm
over the channels, `c → 4c`, GELU (tanh approximation), `4c → c`, layer scale, plus the input (no
stochastic depth). -/
def convnextBlock (c h : Nat) : nn.Builder (nn.Sequential [8, c, h, h] [8, c, h, h]) := do
  let inner ← nn.Sequential![
    conv2 c h h c h h 7 1 3 (g := c), toChannelsLast c h h,
    nn.layerNorm (batchShape := [8, h, h]) (normalized := [c]) (eps := 1e-6),
    nn.linear c (4 * c) (batchShape := [8, h, h]), geluExact [8, h, h, 4 * c],
    nn.linear (4 * c) c (batchShape := [8, h, h]), layerScale h h c, toChannelsFirst c h h]
  pure (nn.residual inner)

/-- `n` ConvNeXt blocks of `c` channels at `h × h`. -/
def convnextStage (n c h : Nat) : nn.Builder (nn.Sequential [8, c, h, h] [8, c, h, h]) := do
  let mut out : nn.Sequential [8, c, h, h] [8, c, h, h] := .id _
  for _ in [0:n] do
    let b ← convnextBlock c h
    out := out >>> b
  pure out

/-- ConvNeXt-T on 8 CIFAR-sized images, 10 classes: the 4 × 4 stride-4 stem and LayerNorm, stages
of 3, 3, 9 and 3 blocks at 96, 192, 384 and 768 channels with LayerNorm and a 2 × 2 stride-2
convolution between them, global average pooling, LayerNorm and a linear head. -/
def convnextT : nn.Builder (nn.Sequential [8, 3, 32, 32] [8, 10]) := do
  let stem ← nn.Sequential![conv2 3 32 32 96 8 8 4 4 0, channelNorm 96 8 8]
  let s1 ← convnextStage 3 96 8
  let d1 ← nn.Sequential![channelNorm 96 8 8, conv2 96 8 8 192 4 4 2 2 0]
  let s2 ← convnextStage 3 192 4
  let d2 ← nn.Sequential![channelNorm 192 4 4, conv2 192 4 4 384 2 2 2 2 0]
  let s3 ← convnextStage 9 384 2
  let d3 ← nn.Sequential![channelNorm 384 2 2, conv2 384 2 2 768 1 1 2 2 0]
  let s4 ← convnextStage 3 768 1
  let head ← nn.Sequential![
    (nn.globalAvgPool (channels := 768) (spatial := [1, 1]) (batchShape := [8])).map
      (castSeq [8, 768, 1, 1] [8, 768] "AdaptiveAvgPool2d"),
    nn.layerNorm (batchShape := [8]) (normalized := [768]) (eps := 1e-6),
    nn.linear 768 10 (batchShape := [8])]
  pure (stem >>> s1 >>> d1 >>> s2 >>> d2 >>> s3 >>> d3 >>> s4 >>> head)

/-! ## Perceiver -/

/-- Multi-head attention of `8 × q × 64` queries over `8 × k × 64` keys and values with `heads`
heads of width `d = 64 / heads`: projections `Wq, Wk, Wv, Wo` with biases, the softmax of the
products scaled by `1 / √d`, the output projection. -/
def attend {α : Type} [Storage α] [Context α] {m : Type → Type} [Monad m]
    [Ops (m := m) (α := α)] (q k heads d : Nat)
    (hq : Shape.size [8, q, 64] = Shape.size [8, q, heads, d])
    (hk : Shape.size [8, k, 64] = Shape.size [8, k, heads, d])
    (wq wk wv wo : Ops.Ref (m := m) (α := α) [64, 64])
    (bq bk bv bo : Ops.Ref (m := m) (α := α) [64])
    (x : Ops.Ref (m := m) (α := α) [8, q, 64]) (y : Ops.Ref (m := m) (α := α) [8, k, 64]) :
    m (Ops.Ref (m := m) (α := α) [8, q, 64]) := do
  let split {n : Nat} (h : Shape.size [8, n, 64] = Shape.size [8, n, heads, d])
      (z : Ops.Ref (m := m) (α := α) [8, n, 64]) :
      m (Ops.Ref (m := m) (α := α) [8, heads, n, d]) := do
    let r ← Ops.apply (m := m) (α := α) (.reshape (s := [8, n, 64]) (t := [8, n, heads, d]) h)
      (z, ())
    let p ← Ops.apply (m := m) (α := α)
      (.permute (s := [8, n, heads, d]) (Equiv.swap ⟨1, by simp⟩ ⟨2, by simp⟩) [8, heads, n, d]
        rfl) (r, ())
    pure p
  let qh ← split (n := q) hq (Ops.Ref.cast (by rfl)
    (← nn.functional.linear (leadingShape := [8, q]) x wq (some bq)))
  let kh ← split (n := k) hk (Ops.Ref.cast (by rfl)
    (← nn.functional.linear (leadingShape := [8, k]) y wk (some bk)))
  let vh ← split (n := k) hk (Ops.Ref.cast (by rfl)
    (← nn.functional.linear (leadingShape := [8, k]) y wv (some bv)))
  let o ← nn.functional.scaledDotProductAttention (batch := [8, heads]) (rows := q) (keys := k)
    (depth := d) (width := d) (Ops.Ref.cast (by rfl) qh) (Ops.Ref.cast (by rfl) kh)
    (Ops.Ref.cast (by rfl) vh)
  let o : Ops.Ref (m := m) (α := α) [8, heads, q, d] := Ops.Ref.cast (by rfl) o
  let o ← Ops.apply (m := m) (α := α)
    (.permute (s := [8, heads, q, d]) (Equiv.swap ⟨1, by simp⟩ ⟨2, by simp⟩) [8, q, heads, d] rfl)
    (o, ())
  let o ← Ops.apply (m := m) (α := α) (.reshape (s := [8, q, heads, d]) (t := [8, q, 64]) hq.symm)
    (o, ())
  let o ← nn.functional.linear (leadingShape := [8, q]) o wo (some bo)
  pure (Ops.Ref.cast (by rfl) o)

/-- The shapes of one attention block of the Perceiver: LayerNorm of the queries (and with
`cross` of the inputs), `Wq, bq, Wk, bk, Wv, bv, Wo, bo`, LayerNorm and the MLP `64 → 128 → 64`. -/
def attentionShapes (cross : Bool) : List Shape :=
  [[64], [64]] ++ (if cross then [[64], [64]] else []) ++
  [[64, 64], [64], [64, 64], [64], [64, 64], [64], [64, 64], [64],
   [64], [64], [128, 64], [128], [64, 128], [64]]

/-- Initial tensors of `attentionShapes cross` from streams `base + i`: LayerNorms at one and zero,
weights uniform in `±1/√fanIn`, biases zero. -/
def attentionInit (cross : Bool) (base : Nat) : TensorPack Float (attentionShapes cross) :=
  let ln : TensorPack Float [[64], [64]] := .cons (Tensor.full _ 1) (.cons (Tensor.full _ 0) .nil)
  let lin (i fanIn : Nat) {o n : Nat} : TensorPack Float [[o, n], [o]] :=
    .cons (scaled (base + i) fanIn) (.cons (Tensor.full _ 0) .nil)
  let rest : TensorPack Float [[64, 64], [64], [64, 64], [64], [64, 64], [64], [64, 64], [64],
      [64], [64], [128, 64], [128], [64, 128], [64]] :=
    (lin 0 64).append ((lin 1 64).append ((lin 2 64).append ((lin 3 64).append
      (ln.append ((lin 4 64).append (lin 5 128))))))
  match cross with
  | true => ln.append (ln.append rest)
  | false => ln.append rest

/-- One Perceiver block on the `8 × 32 × 64` latents: attention of the normalized latents to the
normalized inputs (`cross`, one head) or to themselves (4 heads), added to the latents, then the
MLP with GELU on the normalized result, added. -/
def perceiverBlock {α : Type} [Storage α] [Context α] {m : Type → Type} [Monad m]
    [Ops (m := m) (α := α)] (cross : Bool)
    (ps : Pack (Ops.Ref (m := m) (α := α)) (attentionShapes cross))
    (latent : Ops.Ref (m := m) (α := α) [8, 32, 64])
    (input : Ops.Ref (m := m) (α := α) [8, 256, 64]) :
    m (Ops.Ref (m := m) (α := α) [8, 32, 64]) := do
  let lnq (g b : Ops.Ref (m := m) (α := α) [64]) : m (Ops.Ref (m := m) (α := α) [8, 32, 64]) := do
    let y ← nn.functional.layerNorm (leading := [8, 32]) (normalized := [64]) latent g b
    pure (Ops.Ref.cast (by rfl) y)
  let fix {s t : Shape} (h : s = t) (r : Ops.Ref (m := m) (α := α) s) :
      Ops.Ref (m := m) (α := α) t :=
    Ops.Ref.cast h r
  match cross, ps with
  | true, .cons g1 (.cons b1 (.cons gi (.cons bi (.cons wq (.cons bq (.cons wk (.cons bk
      (.cons wv (.cons bv (.cons wo (.cons bo (.cons g2 (.cons b2 (.cons w1 (.cons c1
      (.cons w2 (.cons c2 .nil))))))))))))))))) => do
      let q ← lnq g1 b1
      let kv ← nn.functional.layerNorm (leading := [8, 256]) (normalized := [64]) input gi bi
      let a ← attend 32 256 1 64 (by decide) (by decide) wq wk wv wo bq bk bv bo q
        (fix (t := [8, 256, 64]) rfl kv)
      let h : Ops.Ref (m := m) (α := α) [8, 32, 64] ← nn.functional.add latent a
      let z ← nn.functional.layerNorm (leading := [8, 32]) (normalized := [64]) h g2 b2
      let z ← nn.functional.linear (leadingShape := [8, 32]) z w1 (some c1)
      let z ← Ops.apply (m := m) (α := α) (.gelu (s := [8, 32, 128]) .tanh) (z, ())
      let z ← nn.functional.linear (leadingShape := [8, 32]) z w2 (some c2)
      nn.functional.add h (fix (t := [8, 32, 64]) rfl z)
  | false, .cons g1 (.cons b1 (.cons wq (.cons bq (.cons wk (.cons bk
      (.cons wv (.cons bv (.cons wo (.cons bo (.cons g2 (.cons b2 (.cons w1 (.cons c1
      (.cons w2 (.cons c2 .nil))))))))))))))) => do
      let q ← lnq g1 b1
      let a ← attend 32 32 4 16 (by decide) (by decide) wq wk wv wo bq bk bv bo q q
      let h : Ops.Ref (m := m) (α := α) [8, 32, 64] ← nn.functional.add latent a
      let z ← nn.functional.layerNorm (leading := [8, 32]) (normalized := [64]) h g2 b2
      let z ← nn.functional.linear (leadingShape := [8, 32]) z w1 (some c1)
      let z ← Ops.apply (m := m) (α := α) (.gelu (s := [8, 32, 128]) .tanh) (z, ())
      let z ← nn.functional.linear (leadingShape := [8, 32]) z w2 (some c2)
      nn.functional.add h (fix (t := [8, 32, 64]) rfl z)

/-- The Perceiver's shapes: the input projection `16 → 64` (weight, bias), the learned latents
`32 × 64`, one cross-attention block, two self-attention blocks, the final LayerNorm and the head
`64 → 10`. -/
def perceiverShapes : List Shape :=
  [[64, 16], [64], [32, 64]] ++ attentionShapes true ++ attentionShapes false ++
    attentionShapes false ++ [[64], [64], [10, 64], [10]]

/-- A Perceiver (Jaegle et al. 2021) on 8 arrays of 256 positions of 16 features: a linear
projection of the inputs to 64, 32 learned latents of width 64 that cross-attend once to the
inputs and then attend to themselves in two blocks of 4 heads, LayerNorm, the mean of the latents
and a linear head of 10 classes. -/
def perceiver : nn.Builder (nn.Sequential [8, 256, 16] [8, 10]) :=
  pure <| nn.Sequential.fromLayer <| nn.Layer.ofForward "Perceiver" perceiverShapes
    ((Pack.cons (scaled 31 16) (.cons (Tensor.full _ 0) (.cons (scaled 32 1) .nil)) :
        TensorPack Float [[64, 16], [64], [32, 64]]).append
      ((attentionInit true 40).append ((attentionInit false 50).append
        ((attentionInit false 60).append
          (.cons (Tensor.full _ 1) (.cons (Tensor.full _ 0) (.cons (scaled 33 64)
            (.cons (Tensor.full _ 0) .nil))))))))
    fun {α} _ _ {m} _ _ ps x => do
      let (head3, rest) := Pack.split (F := Ops.Ref (m := m) (α := α))
        (ss₁ := [[64, 16], [64], [32, 64]]) (ss₂ := _) ps
      let .cons wIn (.cons bIn (.cons latents .nil)) := head3
      let (cross, rest) := Pack.split (F := Ops.Ref (m := m) (α := α))
        (ss₁ := attentionShapes true) (ss₂ := _) rest
      let (self1, rest) := Pack.split (F := Ops.Ref (m := m) (α := α))
        (ss₁ := attentionShapes false) (ss₂ := _) rest
      let (self2, rest) := Pack.split (F := Ops.Ref (m := m) (α := α))
        (ss₁ := attentionShapes false) (ss₂ := _) rest
      let .cons gf (.cons bf (.cons wh (.cons bh .nil))) := rest
      let input ← nn.functional.linear (leadingShape := [8, 256]) x wIn (some bIn)
      let lat ← nn.functional.broadcastTo (t := [8, 32, 64]) latents
      let lat ← perceiverBlock true cross lat input
      let lat ← perceiverBlock false self1 lat input
      let lat ← perceiverBlock false self2 lat input
      let lat ← nn.functional.layerNorm (leading := [8, 32]) (normalized := [64]) lat gf bf
      let pooled ← nn.functional.mean lat (some [⟨1, by simp⟩])
      nn.functional.linear (leadingShape := [8]) pooled wh (some bh)

/-! ## T5-style encoder-decoder -/

/-- The shapes of one T5-style encoder layer of width 64, 4 heads of 16 and feed-forward width
128: the query, key, value and output weights, the two feed-forward weights and the two RMSNorm
scales; no biases. -/
abbrev t5EncoderShapes : List Shape :=
  [[64, 64], [64, 64], [64, 64], [64, 64], [128, 64], [64, 128], [64], [64]]

/-- The shapes of one decoder layer: self-attention and cross-attention weights, the feed-forward
weights and the three RMSNorm scales. -/
abbrev t5DecoderShapes : List Shape :=
  [[64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64],
    [128, 64], [64, 128], [64], [64], [64]]

/-- The state of `t5`: the shared table `64 × 64`, the encoder's bias table `32 × 4`, two encoder
layers, the encoder's final RMSNorm, the decoder's bias table, two decoder layers and the
decoder's final RMSNorm. -/
abbrev t5Shapes : List Shape :=
  [[64, 64], [32, 4]] ++ t5EncoderShapes ++ t5EncoderShapes ++ [[64], [32, 4]] ++
    t5DecoderShapes ++ t5DecoderShapes ++ [[64]]

/-- The initial tensors of a shape list: rank-1 tensors (RMSNorm scales) at one, the rest uniform
in `±1/√(last extent)` from streams `base, base + 1, ...`. -/
def initOf (base : Nat) : (ss : List Shape) → TensorPack Float ss
  | [] => .nil
  | s :: rest =>
      let t : Tensor Float s := match s with
        | [_] => Tensor.full _ 1
        | _ => scaled base (s.getLast?.getD 1)
      .cons t (initOf (base + 1) rest)

/-- The encoder layer of the eight tensors `ps`. -/
def t5Encoder {α : Type} [Storage α] [Context α] {m : Type → Type} [Monad m]
    [Ops (m := m) (α := α)] (ps : Pack (Ops.Ref (m := m) (α := α)) t5EncoderShapes) :
    Transformer.EncoderLayer (Ops.Ref (m := m) (α := α)) 4 64 16 128 :=
  match ps with
  | .cons q (.cons k (.cons v (.cons o (.cons w1 (.cons w2 (.cons n1 (.cons n2 .nil))))))) =>
      { selfAttention := { queryWeight := q, keyWeight := k, valueWeight := v, outputWeight := o }
        feedForward := { linear1Weight := w1, linear2Weight := w2 }
        norm1Scale := n1, norm2Scale := n2 }

/-- The decoder layer of the thirteen tensors `ps`. -/
def t5Decoder {α : Type} [Storage α] [Context α] {m : Type → Type} [Monad m]
    [Ops (m := m) (α := α)] (ps : Pack (Ops.Ref (m := m) (α := α)) t5DecoderShapes) :
    Transformer.DecoderLayer (Ops.Ref (m := m) (α := α)) 4 64 16 128 :=
  match ps with
  | .cons q (.cons k (.cons v (.cons o (.cons cq (.cons ck (.cons cv (.cons co
      (.cons w1 (.cons w2 (.cons n1 (.cons n2 (.cons n3 .nil)))))))))))) =>
      { selfAttention := { queryWeight := q, keyWeight := k, valueWeight := v, outputWeight := o }
        crossAttention :=
          { queryWeight := cq, keyWeight := ck, valueWeight := cv, outputWeight := co }
        feedForward := { linear1Weight := w1, linear2Weight := w2 }
        norm1Scale := n1, norm2Scale := n2, norm3Scale := n3 }

/-- A T5-style encoder-decoder (Raffel et al. 2020, v1.0) over a vocabulary of 64 on 8 pairs of 16
source and 16 target one-hot tokens, given as one `8 × 32 × 64` array (the source rows first): one
table embeds both (`onehot · E`), two encoder and two decoder layers of width 64 with 4 heads,
pre-norm RMSNorm (epsilon `1e-6`), no biases, unscaled scores plus T5's relative position bias (32
buckets, maximum distance 128; bidirectional in the encoder, causal in the decoder, none in the
cross-attention), ReLU feed-forward networks of width 128, a final RMSNorm per stack, and the head
`E` on the decoder output scaled by `1/8`. The library's `Transformer.Encoder.forward`,
`Transformer.Decoder.forward`, `T5.positionBias` and `T5.relativePositionBuckets`. -/
def t5 : nn.Builder (nn.Sequential [8, 32, 64] [8, 16, 64]) :=
  pure <| nn.Sequential.fromLayer <| nn.Layer.ofForward "T5Style" t5Shapes (initOf 70 t5Shapes)
    fun {α} _ _ {m} _ _ ps x => do
      let split {ss₁ ss₂ : List Shape} (p : Pack (Ops.Ref (m := m) (α := α)) (ss₁ ++ ss₂)) :=
        Pack.split (F := Ops.Ref (m := m) (α := α)) (ss₁ := ss₁) (ss₂ := ss₂) p
      let (front, rest) := split (ss₁ := [[64, 64], [32, 4]]) ps
      let .cons e (.cons encTable .nil) := front
      let (enc1, rest) := split (ss₁ := t5EncoderShapes) rest
      let (enc2, rest) := split (ss₁ := t5EncoderShapes) rest
      let (mid, rest) := split (ss₁ := [[64], [32, 4]]) rest
      let .cons encNorm (.cons decTable .nil) := mid
      let (dec1, rest) := split (ss₁ := t5DecoderShapes) rest
      let (dec2, rest) := split (ss₁ := t5DecoderShapes) rest
      let .cons decNorm .nil := rest
      let eps : α := Rat.cast (1 / 1000000 : Rat)
      let one : α := Algebraic.divNat 1 1
      let et ← Ops.apply (m := m) (α := α)
        (.permute (s := [64, 64]) (Equiv.swap ⟨0, by simp⟩ ⟨1, by simp⟩) [64, 64] (by rfl))
        (e, ())
      let src ← nn.functional.narrow x ⟨1, by simp⟩ 0 16
      let tgt ← nn.functional.narrow x ⟨1, by simp⟩ 16 16
      let src : Ops.Ref (m := m) (α := α) [8, 16, 64] := Ops.Ref.cast (by rfl) src
      let tgt : Ops.Ref (m := m) (α := α) [8, 16, 64] := Ops.Ref.cast (by rfl) tgt
      let src ← nn.functional.linear (leadingShape := [8, 16]) src et
      let tgt ← nn.functional.linear (leadingShape := [8, 16]) tgt et
      let encBias ← T5.positionBias (m := m) (α := α) encTable
        (T5.relativePositionBuckets 16 16 true 128 (by decide))
      let memory ← Transformer.Encoder.forward [t5Encoder enc1, t5Encoder enc2] src none
        (normalizeFirst := true) (rmsNorm := true) (positionBias := some encBias)
        (scale := some one) (eps := eps)
      let memory ← Transformer.norm (m := m) (α := α) true encNorm none memory eps
      let decBias ← T5.positionBias (m := m) (α := α) decTable
        (T5.relativePositionBuckets 16 16 false 128 (by decide))
      let hidden ← Transformer.Decoder.forward [t5Decoder dec1, t5Decoder dec2] tgt memory
        (some (Attention.causalMask 16)) none (normalizeFirst := true) (rmsNorm := true)
        (positionBias := some decBias) (scale := some one) (eps := eps)
      let hidden ← Transformer.norm (m := m) (α := α) true decNorm none hidden eps
      let hidden ← nn.functional.affine hidden (Algebraic.divNat 1 8) 0
      nn.functional.linear (leadingShape := [8, 16]) hidden e

/-! ## Swin-T -/

/-- Swin's relative position index of a `w × w` window: entry `(i, j)` is
`(yᵢ - yⱼ + w - 1) (2w - 1) + (xᵢ - xⱼ + w - 1)` for the positions `i = yᵢ w + xᵢ`. -/
def relativeIndex (w : Nat) (hpos : 0 < (2 * w - 1) * (2 * w - 1)) :
    Tensor (Fin ((2 * w - 1) * (2 * w - 1))) [w * w, w * w] :=
  Tensor.ofFlatFn fun k =>
    let i := k.val / (w * w)
    let j := k.val % (w * w)
    let dy := i / w + w - 1 - j / w
    let dx := i % w + w - 1 - j % w
    ⟨(dy * (2 * w - 1) + dx) % ((2 * w - 1) * (2 * w - 1)), Nat.mod_lt _ hpos⟩

/-- The region label of pixel `(y, x)` of an `r × r` map in the shifted-window mask of Swin:
three bands per axis at `r - w` and `r - s`. -/
def regionLabel (r w s y x : Nat) : Nat :=
  let band (v : Nat) := if v < r - w then 0 else if v < r - s then 1 else 2
  3 * band y + band x

/-- Swin's attention mask of the shifted windows of an `r × r` map in windows of `w` with shift
`s`: for window `n` and positions `i, j` of it, `0` when the two pixels lie in the same region and
`-100` otherwise. -/
def shiftMask {α : Type} [Storage α] [Context α] (r w s nw : Nat) :
    Tensor α [nw * nw, w * w, w * w] :=
  Tensor.ofFlatFn fun k =>
    let n := k.val / (w * w * (w * w))
    let i := (k.val / (w * w)) % (w * w)
    let j := k.val % (w * w)
    let wy := n / nw
    let wx := n % nw
    let label (p : Nat) := regionLabel r w s (wy * w + p / w) (wx * w + p % w)
    if label i == label j then 0 else Rat.cast (-100 : Rat)

/-- `torch.roll(x, -s, dim)` for axis 1 or 2 of `8 × r × r × c`: entries `s ..` then `0 .. s`. -/
def rollBack {α : Type} [Storage α] [Context α] {m : Type → Type} [Monad m]
    [Ops (m := m) (α := α)] (r c s : Nat) (axis : Fin 2) (hs : s ≤ r)
    (x : Ops.Ref (m := m) (α := α) [8, r, r, c]) : m (Ops.Ref (m := m) (α := α) [8, r, r, c]) := do
  match axis with
  | ⟨0, _⟩ =>
      let a ← nn.functional.narrow x ⟨1, by simp⟩ s (r - s) (by simp [Shape.extent]; omega)
      let b ← nn.functional.narrow x ⟨1, by simp⟩ 0 s (by simp [Shape.extent]; omega)
      let joined ← nn.functional.catAfter (lead := [8]) (tail := [r, c]) (a := r - s) (b := s)
        (Ops.Ref.cast (by rfl) a) (Ops.Ref.cast (by rfl) b)
      pure (Ops.Ref.cast (by simp [Shape.dim]; omega) joined)
  | ⟨1, _⟩ =>
      let a ← nn.functional.narrow x ⟨2, by simp⟩ s (r - s) (by simp [Shape.extent]; omega)
      let b ← nn.functional.narrow x ⟨2, by simp⟩ 0 s (by simp [Shape.extent]; omega)
      let joined ← nn.functional.catAfter (lead := [8, r]) (tail := [c]) (a := r - s) (b := s)
        (Ops.Ref.cast (by rfl) a) (Ops.Ref.cast (by rfl) b)
      pure (Ops.Ref.cast (by simp [Shape.dim]; omega) joined)

/-- The shapes of a Swin block of `c` channels, `heads` heads and window `w`: LayerNorm, the qkv
map `c → 3c` with bias, the relative position bias table, the output map, LayerNorm and the MLP
`c → 4c → c`. -/
abbrev swinShapes (c heads w : Nat) : List Shape :=
  [[c], [c], [3 * c, c], [3 * c], [(2 * w - 1) * (2 * w - 1), heads], [c, c], [c],
    [c], [c], [4 * c, c], [4 * c], [c, 4 * c], [c]]

/-- The initial tensors of `swinShapes`: LayerNorms at one and zero, weights uniform in
`±1/√fanIn` from streams `base + i`, biases zero, the bias table uniform in `±0.02`. -/
def swinInit (c heads w base : Nat) : TensorPack Float (swinShapes c heads w) :=
  .cons (Tensor.full _ 1) <| .cons (Tensor.full _ 0) <| .cons (scaled base c) <|
  .cons (Tensor.full _ 0) <|
  .cons (Tensor.ofFlatFn fun i => 0.02 * (2.0 * uniform (base + 1) i.val - 1.0)) <|
  .cons (scaled (base + 2) c) <| .cons (Tensor.full _ 0) <| .cons (Tensor.full _ 1) <|
  .cons (Tensor.full _ 0) <| .cons (scaled (base + 3) c) <| .cons (Tensor.full _ 0) <|
  .cons (scaled (base + 4) (4 * c)) <| .cons (Tensor.full _ 0) .nil

/-- A Swin block (Liu et al. 2021) on `8 × r × r × c` with `heads` heads of width `d`, windows of
`w` (`nw = r / w` per axis) and cyclic shift `s` (`0` for none): LayerNorm, the shifted windows,
multi-head attention in each window with the relative position bias (and the shifted-window mask),
the reverse shift, added to the input, then LayerNorm and the MLP with GELU (tanh approximation),
added. -/
def swinBlock (r c heads d w nw s : Nat) (base : Nat)
    (h1 : Shape.size [8, r, r, c] = Shape.size [8, nw, w, nw, w, c] := by decide)
    (h2 : Shape.size [8, nw, nw, w, w, c] = Shape.size [8 * (nw * nw), w * w, c] :=
      by decide)
    (h3 : Shape.size [8 * (nw * nw), w * w, c] =
      Shape.size [8 * (nw * nw), w * w, heads, d] := by decide)
    (h4 : Shape.size [8 * (nw * nw), heads, w * w, w * w] =
      Shape.size [8, nw * nw, heads, w * w, w * w] := by decide)
    (h5 : Shape.size [nw * nw, w * w, w * w] = Shape.size [nw * nw, 1, w * w, w * w] :=
      by decide)
    (hs : s ≤ r := by decide) (hc : 3 * c = c + c + c := by omega)
    (hpos : 0 < (2 * w - 1) * (2 * w - 1) := by decide) :
    nn.Builder (nn.Sequential [8, r, r, c] [8, r, r, c]) :=
  pure <| nn.Sequential.fromLayer <| nn.Layer.ofForward s!"SwinBlock(shift={s})"
    (swinShapes c heads w) (swinInit c heads w base)
    fun {α} _ _ {m} _ _ ps x => do
      let .cons g1 (.cons b1 (.cons wqkv (.cons bqkv (.cons table (.cons wo (.cons bo
        (.cons g2 (.cons b2 (.cons w1 (.cons c1 (.cons w2 (.cons c2 .nil)))))))))))) := ps
      let B := 8 * (nw * nw)
      let N := w * w
      let y ← nn.functional.layerNorm (leading := [8, r, r]) (normalized := [c]) x g1 b1
      let y : Ops.Ref (m := m) (α := α) [8, r, r, c] := Ops.Ref.cast (by rfl) y
      let y ← if s == 0 then pure y else do
        let y ← rollBack r c s 0 hs y
        rollBack r c s 1 hs y
      -- Windows: [8, nw, w, nw, w, c] → [8, nw, nw, w, w, c] → [B, N, c].
      let y ← Ops.apply (m := m) (α := α)
        (.reshape (s := [8, r, r, c]) (t := [8, nw, w, nw, w, c]) h1)
        (y, ())
      let y ← Ops.apply (m := m) (α := α)
        (.permute (s := [8, nw, w, nw, w, c]) (Shape.adjacentSwap [8, nw, w, nw, w, c] 2)
          [8, nw, nw, w, w, c] (by tensor_shape)) (y, ())
      let y ← Ops.apply (m := m) (α := α) (.reshape (s := [8, nw, nw, w, w, c]) (t := [B, N, c]) h2)
        (y, ())
      let qkv ← nn.functional.linear (leadingShape := [B, N]) y wqkv (some bqkv)
      let qkv : Ops.Ref (m := m) (α := α) [B, N, 3 * c] := Ops.Ref.cast (by rfl) qkv
      let qkv : Ops.Ref (m := m) (α := α) [B, N, c + c + c] := Ops.Ref.cast (by simp [hc]) qkv
      let part (start : Nat) (h : start + c ≤ c + c + c) :
          m (Ops.Ref (m := m) (α := α) [B, heads, N, d]) := do
        let z ← nn.functional.narrow qkv ⟨2, by simp⟩ start c (by simpa [Shape.extent] using h)
        let z ← Ops.apply (m := m) (α := α) (.reshape (s := [B, N, c]) (t := [B, N, heads, d]) h3)
          (Ops.Ref.cast (by rfl) z, ())
        Ops.apply (m := m) (α := α)
          (.permute (s := [B, N, heads, d]) (Shape.adjacentSwap [B, N, heads, d] 1)
            [B, heads, N, d] (by tensor_shape)) (z, ())
      let q ← part 0 (by omega)
      let k ← part c (by omega)
      let v ← part (c + c) (by omega)
      let kt ← Ops.apply (m := m) (α := α)
        (.permute (s := [B, heads, N, d]) (Shape.adjacentSwap [B, heads, N, d] 2)
          [B, heads, d, N] (by tensor_shape)) (k, ())
      let scale : α := (1 : α) / Attention.scaleDenominator d
      let scores ← Ops.apply (m := m) (α := α)
        (.scaledMatmul (batchA := [B, heads]) (batchB := [B, heads]) (batch := [B, heads])
          (m := N) (n := d) (p := N) false false (fun h => nomatch h) (fun h => nomatch h)
          (Shape.CanBroadcastTo.refl _) (Shape.CanBroadcastTo.refl _))
        (q, kt, .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar scale)), ())
      let bias ← T5.positionBias (m := m) (α := α) table (relativeIndex w hpos)
      let bias ← Ops.apply (m := m) (α := α)
        (.broadcast (s := [heads, N, N]) (t := [B, heads, N, N])
          (Shape.BroadcastTo.proof).dims (Shape.BroadcastTo.proof).broadcastDims) (bias, ())
      let scores ← Ops.apply (m := m) (α := α) (.add (s := [B, heads, N, N])) (scores, bias, ())
      let scores ← if s == 0 then pure scores else do
        let sc ← Ops.apply (m := m) (α := α)
          (.reshape (s := [B, heads, N, N]) (t := [8, nw * nw, heads, N, N]) h4) (scores, ())
        let mask ← Ops.const (m := m) (α := α) (shiftMask (α := α) r w s nw)
        let mask ← Ops.apply (m := m) (α := α)
          (.reshape (s := [nw * nw, N, N]) (t := [nw * nw, 1, N, N]) h5) (mask, ())
        let mask ← Ops.apply (m := m) (α := α)
          (.broadcast (s := [nw * nw, 1, N, N]) (t := [8, nw * nw, heads, N, N])
            (Shape.BroadcastTo.proof).dims (Shape.BroadcastTo.proof).broadcastDims) (mask, ())
        let sc ← Ops.apply (m := m) (α := α) (.add (s := [8, nw * nw, heads, N, N])) (sc, mask, ())
        Ops.apply (m := m) (α := α)
          (.reshape (s := [8, nw * nw, heads, N, N]) (t := [B, heads, N, N]) h4.symm) (sc, ())
      let o ← nn.functional.attentionFromScores (batch := [B, heads]) (rows := N) (keys := N)
        (width := d) scores v
      let o ← Ops.apply (m := m) (α := α)
        (.permute (s := [B, heads, N, d]) (Shape.adjacentSwap [B, heads, N, d] 1)
          [B, N, heads, d] (by tensor_shape)) (o, ())
      let o ← Ops.apply (m := m) (α := α)
        (.reshape (s := [B, N, heads, d]) (t := [B, N, c]) h3.symm)
        (o, ())
      let o ← nn.functional.linear (leadingShape := [B, N]) o wo (some bo)
      let o : Ops.Ref (m := m) (α := α) [B, N, c] := Ops.Ref.cast (by rfl) o
      -- Windows back: [B, N, c] → [8, nw, nw, w, w, c] → [8, nw, w, nw, w, c] → [8, r, r, c].
      let o ← Ops.apply (m := m) (α := α)
        (.reshape (s := [B, N, c]) (t := [8, nw, nw, w, w, c]) h2.symm)
        (o, ())
      let o ← Ops.apply (m := m) (α := α)
        (.permute (s := [8, nw, nw, w, w, c]) (Shape.adjacentSwap [8, nw, nw, w, w, c] 2)
          [8, nw, w, nw, w, c] (by tensor_shape)) (o, ())
      let o ← Ops.apply (m := m) (α := α)
        (.reshape (s := [8, nw, w, nw, w, c]) (t := [8, r, r, c]) h1.symm)
        (o, ())
      let o ← if s == 0 then pure o else do
        let o ← rollBack r c (r - s) 0 (by omega) o
        rollBack r c (r - s) 1 (by omega) o
      let h : Ops.Ref (m := m) (α := α) [8, r, r, c] ← nn.functional.add x o
      let z ← nn.functional.layerNorm (leading := [8, r, r]) (normalized := [c]) h g2 b2
      let z ← nn.functional.linear (leadingShape := [8, r, r]) z w1 (some c1)
      let z ← Ops.apply (m := m) (α := α) (.gelu (s := [8, r, r, 4 * c]) .tanh) (z, ())
      let z ← nn.functional.linear (leadingShape := [8, r, r]) z w2 (some c2)
      let z : Ops.Ref (m := m) (α := α) [8, r, r, c] := Ops.Ref.cast (by rfl) z
      nn.functional.add h z

/-- Swin's patch merging of `8 × r × r × c` (`q = r / 2`): the four pixels of each 2 × 2 cell
concatenated in Swin's order (`x[0::2, 0::2]`, `x[1::2, 0::2]`, `x[0::2, 1::2]`,
`x[1::2, 1::2]`), LayerNorm over the `4c` values and a linear map to `2c` without bias. -/
def patchMerging (r c q : Nat) (base : Nat)
    (h1 : Shape.size [8, r, r, c] = Shape.size [8, q, 2, q, 2, c] := by decide)
    (h2 : Shape.size [8, q, q, 2, 2, c] = Shape.size [8, q, q, 4 * c] := by decide) :
    nn.Builder (nn.Sequential [8, r, r, c] [8, q, q, 2 * c]) :=
  pure <| nn.Sequential.fromLayer <| nn.Layer.ofForward "PatchMerging"
    [[4 * c], [4 * c], [2 * c, 4 * c]]
    (.cons (Tensor.full _ 1) (.cons (Tensor.full _ 0) (.cons (scaled base (4 * c)) .nil)))
    fun {α} _ _ {m} _ _ ps x => do
      let .cons g (.cons b (.cons wr .nil)) := ps
      let y ← Ops.apply (m := m) (α := α)
        (.reshape (s := [8, r, r, c]) (t := [8, q, 2, q, 2, c]) h1)
        (x, ())
      -- [8, q, hy, q, hx, c] → [8, q, q, hy, hx, c] → [8, q, q, hx, hy, c]
      let y ← Ops.apply (m := m) (α := α)
        (.permute (s := [8, q, 2, q, 2, c]) (Shape.adjacentSwap [8, q, 2, q, 2, c] 2)
          [8, q, q, 2, 2, c] (by tensor_shape)) (y, ())
      let y ← Ops.apply (m := m) (α := α)
        (.permute (s := [8, q, q, 2, 2, c]) (Shape.adjacentSwap [8, q, q, 2, 2, c] 3)
          [8, q, q, 2, 2, c] (by tensor_shape)) (y, ())
      let y ← Ops.apply (m := m) (α := α)
        (.reshape (s := [8, q, q, 2, 2, c]) (t := [8, q, q, 4 * c]) h2)
        (y, ())
      let y ← nn.functional.layerNorm (leading := [8, q, q]) (normalized := [4 * c]) y g b
      let y ← nn.functional.linear (leadingShape := [8, q, q]) (Ops.Ref.cast (by rfl) y) wr
      pure (Ops.Ref.cast (by rfl) y)

/-- Swin-T on 8 CIFAR-sized images, 10 classes: a 2 × 2 patch embedding to 96 channels with
LayerNorm (16 × 16 tokens), stages of 2, 2, 6 and 2 blocks at 96, 192, 384 and 768 channels with
3, 6, 12 and 24 heads, windows of 4 with shift 2 in every second block, Swin's rule of one window
without shift where the map is no larger than the window (the last two stages, windows of 4 and
2), patch merging between stages, LayerNorm, the mean over the tokens and a linear head. -/
def swinT : nn.Builder (nn.Sequential [8, 3, 32, 32] [8, 10]) := do
  let embed ← nn.Sequential![conv2 3 32 32 96 16 16 2 2 0, toChannelsLast 96 16 16,
    nn.layerNorm (batchShape := [8, 16, 16]) (normalized := [96])]
  let s1a ← swinBlock 16 96 3 32 4 4 0 100
  let s1b ← swinBlock 16 96 3 32 4 4 2 110
  let m1 ← patchMerging 16 96 8 120
  let s2a ← swinBlock 8 192 6 32 4 2 0 130
  let s2b ← swinBlock 8 192 6 32 4 2 2 140
  let m2 ← patchMerging 8 192 4 150
  let mut s3 : nn.Sequential [8, 4, 4, 384] [8, 4, 4, 384] := .id _
  for i in [0:6] do
    let b ← swinBlock 4 384 12 32 4 1 0 (160 + 10 * i)
    s3 := s3 >>> b
  let m3 ← patchMerging 4 384 2 230
  let s4a ← swinBlock 2 768 24 32 2 1 0 240
  let s4b ← swinBlock 2 768 24 32 2 1 0 250
  let head ← nn.Sequential![
    nn.layerNorm (batchShape := [8, 2, 2]) (normalized := [768]),
    fn (σ := [8, 2, 2, 768]) (τ := [8, 768]) "MeanTokens" fun x =>
      nn.functional.mean x (some [⟨1, by simp⟩, ⟨2, by simp⟩]),
    nn.linear 768 10 (batchShape := [8])]
  pure (embed >>> s1a >>> s1b >>> m1 >>> s2a >>> s2b >>> m2 >>> s3 >>> m3 >>> s4a >>> s4b >>> head)

/-! ## The command -/

/-- Run the architecture `o.arch`, or with `--validate` check it. -/
def run (runtime : Session.Config) (o : Opts) : IO Unit := do
  let o := { o with runtime }
  match o.arch with
  | "mixer" => train o (.crossEntropy 1) mixer fun k =>
      { input := inputAt k, target := targetAt k 10 }
  | "tcn" => train o (.crossEntropy 1) tcn fun k => { input := inputAt k, target := targetAt k 10 }
  | "node" => train o (.crossEntropy 1) node fun k =>
      { input := inputAt k, target := targetAt k 10 }
  | "lstmlm" => train o (.crossEntropy 2) lstmLM fun k =>
      { input := tokensAt k 64, target := nextTokensAt k 64 32 }
  | "gcn" => train o (.crossEntropy 1) gcn fun k => { input := inputAt k, target := targetAt k 7 }
  | "sage" => train o (.crossEntropy 1) sage fun k => { input := inputAt k, target := targetAt k 7 }
  | "unet" => train o (.crossEntropy 1) unet fun k =>
      { input := inputAt k, target := pixelTargetAt k 10 }
  | "resnext50" => train o (.crossEntropy 1) resnext50 fun k =>
      { input := inputAt k, target := targetAt k 10 }
  | "convnext_t" => train o (.crossEntropy 1) convnextT fun k =>
      { input := inputAt k, target := targetAt k 10 }
  | "perceiver" => train o (.crossEntropy 1) perceiver fun k =>
      { input := inputAt k, target := targetAt k 10 }
  | "t5" => train o (.crossEntropy 2) t5 fun k =>
      { input := tokensAt k 64, target := targetAt k 64 }
  | "swin_t" => train o (.crossEntropy 1) swinT fun k =>
      { input := inputAt k, target := targetAt k 10 }
  | other => throw <| IO.userError s!"{exeName}: unknown architecture {other}"

/-- `bench_heldout`. It trains on CUDA: `--device` defaults to `cuda` and accepts nothing else. -/
def main (args : List String) : IO UInt32 :=
  CLI.Training.runWithParser exeName args parse
    (fun _ => s!"{exeName} (device=cuda)") run pure (requirements := { device? := some .cuda })

end TorchLeanExamples.Bench.HeldOut
