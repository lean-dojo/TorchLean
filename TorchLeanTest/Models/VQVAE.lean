/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.VQVAE.Autograd
public import TorchLean.NN.Builder
public import TorchLean.NN.Sequential.Literal
public import TorchLeanTest.Harness

/-!
# A VQ-VAE learns a codebook

`run` trains a VQ-VAE (`VQVAE.Autograd.Networks`) on eight points of `ℝ⁴`, two near each of four
centers, with the objective `VQVAE.Autograd.Networks.lossProgram` on the CPU tape: 300 full-batch
Adam updates in binary64, each at the nearest codes of the state before it. The encoder is
`linear 4 6`, ReLU, `linear 6 2`, the decoder `linear 2 6`, ReLU, `linear 6 4`, and the codebook
has four codes of width two, seeded with the encoder outputs of one point of each cluster.

After the updates the objective at the nearest codes must be below half of its initial value and
below `0.1`, the decoded embeddings of the nearest codes must reconstruct the points with a mean
squared error below half of the initial one and below `0.02`, and the nearest codes must give each
cluster its own code, before and after. The points of one code decode to one point, so the
reconstruction is at least `1/256` from the spread of each cluster, and at least
`1/8 + 1/256 ≈ 0.129` when two clusters share a code, since the closest centers are at a squared
distance of `4`. The run goes from `0.495` to `0.0534` and from `0.492` to `0.0101`, with the codes
`0, 0, 1, 1, 2, 2, 3, 3` before and `3, 3, 1, 1, 0, 0, 2, 2` after.
-/

@[expose] public section

namespace TorchLeanTest.Models.VQVAE
open TorchLean
open TorchLeanTest.Harness (expect)

/-- The VQ-VAE of the run on a batch of eight: the encoder `linear 4 6`, ReLU, `linear 6 2` and the
decoder `linear 2 6`, ReLU, `linear 6 4`, from the seeds 1 and 2, and four codes of width two. -/
def networks : VQVAE.Autograd.Networks [8, 4] [8] 4 2 where
  encoder := nn.build 1 <| nn.Sequential![nn.linear 4 6 (batchShape := [8]), nn.op .relu,
    nn.linear 6 2 (batchShape := [8])]
  decoder := nn.build 2 <| nn.Sequential![nn.linear 2 6 (batchShape := [8]), nn.op .relu,
    nn.linear 6 4 (batchShape := [8])]

/-- The centers of the four clusters. -/
def observations.centers : Array (Array Float) :=
  #[#[1, 1, 0, 0], #[-1, 1, 0, 0], #[0, -1, 1, 0], #[0, -1, -1, 0.5]]

/-- The eight points: rows `2 k` and `2 k + 1` are center `k` with `∓1/8` added to the last
coordinate. -/
def observations : Tensor Float [8, 4] :=
  Tensor.ofFlatFn fun i =>
    let row := i.val / 4
    let column := i.val % 4
    (observations.centers[row / 2]!)[column]! +
      (if column == 3 then (if row % 2 == 0 then -1 else 1) / 8 else 0)

/-- The weight of the commitment term. -/
def beta : ℚ := 1 / 4

/-- `initState` of `networks` with the codebook rows replaced by the encoder outputs of rows `0`,
`2`, `4` and `6`, one point of each cluster. -/
def run.initialState : TensorPack Float networks.stateShapes :=
  let state := networks.initState
  let encoded := networks.encode state observations
  let (encoderState, _, decoderState) := networks.splitState state
  let table : Tensor Float [4, 2] :=
    Tensor.stackLeading fun k => Tensor.unstack encoded ⟨2 * k.val, by omega⟩
  Pack.append encoderState (.cons table decoderState)

/-- The nearest codes of the eight points at `state`. -/
def codesAt (state : TensorPack Float networks.stateShapes) : Tensor (Fin 4) [8] :=
  networks.codes state observations (by decide)

/-- The objective at the nearest codes at `state` and the mean squared error of the decoded
embeddings of those codes, evaluated on the host. -/
def run.lossesAt (state : TensorPack Float networks.stateShapes) : Float × Float :=
  let model := networks.toVQVAE state
  let codes := codesAt state
  (VQVAE.loss model (beta : Float) observations codes,
    VQVAE.reconstructionLoss model observations codes)

/-- The codes give rows `2 k` and `2 k + 1` one code and the four clusters four distinct codes. -/
def run.isClusterSeparated (codes : Array Nat) : Bool :=
  let clusters := (Array.range 4).map fun k => codes[2 * k]!
  codes.size == 8 && (Array.range 4).all (fun k => codes[2 * k + 1]! == clusters[k]!) &&
    (Array.range 4).all fun k => (Array.range 4).all fun j => j == k || clusters[j]! != clusters[k]!

/-- The training run and the checks of the module docstring. -/
def run : IO Unit := do
  let module ← nn.ObjectiveModule.create (α := Float) (β := Fin 4)
    (stateShapes := networks.stateShapes) (inputShapes := [[8, 4]]) (dataInputShapes := [[8]])
    (loss := networks.lossProgram beta) (initState := run.initialState)
  let optimizer := optim.Optimizer.adam (α := Float) (paramShapes := networks.stateShapes)
    { lr := 0.01, betas := (0.9, 0.999), eps := 1e-8 }
  let mut optimizerState ← module.initOptimizer optimizer
  for _ in [0:300] do
    optimizerState ← module.step optimizer optimizerState (.cons observations .nil)
      (.cons (codesAt (← module.state)) .nil)
  let finalState ← module.state
  let (initialLoss, initialReconstruction) := run.lossesAt run.initialState
  let (finalLoss, finalReconstruction) := run.lossesAt finalState
  let initialCodes := (codesAt run.initialState).toArray.map (·.val)
  let finalCodes := (codesAt finalState).toArray.map (·.val)
  expect s!"VQ-VAE: objective {initialLoss} -> {finalLoss}, expected below {initialLoss / 2} \
    and 0.1" (finalLoss < initialLoss / 2 && finalLoss < 0.1)
  expect s!"VQ-VAE: reconstruction {initialReconstruction} -> {finalReconstruction}, expected \
    below {initialReconstruction / 2} and 0.02"
    (finalReconstruction < initialReconstruction / 2 && finalReconstruction < 0.02)
  expect s!"VQ-VAE: codes {initialCodes} -> {finalCodes}, expected one code per cluster"
    (run.isClusterSeparated initialCodes && run.isClusterSeparated finalCodes)
  IO.println s!"  VQ-VAE: objective {initialLoss} -> {finalLoss}, reconstruction \
    {initialReconstruction} -> {finalReconstruction}, codes {initialCodes} -> {finalCodes}"

end TorchLeanTest.Models.VQVAE
