/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.Trainer.Session

/-!
# CUDA training steps: formats, optimizers, random streams and run checkpoints

Two training steps of a small network on CUDA, in binary64, in binary16 and bfloat16, and with mixed
precision, must leave values of the right format, and repeat bit for bit. Muon's and SOAP's device
kernels must follow their host specifications (SOAP's basis order is `List.mergeSort`'s, ties and
NaNs included), and return an error on buffers for which their native
code would end the process. A sample's dropout masks must be the same on the host and the device,
and BatchNorm's running statistics must carry from sample to sample within a step. The running-mean
and Adam kernels on several buffers at once must give each the bits of its own update. A run saved
with `Trainer.Session.saveRun` and continued with `loadRun` must end with the bits of a run that
never stopped, `Trainer.Session.forOptimizerValues` must read every built-in optimizer's state, and
`Trainer.Session.stateValues` the parameters. These are runtime regressions.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.Steps
open TorchLean

open FloatLib.Floats.Native (Half BFloat16)

/-- A network with one hidden layer of forty units. -/
def mlp : nn.Builder (nn.Sequential [3] [1]) :=
  nn.Sequential![nn.linear 3 40, nn.op .tanh, nn.linear 40 1]

/-- Batch `b`: seven samples. -/
def batch (b : ℕ) : Array (Sample.Supervised Float [3] [1]) :=
  (Array.range 7).map fun i =>
    let c (j : ℕ) : Float := (((b * 7 + i) * 37 + j * 11) % 17).toFloat / 8 - 1
    { input := Tensor.ofFn fun j => c j.val, target := Tensor.ofFn fun _ => c 3 * c 0 }

/-- Train two steps; return the parameter bits and the last loss. -/
def train (optimizer : optim.Config := optim.adam { lr := 0.01 })
    (precision : Precision := .binary32) (mixed : Option Precision := none)
    (lossScale : Float := 1) (replay : Bool := true) :
    IO (Array UInt64 × UInt64) := do
  let trainer := Trainer.create mlp
    { backend := .maintained .cuda, seed := 3, deterministic := true, optimizer, precision, mixed
      lossScale, replay }
  let session ← trainer.open
  let mut loss : Float := 0
  for b in [0, 1] do
    loss ← session.step (batch := true) (loss := true) (batch b)
  pure ((← session.state).bits, loss.toBits)

/-- A run replayed as CUDA graphs has the parameter and loss bits of one that is not, with every
built-in optimizer. -/
def checkRepeatable : IO Unit := do
  for (name, optimizer) in [
      ("Adam", optim.adam { lr := 0.01 }),
      ("AdamW", optim.adamW { lr := 0.01, weightDecay := 0.01 }),
      ("SGD", optim.sgd { lr := 0.05 }),
      ("SGD with momentum", optim.sgd { lr := 0.05, momentum := some 0.9 }),
      ("AdaGrad", optim.adagrad { lr := 0.01 }),
      ("RMSProp", optim.rmsprop { lr := 0.001 }),
      ("Adadelta", optim.adadelta { lr := 1.0 }),
      ("Muon", optim.muon { lr := 0.02 }),
      ("SOAP", optim.soap { lr := 0.01, preconditionFrequency := 1 })] do
    let reference ← train (optimizer := optimizer)
    unless (← train (optimizer := optimizer) (replay := false)) == reference do
      throw <| IO.userError s!"{name}: a run replayed as CUDA graphs differs from one that is not"

/-- Binary64 training uses the bits that binary32 lacks. -/
def checkBinary64 : IO Unit := do
  let reference ← train (precision := .binary64)
  unless reference.1.any fun bits => bits &&& 0x1FFFFFFF != 0 do
    throw <| IO.userError "binary64 training kept binary32 values"

/-- Binary16 and bfloat16 training with Adam, AdamW, and SGD: every trained value, the loss
included, is a value of the format, since parameters and Adam moments are stored as ATen `float16`
or `bfloat16` tensors throughout. Adam uses `eps = 1e-4` and `betas = (0.9, 0.95)`: binary16
rounds the default `1e-8` to zero and bfloat16 rounds the default `0.999` to one. -/
def checkHalfPrecision : IO Unit := do
  let optimizer := optim.adam { lr := 0.01, betas := (0.9, 0.95), eps := 1e-4 }
  let formats : List (Precision × (Float → Float)) :=
    [(.binary16, fun x => (Half.ofFloat x).toFloat),
     (.bfloat16, fun x => (BFloat16.ofFloat x).toFloat)]
  for (precision, round) in formats do
    let reference ← train (optimizer := optimizer) (precision := precision)
    let exact (bits : UInt64) : Bool := (round (Float.ofBits bits)).toBits == bits
    unless reference.1.all exact && exact reference.2 do
      throw <| IO.userError s!"{precision} training left values outside the format"
    unless (Float.ofBits reference.2).isFinite do
      throw <| IO.userError s!"{precision} training loss is {Float.ofBits reference.2}"
    -- The run trained in the format: binary32 parameters are generally not binary16 values.
    let wide ← train (optimizer := optimizer)
    if wide.1.all exact then
      throw <| IO.userError s!"binary32 training stayed in {precision}"
    IO.println <| s!"  {precision}: values of the format, loss " ++
      s!"{Float.ofBits reference.2} (binary32 {Float.ofBits wide.2})"
    -- The other optimizers with device kernels.
    for (name, other) in [("SGD", optim.sgd { lr := 0.05 }),
        ("AdamW", optim.adamW { lr := 0.01, betas := (0.9, 0.95), eps := 1e-4 })] do
      let one ← train (optimizer := other) (precision := precision)
      unless one.1.all exact && exact one.2 do
        throw <| IO.userError s!"{precision} {name} left values outside the format"
  -- The reproducible product and SOAP's QR factorization are rejected before training, rather
  -- than failing inside a native kernel.
  let refused (what : String) (config : Trainer.Config [3] [1]) : IO Unit := do
    match ← (Trainer.create mlp config).open.toBaseIO with
    | .ok _ => throw <| IO.userError s!"16-bit training accepted {what}"
    | .error error =>
        unless ((toString error).splitOn "binary32 and binary64").length > 1 do
          throw <| IO.userError s!"16-bit {what} failed with: {error}"
  refused "the reproducible product"
    { backend := .maintained .cuda, precision := .binary16, reproducibleMatmul := true, optimizer }
  refused "SOAP"
    { backend := .maintained .cuda, precision := .bfloat16, optimizer := optim.soap {} }

/-- Muon's Newton–Schulz iteration on the device computes `optim.Muon.newtonSchulz`: it agrees
with the specification run on the host in binary64 up to float32 rounding, and its Gram matrix
is close to the identity. -/
def checkNewtonSchulz : IO Unit := do
  let config : optim.Muon.NewtonSchulz.Config Float := optim.Muon.NewtonSchulz.tunedQuintic
  for (m, n) in ([(16, 6), (6, 16)] : List (ℕ × ℕ)) do
    let x ← LibTorch.Buffer.randIO (m * n).toUInt32 21
    let entries := x.toFloatArray
    let input : Tensor Float [m, n] := Tensor.ofFlatFn fun ⟨index, _⟩ => entries[index]?.getD 0
    let reference := Tensor.foldl (fun acc y => acc.push y) #[]
      (optim.Muon.newtonSchulz config input)
    let v := (← Session.newtonSchulzCUDA config x m n
      ).toFloatArray
    for i in List.range (m * n) do
      let difference := Float.abs ((v[i]?.getD 0) - (reference[i]?.getD 0))
      unless difference < 1e-4 do
        throw <| IO.userError
          s!"Newton–Schulz on {m}×{n}: entry {i} is off the spec by {difference}"
    let k := min m n
    let entry (i j : ℕ) : Float :=
      if m ≤ n then (List.range n).foldl (fun acc c => acc + (v[i * n + c]?.getD 0) *
        (v[j * n + c]?.getD 0)) 0
      else (List.range m).foldl (fun acc r => acc + (v[r * n + i]?.getD 0) *
        (v[r * n + j]?.getD 0)) 0
    for i in List.range k do
      for j in List.range k do
        let g := entry i j
        let ok := if i = j then 0.5 < g && g < 1.5 else Float.abs g < 0.35
        unless ok do
          throw <| IO.userError s!"Newton–Schulz on {m}×{n}: Gram entry ({i}, {j}) is {g}"

/-- The device steps return an error on inputs for which their native code would end the process:
Muon's Newton–Schulz iteration on a binary16 or bfloat16 direction under the reproducible product,
and SOAP on a binary16 matrix parameter, whose bases need a QR factorization in binary32 or
binary64. The
rejected SOAP step keeps no state. -/
def checkDeviceRefusals : IO Unit := do
  let refused (what : String) (action : IO Unit) : IO Unit := do
    match ← action.toBaseIO with
    | .ok () => throw <| IO.userError s!"{what} was accepted"
    | .error error =>
        unless ((toString error).splitOn "binary32 and binary64").length > 1 do
          throw <| IO.userError s!"{what} failed with: {error}"
  let config : optim.Muon.NewtonSchulz.Config Float := optim.Muon.NewtonSchulz.tunedQuintic
  let selected ← LibTorch.getReproducibleMatmul
  try
    LibTorch.setReproducibleMatmul true
    for (label, dtype) in ([("binary16", .float16), ("bfloat16", .bfloat16)] :
        List (String × LibTorch.DType)) do
      let x ← LibTorch.Buffer.randIO 12 21 dtype
      refused s!"Newton–Schulz of a {label} direction with the reproducible product"
        (discard <| Session.newtonSchulzCUDA config x 3 4)
  finally
    LibTorch.setReproducibleMatmul selected
  let session ← Session.create (α := Half) { backend := .maintained .cuda }
  let parameter ← Param.create (Tensor.full [2, 3] (Half.ofFloat 1))
  let state ← IO.mkRef (Std.HashMap.emptyWithCapacity : Session.CUDASOAPState)
  session.resetTape
  try
    let leaf ← session.use parameter
    let gradients : LibTorch.Tape.SparseGradMap := Std.HashMap.emptyWithCapacity
      |>.insert leaf.id { shape := [2, 3], buffer := ← LibTorch.Buffer.randIO 6 21 .float16 }
    refused "a SOAP step of a binary16 matrix parameter" <|
      Session.withSparseGrads gradients fun gradients =>
        Session.soapStepCUDA session state (Half.ofFloat 0.01) (Half.ofFloat 0.9)
          (Half.ofFloat 0.999) (Half.ofFloat 1e-4) (Half.ofFloat 0) (Half.ofFloat 0.95) 1
          gradients
  finally
    session.resetTape
  unless (← state.get).isEmpty do
    throw <| IO.userError "a refused SOAP step kept state"

/-- The device's Householder factor is `Tensor.householderQ`: it agrees with the specification run
on the host in binary64 for a full-rank matrix, and is orthogonal for a rank-one one. -/
def checkHouseholder : IO Unit := do
  let n := 6
  let full : Array Float := (Array.range (n * n)).map fun e =>
    Float.ofNat ((e * 2654435761 + 97) % 1000003) / 500001.5 - 1
  let rankOne : Array Float := (Array.range (n * n)).map fun e =>
    Float.ofNat (e / n + 1) * Float.ofNat (e % n + 2)
  for (name, entries, compare) in [("full rank", full, true), ("rank one", rankOne, false)] do
    let a ← LibTorch.Buffer.ofFloatArrayIO ⟨entries⟩ .float64
    let q := (LibTorch.Buffer.householderQ a n.toUInt32).toFloatArray
    let A : Tensor Float [n, n] := Tensor.ofCoordFn fun (i, j, _) => entries[i.val * n + j.val]!
    let reference := Tensor.householderQ A
    for i in List.finRange n do
      for j in List.finRange n do
        let gram := (List.range n).foldl
          (fun acc k => acc + q[k * n + i.val]! * q[k * n + j.val]!) 0
        unless Float.abs (gram - if i = j then 1 else 0) < 1e-12 do
          throw <| IO.userError s!"Householder QR on the device ({name}) is not orthogonal"
        if compare then
          unless Float.abs (q[i.val * n + j.val]! - Tensor.get2 reference i j) < 1e-10 do
            throw <| IO.userError s!"Householder QR on the device ({name}) differs from the spec"

/-- One linear layer, whose `3 × 3` weight gives SOAP full-rank statistics, so that its bases are
determined and the device and the host compute the same run up to rounding. A rank-deficient
statistic leaves part of a basis to the QR implementation. -/
def regression : nn.Builder (nn.Sequential [3] [3]) :=
  nn.Sequential![nn.linear 3 3]

/-- Seven samples of a linear target. -/
def regressionBatch : Array (Sample.Supervised Float [3] [3]) :=
  (Array.range 7).map fun i =>
    let c (j : ℕ) : Float := ((i * 37 + j * 11) % 17).toFloat / 8 - 1
    { input := Tensor.ofFn fun j => c j.val
      target := Tensor.ofFn fun j => c j.val * 0.5 - c ((j.val + 1) % 3) }

/-- Four SOAP steps, on the GPU or the host, refreshing the bases every second step. -/
def soapOn (cuda : Bool) : IO (Array UInt64) := do
  let session ← (Trainer.create regression
    { backend := .maintained (if cuda then .cuda else .cpu), seed := 3, deterministic := true
      optimizer := optim.soap { lr := 0.05, preconditionFrequency := 2 } }).open
  for _ in [0:4] do
    session.step (batch := true) regressionBatch
  pure ((← session.state).bits)

/-- SOAP on the device follows `TorchLean.optim.SOAP.update`: four steps on the GPU and on the host,
both in binary32, give the same parameters up to rounding, far below the size of one step. -/
def checkSOAPAgainstHost : IO Unit := do
  let device := (← soapOn true).map Float.ofBits
  let host := (← soapOn false).map Float.ofBits
  for i in List.range host.size do
    unless Float.abs (device[i]! - host[i]!) < 1e-4 do
      throw <| IO.userError
        s!"SOAP: parameter {i} is {device[i]!} on the GPU, {host[i]!} on the host"

/-- `Buffer.eigenOrder` is the order of its specification: for the identity basis and a diagonal
product whose estimates have two ties, both zeros and a NaN, in binary64 and binary32, the order is
`List.mergeSort` of the indices with `fun i j => !(estimate j > estimate i)`, and the reordered
product holds the columns in that order. -/
def checkEigenOrder : IO Unit := do
  let nan : Float := 0 / 0
  let estimates : Array Float := #[1, 3, nan, 3, -0.0, 0, 2, nan, -1]
  let k := estimates.size
  let expected := (List.range k).mergeSort fun i j => !(estimates[j]! > estimates[i]!)
  let identity := Array.ofFn (n := k * k) fun e => if e.val / k == e.val % k then 1 else 0
  let diagonal := Array.ofFn (n := k * k) fun e =>
    if e.val / k == e.val % k then estimates[e.val / k]! else 0
  for (dtype, wide) in [(LibTorch.DType.float64, true), (.float32, false)] do
    let basis ← LibTorch.Buffer.ofFloatArrayIO ⟨identity⟩ dtype
    let product ← LibTorch.Buffer.ofFloatArrayIO ⟨diagonal⟩ dtype
    let (order, columns) := LibTorch.Buffer.eigenOrder basis product k.toUInt32 wide
    let got := (← LibTorch.Buffer.toFloatArrayIO order).data.toList.map (·.toUInt64.toNat)
    unless got == expected do
      throw <| IO.userError s!"eigenOrder in {repr dtype}: order {got}, the merge sort {expected}"
    let moved := (← LibTorch.Buffer.toFloatArrayIO columns).data
    let want := Array.ofFn (n := k * k) fun e => diagonal[(e.val / k) * k + expected[e.val % k]!]!
    unless (moved.zip want).all fun (a, b) => a.toBits == b.toBits || (a.isNaN && b.isNaN) do
      throw <| IO.userError s!"eigenOrder in {repr dtype}: the columns are not in its order"

/-- The network of `network` with dropout on its hidden layer. -/
def dropped : nn.Builder (nn.Sequential [3] [1]) :=
  nn.Sequential![nn.linear 3 40, nn.op .tanh, nn.dropout (shape := [40]) 0.5, nn.linear 40 1]

/-- Two Adam steps of `dropped` on the GPU or on the host. -/
def trainDropout (cuda : Bool := true) (mixed : Option Precision := none) :
    IO (Array UInt64 × UInt64) := do
  let trainer := Trainer.create dropped
    { backend := .maintained (if cuda then .cuda else .cpu), seed := 3
      deterministic := true, optimizer := optim.adam { lr := 0.01 }, mixed }
  let session ← trainer.open
  let mut loss : Float := 0
  for b in [0, 1] do
    loss ← session.step (batch := true) (loss := true) (batch b)
  pure ((← session.state).bits, loss.toBits)

/-- Each sample of a step draws its dropout mask from its own stream, on the host as on the GPU,
so the host ends within rounding of the GPU. -/
def checkDropout : IO Unit := do
  -- Consecutive steps draw unrelated streams, not the next step's units shifted by one.
  for t in List.range 200 do
    for k in List.range 16 do
      for j in List.range 16 do
        if Random.streamOf (t + 1) k == Random.streamOf t j then
          throw <| IO.userError s!"dropout: unit {k} of step {t + 1} reuses unit {j} of step {t}"
  let reference ← trainDropout
  unless (← trainDropout) == reference do
    throw <| IO.userError "dropout: two runs with the same seed differ"
  let device := reference.1.map Float.ofBits
  let host := (← trainDropout (cuda := false)).1.map Float.ofBits
  unless device.size == host.size do
    throw <| IO.userError "dropout: the host and the GPU have different states"
  for i in List.range host.size do
    unless Float.abs (device[i]! - host[i]!) < 1e-4 do
      throw <| IO.userError
        s!"dropout: parameter {i} is {device[i]!} on the GPU, {host[i]!} on the host"

/-- One BatchNorm layer with momentum one half over two values per sample. -/
def batchNormModel : nn.Builder (nn.Sequential [2, 1, 1] [2, 1, 1]) :=
  nn.Sequential![nn.batchNorm [2] (spatial := [1]) (channels := 1) (momentum := 0.5)]

/-- The state after one step over two samples, filled with `2` and `4`, with learning rate zero. -/
def batchNormModelState (cuda : Bool) : IO (Array UInt64) := do
  let session ← (Trainer.create batchNormModel
    { backend := .maintained (if cuda then .cuda else .cpu), seed := 3, deterministic := true
      objective := .mse, optimizer := optim.sgd { lr := 0 } }).open
  let sample (v : Float) : Sample.Supervised Float [2, 1, 1] [2, 1, 1] :=
    { input := Tensor.full _ v, target := Tensor.full _ 0 }
  session.step (batch := true) #[sample 2, sample 4]
  pure ((← session.state).bits)

/-- Running statistics carry from sample to sample within a CUDA step, as on the host: the running
mean ends at `2.5`, not at the `2` of the last sample alone. -/
def checkRunningStatistics : IO Unit := do
  let device := (← batchNormModelState true).map Float.ofBits
  let host := (← batchNormModelState false).map Float.ofBits
  unless device.size == host.size && host.any (fun x => Float.abs (x - 2.5) < 1e-6) do
    throw <| IO.userError s!"BatchNorm running statistics on the host: {host}"
  for i in List.range host.size do
    unless Float.abs (device[i]! - host[i]!) < 1e-5 do
      throw <| IO.userError
        s!"BatchNorm state {i} is {device[i]!} on the GPU, {host[i]!} on the host"

/-- Two Adam steps of `normalized` over seven batches of two values, each run by `step`. -/
def trainNormalized (mixed : Option Precision := none) (replay : Bool := true)
    (step : ScalarTrainer.BatchStep := .standard) : IO (Array UInt64 × UInt64) := do
  let session ← (Trainer.create batchNormModel
    { backend := .maintained .cuda, seed := 3, deterministic := true, objective := .mse
      optimizer := optim.adam { lr := 0.05 }, mixed, replay }).open (step := step)
  let mut loss : Float := 0
  for b in [0, 1] do
    let samples := (Array.range 7).map fun i =>
      ({ input := Tensor.ofCoordFn fun (⟨k, _⟩, _) =>
          (((b * 7 + i) * 5 + k * 3) % 7).toFloat / 2 - 1
         target := Tensor.ofCoordFn fun (⟨k, _⟩, _) => k.toFloat - 0.5 } :
        Sample.Supervised Float [2, 1, 1] [2, 1, 1])
    loss ← session.step (batch := true) (loss := true) samples
  pure ((← session.state).bits, loss.toBits)

/-- A model whose forward updates buffers trains to the same bits with `replay` on, its updates run
inside the replayed regions with their writes settled or undone when a region closes
(`Session.endRegionWrites`), as with `replay` off. -/
def checkNormalizedReplay : IO Unit := do
  unless (← trainNormalized) == (← trainNormalized (replay := false)) do
    throw <| IO.userError "BatchNorm training with replay on differs from training with it off"

/-- Mixed precision with binary32 master weights and a bfloat16 or binary16 compute format, the
latter with a loss scale of `1024`. The master weights are binary32 values that are not all values
of the compute format, and the loss differs from both the pure binary32 run and the pure run in
the compute format, so the forward and backward passes did compute in that format. Dropout,
BatchNorm, binary64 master weights with binary32 compute, and SOAP, which updates in the master
format, run and repeat bit for bit. -/
def checkMixedPrecision : IO Unit := do
  -- Valid in both formats, so that the pure 16-bit runs compare with the same settings.
  let optimizer := optim.adam { lr := 0.01, betas := (0.9, 0.95), eps := 1e-4 }
  let wide ← train (optimizer := optimizer)
  let formats : List (Precision × Float × (Float → Float)) :=
    [(.bfloat16, 1, fun x => (BFloat16.ofFloat x).toFloat),
     (.binary16, 1024, fun x => (Half.ofFloat x).toFloat)]
  for (compute, lossScale, round) in formats do
    let mixed := some compute
    let reference ← train (optimizer := optimizer) (mixed := mixed) (lossScale := lossScale)
    unless (← train (optimizer := optimizer) (mixed := mixed) (lossScale := lossScale)
        (replay := false)) == reference do
      throw <| IO.userError s!"{compute} mixed training replayed differs from one that is not"
    let single (bits : UInt64) : Bool := (Float.ofBits bits).toFloat32.toFloat.toBits == bits
    unless reference.1.all single && single reference.2 do
      throw <| IO.userError s!"{compute} mixed training left binary32 master values"
    if reference.1.all fun bits => (round (Float.ofBits bits)).toBits == bits then
      throw <| IO.userError s!"{compute} mixed training kept its master weights in {compute}"
    let narrow ← train (optimizer := optimizer) (precision := compute)
    if reference.2 == wide.2 || reference.2 == narrow.2 then
      throw <| IO.userError s!"{compute} mixed training has the loss of a pure run"
    IO.println <| s!"  binary32 master, {compute} compute, loss scale {lossScale}: loss " ++
      s!"{Float.ofBits reference.2} (binary32 {Float.ofBits wide.2}, {compute} " ++
      s!"{Float.ofBits narrow.2})"
  let bfloat := some Precision.bfloat16
  unless (← trainDropout (mixed := bfloat)) == (← trainDropout (mixed := bfloat)) do
    throw <| IO.userError "mixed dropout training: two runs differ"
  unless (← trainNormalized (mixed := bfloat)) ==
      (← trainNormalized (mixed := bfloat) (replay := false)) do
    throw <| IO.userError "mixed BatchNorm training replayed differs from one that is not"
  let single := some Precision.binary32
  let double ← train (precision := .binary64) (mixed := single)
  unless double.1.any fun bits => bits &&& 0x1FFFFFFF != 0 do
    throw <| IO.userError "binary64 master, binary32 compute kept binary32 master values"
  if double == (← train (precision := .binary64)) then
    throw <| IO.userError "binary64 master, binary32 compute has the bits of a pure binary64 run"
  let soap := optim.soap { lr := 0.01, preconditionFrequency := 1 }
  unless (← train (optimizer := soap) (mixed := bfloat)) ==
      (← train (optimizer := soap) (mixed := bfloat) (replay := false)) do
    throw <| IO.userError "mixed SOAP training replayed differs from one that is not"

/-- Every list of blocks decodes from its bytes, here on blocks with large numbers, empty and
long byte strings; a byte less, a byte more, another first byte and a number written with a byte
more than it needs are rejected. -/
def checkBlocks : IO Unit := do
  let blob (n : ℕ) : ByteArray := ⟨(Array.range n).map fun i => (i * 37 + n).toUInt8⟩
  let blocks : List Checkpoint.Block :=
    [{}, { words := [0, 127, 128, 2 ^ 64 - 1, 2 ^ 200 + 5] },
     { blobs := [blob 0, blob 1, blob 70000] }, { words := [3], blobs := [blob 129] }]
  let bytes := Checkpoint.Blocks.encode blocks
  unless Checkpoint.Blocks.decode bytes == some blocks do
    throw <| IO.userError "checkpoint blocks: the blocks read back differ from those written"
  unless Checkpoint.Blocks.decode (bytes.extract 0 (bytes.size - 1)) == none &&
      Checkpoint.Blocks.decode (bytes.push 0) == none &&
      Checkpoint.Blocks.decode (bytes.set! 0 0) == none do
    throw <| IO.userError "checkpoint blocks: a damaged byte string was read"
  -- No blocks: the magic number, then the count `0` in one byte, here also as `0x80 0x00`.
  let empty := Checkpoint.Blocks.encode []
  let spare := ((empty.extract 0 (empty.size - 1)).push 0x80).push 0
  unless Checkpoint.Blocks.decode empty == some [] && Checkpoint.Blocks.decode spare == none do
    throw <| IO.userError "checkpoint blocks: a count written with a spare byte was read"

/-- The bits of the optimizer state of a session (`Trainer.Session.forOptimizerValues`). -/
def optimizerBits {σ τ : Shape} {trainer : Trainer σ τ} (session : Trainer.Session trainer Float) :
    IO (Array UInt64) := do
  let out ← IO.mkRef #[]
  session.forOptimizerValues fun values => do
    for k in [:values.size] do
      out.modify (·.push (values.get! k).toBits)
  out.get

/-- Mean squared error as the program of a custom objective, under whatever name. -/
def squaredError : ∀ {α : Type}, [TorchLean.Storage α] → [Context α] → Program α [[1], [1]] [] :=
  fun {_} _ _ => fun {_} _ _ => fun output target => Loss.mse output target

/-- A run saved with `Trainer.Session.saveRun` and continued with `Trainer.Session.loadRun` in
new sessions ends with the parameter and optimizer-state bits of a run that never stopped, for
every optimizer on CUDA and on the CPU with dropout: on CUDA every one keeps its state on the
GPU, Adam, AdamW, Muon and SOAP in their own histories and SGD with momentum, AdaGrad, RMSProp,
Adadelta and plain SGD in the history of their entrywise rule. Adam also runs with dropout on CUDA
(the random counter carries over), and Adam and SGD with momentum with a binary32 master and a
bfloat16 compute format. A save
before the first step, a directory whose `current` names no run, a run saved with another
learning rate and a damaged generation are rejected, and a run saved with a custom objective
continues under its name, with the bits it was saved with, and is rejected under another name and
under the built-in objective of the same loss. A run is rejected by a model of the same state
layout with another activation, and by one with dropout at another rate, whose forward differs
in training mode only, and a run saved in binary32 is rejected by a typed binary64 session of the
same trainer. A save whose write fails leaves no
generation; one that fails at `current` and reads another name there removes its generation, and
one that cannot read `current` back keeps it. A save keeps the generation that another writer
publishes before its cleanup, and the lock of a run directory keeps every other handle of its lock
file out while a save holds it and is released when the save returns or fails. A file and a
directory sync to disk (`Checkpoint.syncPath`), and syncing a missing path is an error.
`Checkpoint.createDirAll` creates a directory and the missing ones above it, leaves an existing one
and fails under a file, and it syncs the parent of a directory that exists already, such as one
whose creator stopped before syncing its parent or failed to, and passes over a parent that it may
not read (`Checkpoint.syncPath` with `skipUnreadable`), which `Checkpoint.syncPath` rejects without
it, while every failed sync is an error, whatever Lean's `permissionDenied` stands for. Through
symbolic links it syncs the directories that hold the entries of their targets and of the links on
the way to them, and the walk ends in a loop of links. A save creates the missing directories of
its store. -/
def checkRunCheckpoint : IO Unit := do
  checkBlocks
  IO.FS.withTempDir fun directory => do
    let generations (path : System.FilePath) : IO ℕ :=
      return ((← path.readDir).filter (·.fileName.startsWith "run-")).size
    let fails (save : IO Unit) : IO Bool := do
      try save; pure false catch _ => pure true
    IO.FS.writeFile (directory / "synced") "synced"
    Checkpoint.syncPath (directory / "synced")
    Checkpoint.syncPath directory
    unless ← fails (Checkpoint.syncPath (directory / "missing")) do
      throw <| IO.userError "syncing a missing path returned"
    Checkpoint.createDirAll (directory / "made" / "inner")
    Checkpoint.createDirAll (directory / "made" / "inner")
    unless ← (directory / "made" / "inner").isDir do
      throw <| IO.userError "Checkpoint.createDirAll created no directory"
    unless ← fails (Checkpoint.createDirAll (directory / "synced" / "inner")) do
      throw <| IO.userError "Checkpoint.createDirAll returned under a file"
    let synced ← IO.mkRef (#[] : Array System.FilePath)
    let record (path : System.FilePath) : IO Unit := synced.modify (·.push path)
    -- The last two syncs of a call for `directory / name / "inner"`: the parents of `name` and
    -- `inner`.
    let syncsParents (name : String) : IO Bool := do
      let paths ← synced.modifyGet fun paths => (paths, #[])
      pure (paths.extract (paths.size - 2) == #[directory, directory / name])
    IO.FS.createDir (directory / "stopped")
    Checkpoint.createDirAll (directory / "stopped" / "inner") record
    unless ← syncsParents "stopped" do
      throw <| IO.userError "Checkpoint.createDirAll left the parent of an existing directory"
    unless ← fails (Checkpoint.createDirAll (directory / "failed" / "inner") fun path => do
        if path == directory then throw <| IO.userError "no") do
      throw <| IO.userError "Checkpoint.createDirAll returned after a failed sync"
    Checkpoint.createDirAll (directory / "failed" / "inner") record
    unless ← syncsParents "failed" do
      throw <| IO.userError "Checkpoint.createDirAll left the parent whose sync failed"
    -- Lean's `permissionDenied` stands for `EACCES`, `EPERM`, `EROFS`, `EFBIG` and `ECONNABORTED`
    -- (their Linux numbers below); a sync that fails with any of them is an error.
    for code in [13, 1, 30, 27, 103] do
      unless ← fails (Checkpoint.createDirAll (directory / "denied" / "inner") fun path => do
          if path == directory then
            throw <| .permissionDenied (some path.toString) code "injected") do
        throw <| IO.userError s!"Checkpoint.createDirAll returned after a sync failed with {code}"
    -- A parent that this process may only pass through cannot be synced.
    let passage := directory / "passage"
    IO.FS.createDirAll (passage / "run")
    IO.setAccessRights passage { user := { execution := true } }
    let (readable, strict, failed, read) ← tryFinally
      (do return (← fails (Checkpoint.syncPath passage (skipUnreadable := true)),
        ← fails (Checkpoint.syncPath passage),
        ← fails (Checkpoint.createDirAll (passage / "run" / "inner")),
        !(← fails (discard passage.readDir))))
      (IO.setAccessRights passage { user := { read := true, write := true, execution := true } })
    if readable then
      throw <| IO.userError "Checkpoint.syncPath (skipUnreadable := true) failed on a directory \
        it may not read"
    -- A process that may read the directory all the same (root) syncs it with `syncPath` too.
    unless strict || read do
      throw <| IO.userError "Checkpoint.syncPath returned on a directory it may not read"
    if failed then
      throw <| IO.userError "Checkpoint.createDirAll failed under a parent it may not read"
    -- `links/link/run` reaches `far/target/run` through `link` (to `../hops/inner/target`) and
    -- `hops/inner` (to `far`): a lookup reads entries in `links`, `hops`, `far` and `far/target`,
    -- and `hops` is neither on the path nor on its real path.
    let link (target path : System.FilePath) : IO Unit :=
      discard <| IO.Process.run { cmd := "ln", args := #["-s", target.toString, path.toString] }
    IO.FS.createDirAll (directory / "far" / "target")
    IO.FS.createDir (directory / "hops")
    IO.FS.createDir (directory / "links")
    link (directory / "far") (directory / "hops" / "inner")
    link "../hops/inner/target" (directory / "links" / "link")
    Checkpoint.createDirAll (directory / "links" / "link" / "run") record
    let real ← (← synced.modifyGet fun paths => (paths, #[])).mapM IO.FS.realPath
    for name in ["links", "hops", "far", "far/target"] do
      unless real.contains (← IO.FS.realPath (directory / name)) do
        throw <| IO.userError s!"Checkpoint.createDirAll left {name} through symbolic links"
    unless ← (directory / "far" / "target" / "run").isDir do
      throw <| IO.userError "Checkpoint.createDirAll created no directory through symbolic links"
    link "loop" (directory / "loop")
    unless ← fails (Checkpoint.syncParents (directory / "loop") record) do
      throw <| IO.userError "Checkpoint.syncParents returned in a loop of links"
    let store (name : String) := Trainer.RunCheckpoint.Store.io (directory / name)
    let failure {β : Type} : IO β := throw <| IO.userError "no"
    unless ← fails (Trainer.RunCheckpoint.save { store "parts" with
        write := fun name bytes => do (store "parts").write name bytes; failure } 1 .empty) do
      throw <| IO.userError "a save whose write fails returned"
    unless (← generations (directory / "parts")) == 0 do
      throw <| IO.userError "a save whose write fails left a generation"
    unless ← fails (Trainer.RunCheckpoint.save { store "replaced" with
        publish := fun _ => failure } 1 .empty) do
      throw <| IO.userError "a save that cannot replace current returned"
    unless (← generations (directory / "replaced")) == 0 do
      throw <| IO.userError "a save that failed at current, which names another run, left its \
        generation"
    let reads ← IO.mkRef 0
    unless ← fails (Trainer.RunCheckpoint.save { store "unread" with
        publish := fun _ => failure
        current := do
          if (← reads.modifyGet fun n => (n, n + 1)) == 0 then (store "unread").current
          else failure } 1 .empty) do
      throw <| IO.userError "a save that cannot replace current returned"
    unless (← generations (directory / "unread")) == 1 do
      throw <| IO.userError "a save that cannot read current back removed its generation"
    -- Three saves leave the published generation and the one before it.
    for steps in [1, 2, 3] do
      Trainer.RunCheckpoint.save (store "kept") steps (ByteArray.empty.push steps.toUInt8)
    unless (← generations (directory / "kept")) == 2 &&
        (← Trainer.RunCheckpoint.load (store "kept")) == some (ByteArray.empty.push 3) do
      throw <| IO.userError "three saves: not the last generation and the one before it"
    let nested := Trainer.RunCheckpoint.Store.io (directory / "nested" / "run")
    Trainer.RunCheckpoint.save nested 1 (ByteArray.empty.push 1)
    unless (← Trainer.RunCheckpoint.load nested) == some (ByteArray.empty.push 1) do
      throw <| IO.userError "a save into missing directories: not its generation"
    -- A writer without the lock publishes between this save's publication and its cleanup.
    Trainer.RunCheckpoint.save (store "shared") 1 (ByteArray.empty.push 1)
    Trainer.RunCheckpoint.save { store "shared" with
        exclusive := id
        publish := fun name => do
          (store "shared").publish name
          Trainer.RunCheckpoint.save (store "shared") 3 (ByteArray.empty.push 3) } 2
      (ByteArray.empty.push 2)
    unless (← Trainer.RunCheckpoint.load (store "shared")) == some (ByteArray.empty.push 3) do
      throw <| IO.userError "a save removed the generation another writer published before its \
        cleanup"
    -- While a store holds the lock, another handle of the lock file cannot take it, and the lock
    -- is released when the action returns or fails.
    let lockable : IO Bool := do
      let handle ← IO.FS.Handle.mk (directory / "locked" / "lock") .append
      let taken ← handle.tryLock
      if taken then handle.unlock
      pure taken
    let during ← IO.mkRef true
    (store "locked").exclusive do during.set (← lockable)
    let afterReturn ← lockable
    discard <| fails ((store "locked").exclusive failure)
    unless !(← during.get) && afterReturn && (← lockable) do
      throw <| IO.userError s!"the lock of a run directory: taken by another handle while held \
        {← during.get}, free after the action returned {afterReturn}, after it failed \
        {← lockable}"
    let run (model : nn.Builder (nn.Sequential [3] [1])) (optimizer : optim.Config)
        (device : Backend.Device) (mixed : Option Precision) (segments : List ℕ)
        (label : String) : IO (Array UInt64 × Array UInt64) := do
      let mut saved? : Option System.FilePath := none
      let mut done := 0
      let mut bits := (#[], #[])
      for steps in segments do
        let trainer := Trainer.create model
          { backend := .maintained device, seed := 3, deterministic := true, optimizer, mixed }
        let session ← trainer.open
        if let some path := saved? then session.loadRun path
        for b in List.range steps do
          session.step (batch := true) (batch (done + b))
        done := done + steps
        let path := directory / s!"{label}-{done}"
        session.saveRun path
        saved? := some path
        bits := ((← session.state).bits, ← optimizerBits session)
      pure bits
    let optimizers : List (String × optim.Config) := [
      ("Adam", optim.adam { lr := 0.01 }),
      ("AdamW", optim.adamW { lr := 0.01, weightDecay := 0.01 }),
      ("SGD", optim.sgd { lr := 0.05 }),
      ("SGD with momentum", optim.sgd { lr := 0.05, momentum := some 0.9 }),
      ("AdaGrad", optim.adagrad { lr := 0.01 }),
      ("RMSProp", optim.rmsprop { lr := 0.001 }),
      ("Adadelta", optim.adadelta { lr := 1.0 }),
      ("Muon", optim.muon { lr := 0.02 }),
      ("SOAP", optim.soap { lr := 0.01, preconditionFrequency := 1 })]
    -- Each setting with the optimizers it runs. Dropout's random counter and the bfloat16 compute
    -- format do not depend on the optimizer: dropout on CUDA runs Adam, and bfloat16 compute runs
    -- Adam and SGD with momentum, one with a history of its own and one with an entrywise rule's.
    let named (names : List String) := optimizers.filter fun (name, _) => names.contains name
    let mut count := 0
    for (device, mixed, model, what, chosen) in [
        (Backend.Device.cuda, none, mlp, "CUDA", optimizers),
        (.cuda, none, dropped, "CUDA, dropout", named ["Adam"]),
        (.cuda, some Precision.bfloat16, mlp, "CUDA, bfloat16 compute",
          named ["Adam", "SGD with momentum"]),
        (.cpu, none, dropped, "CPU, dropout", optimizers)] do
      for (name, optimizer) in chosen do
        let label := s!"{name}-{what}"
        let reference ← run model optimizer device mixed [4] s!"{label}-reference"
        unless (← run model optimizer device mixed [2, 1, 1] s!"{label}-continued") ==
            reference do
          throw <| IO.userError s!"{name}, {what}: a run saved and continued twice differs \
            from one that never stopped"
        count := count + 1
    IO.println s!"  run checkpoints: {count} runs saved and continued twice with the parameter \
      and optimizer-state bits of runs that never stopped ({optimizers.length} optimizers on \
      CUDA and on the CPU with dropout; Adam with dropout on CUDA; Adam and SGD with momentum \
      with bfloat16 compute)"
    -- Learning rates that `repr` prints alike: the settings compare their bits.
    let session (lr : Float) := (Trainer.create mlp
      { backend := .maintained .cuda, seed := 3, deterministic := true
        optimizer := optim.adam { lr } }).open
    let saved ← session 1e-7
    let early ← try saved.saveRun (directory / "early"); pure false catch _ => pure true
    unless early do
      throw <| IO.userError "a run saved before its first step"
    saved.step (batch := true) (batch 0)
    saved.saveRun (directory / "rate")
    let published ← IO.FS.readFile (directory / "rate" / "current")
    IO.FS.writeFile (directory / "rate" / "current") "elsewhere\n"
    let misnamed ← try saved.loadRun (directory / "rate"); pure false catch _ => pure true
    unless misnamed do
      throw <| IO.userError "a run directory whose current names no run loaded"
    IO.FS.writeFile (directory / "rate" / "current") published
    saved.saveRun (directory / "rate")
    for (optimizer, what) in [(optim.adam { lr := 3e-7 }, "another learning rate"),
        (optim.sgd { lr := 1e-7, momentum := some 0.9 }, "another optimizer")] do
      let other ← (Trainer.create mlp
        { backend := .maintained .cuda, seed := 3, deterministic := true, optimizer }).open
      let refused ← try other.loadRun (directory / "rate"); pure false catch _ => pure true
      unless refused do
        throw <| IO.userError s!"a run saved with {what} loaded"
    let custom (objective : autograd.Model.Loss [1] (.value [1])) := (Trainer.create mlp
      { backend := .maintained .cuda, seed := 3, deterministic := true
        optimizer := optim.adam { lr := 1e-7 }, objective }).open
    let named ← custom (.custom "squared error" squaredError)
    named.step (batch := true) (batch 0)
    named.saveRun (directory / "named")
    let continued ← custom (.custom "squared error" squaredError)
    continued.loadRun (directory / "named")
    unless ((← continued.state).bits, ← optimizerBits continued) ==
        ((← named.state).bits, ← optimizerBits named) do
      throw <| IO.userError "a run continued under its custom objective's name differs"
    for (objective, what) in
        [(autograd.Model.Loss.custom (target := .value [1]) "another name" squaredError,
          "another name"), (.mse, "the built-in objective of the same loss")] do
      let other ← custom objective
      let refused ← try other.loadRun (directory / "named"); pure false catch _ => pure true
      unless refused do
        throw <| IO.userError s!"a run saved with a custom objective loaded under {what}"
    -- Models of the state layouts of `mlp` and of `dropped` that compute otherwise: another
    -- activation, and dropout at another rate, whose evaluation forward is `dropped`'s.
    let modelSession (model : nn.Builder (nn.Sequential [3] [1])) := (Trainer.create model
      { backend := .maintained .cuda, seed := 3, deterministic := true
        optimizer := optim.adam { lr := 1e-7 } }).open
    let rated : nn.Builder (nn.Sequential [3] [1]) :=
      nn.Sequential![nn.linear 3 40, nn.op .tanh, nn.dropout (shape := [40]) 0.25, nn.linear 40 1]
    let dropping ← modelSession dropped
    dropping.step (batch := true) (batch 0)
    dropping.saveRun (directory / "dropped")
    for (model, run, what) in [
        (nn.Sequential![nn.linear 3 40, nn.op .relu, nn.linear 40 1], "rate", "another activation"),
        (rated, "dropped", "another dropout rate")] do
      let other ← modelSession model
      let refused ← try
        other.loadRun (directory / run)
        pure false
      catch error => pure (error.toString.contains "other settings")
      unless refused do
        throw <| IO.userError s!"a run saved with a model of the same state layout loaded into \
          one with {what}, or was refused for another reason"
    let lines (model : nn.Builder (nn.Sequential [3] [1])) (mode : nn.Mode) :=
      ((nn.build 3 model).identityLines mode).toOption
    unless lines dropped .eval == lines rated .eval && (lines dropped .eval).isSome &&
        lines dropped .train != lines rated .train do
      throw <| IO.userError "nn.Sequential.identityLines: two dropout rates differ in evaluation \
        mode or agree in training mode"
    -- One trainer, opened in its configured binary32 and as a typed binary64 session: both take
    -- `Float` at the boundary, and the run executes in another scalar.
    let cpuTrainer := Trainer.create mlp
      { backend := .maintained .cpu, seed := 3, deterministic := true
        optimizer := optim.sgd { lr := 0.05 } }
    let narrow ← cpuTrainer.open
    narrow.step (batch := true) (batch 0)
    narrow.saveRun (directory / "binary32")
    let wide ← cpuTrainer.open (.cpu Float)
    let refused ← try
      wide.loadRun (directory / "binary32")
      pure false
    catch error => pure (error.toString.contains "other settings")
    unless refused do
      throw <| IO.userError "a run saved in binary32 loaded into a binary64 session of the same \
        trainer, or was refused for another reason"
    -- A generation cut short is rejected and leaves the session as it was.
    let name := (← IO.FS.readFile (directory / "rate" / "current")).trimAscii.toString
    let whole ← IO.FS.readBinFile (directory / "rate" / name)
    let before := ((← saved.state).bits, ← optimizerBits saved)
    for damaged in [whole.extract 0 (whole.size - 1), whole.push 0, whole.extract 0 20] do
      IO.FS.writeBinFile (directory / "rate" / name) damaged
      let refused ← try saved.loadRun (directory / "rate"); pure false catch _ => pure true
      unless refused && ((← saved.state).bits, ← optimizerBits saved) == before do
        throw <| IO.userError "a damaged generation loaded, or changed the session"

/-- `Trainer.Session.forOptimizerValues` reads a nonempty state for every built-in optimizer: the
GPU state of Adam, AdamW, Muon and SOAP, and the host state of SGD with momentum, AdaGrad, RMSProp
and Adadelta. After two Adam steps the last array holds, for each of the four parameters, the step
count `2` and the two bias-correction powers the next step reads, `CUDAAdamConfig.power` of each
beta at step `2`, on the GPU and in the host state of a CPU run alike. -/
def checkOptimizerValues : IO Unit := do
  let words (optimizer : optim.Config) (device : Backend.Device := .cuda) :
      IO (Array (Array UInt64)) := do
    let session ← (Trainer.create mlp
      { backend := .maintained device, seed := 3, deterministic := true, optimizer }).open
    for b in List.range 2 do
      session.step (batch := true) (batch b)
    let out ← IO.mkRef #[]
    session.forOptimizerValues fun values => do
      let mut entry := #[]
      for k in [:values.size] do
        entry := entry.push (values.get! k).toBits
      out.modify (·.push entry)
    out.get
  for (label, optimizer) in [
      ("Adam", optim.adam { lr := 0.01 }),
      ("AdamW", optim.adamW { lr := 0.01, weightDecay := 0.01 }),
      ("SGD with momentum", optim.sgd { lr := 0.05, momentum := some 0.9 }),
      ("AdaGrad", optim.adagrad { lr := 0.01 }),
      ("RMSProp", optim.rmsprop { lr := 0.001 }),
      ("Adadelta", optim.adadelta {}),
      ("Muon", optim.muon {}),
      ("SOAP", optim.soap {})] do
    let one ← words optimizer
    unless one.any (!·.isEmpty) do
      throw <| IO.userError s!"{label}: the optimizer state read back is empty"
  let config : Session.CUDAAdamConfig :=
    { kind := .adam, beta1 := 0.9, beta2 := 0.999, eps := 1e-8, weightDecay := 0 }
  let expected := ((List.replicate 4 [2, config.power 0.9 2, config.power 0.999 2]).flatten.map
    Float.toBits).toArray
  for device in [Backend.Device.cuda, .cpu] do
    let last := (← words (optim.adam { lr := 0.01 }) device).back?
    unless last == some expected do
      throw <| IO.userError
        s!"Adam on {device.cliName}: the counts and powers read back are {last}, not {expected}"

/-- `Trainer.Session.stateValues` reads the parameters a GPU updated from the device, with the
bits of `Trainer.Session.state`. -/
def checkStateValues : IO Unit := do
  let session ← (Trainer.create mlp
    { backend := .maintained .cuda, seed := 3, deterministic := true
      optimizer := optim.adam { lr := 0.01 } }).open
  for b in List.range 2 do
    session.step (batch := true) (batch b)
  let mut words := #[]
  for values in ← session.stateValues do
    for k in [:values.size] do
      words := words.push (values.get! k).toBits
  unless words == (← session.state).bits do
    throw <| IO.userError "the state values read from the device differ from the state"

open TorchLean.LibTorch in
/-- `meanUpdates` gives every pair the bits of its own `meanUpdate`, for buffers updated together
and alone, and for means that are the results of an earlier `meanUpdates`, in its order (read
where they are) or in another. The weight `1 / 3` rounds differently in binary64 and binary32. -/
def checkMeanUpdates : IO Unit := do
  let values (n : ℕ) (scale : Float) : IO Buffer :=
    Buffer.ofFloatArrayIO ⟨(Array.range n).map fun i => scale * (i.toFloat * 0.37 + scale).sin⟩
  let sizes := #[3, 70000, 5, 1, 65536, 4]
  let means ← sizes.mapM (values · 1000)
  let samples ← sizes.mapM (values · (-3))
  let check (means samples : Array Buffer) (w : Float) : IO (Array Buffer) := do
    let together := Buffer.meanUpdates means samples w
    let alone := means.zipWith (Buffer.meanUpdate · · w) samples
    unless together.size == means.size do
      throw <| IO.userError "running means updated together: wrong count"
    for (x, y) in together.zip alone do
      unless (← x.toBytesIO).data == (← y.toBytesIO).data do
        throw <| IO.userError "running means updated together differ from those updated alone"
    pure together
  let first ← check means samples (1.0 / 3.0)
  let second ← check first means 0.25
  discard <| check second.reverse samples.reverse 0.2

open TorchLean.LibTorch in
/-- `adamSteps` gives every buffer the bits of its own `adamStep`: binary32 and binary64 buffers in
one call, updated together and alone (one is larger than 16 MiB), at two pairs of denominators,
with a decay and without, and from moments that are the results of an earlier `adamSteps`, in its
order (read where they are) or in another. With `homes`, the buffers of index `i` are made on
device `homes[i % homes.size]`, and every result must be on the device of its parameter;
without, on the selected device. -/
def checkAdamSteps (homes : Array UInt32 := #[]) : IO Unit := do
  let values (n : ℕ) (scale : Float) (dtype : DType) : IO Buffer :=
    Buffer.ofFloatArrayIO ⟨(Array.range n).map fun i => scale * (i.toFloat * 0.37 + scale).sin⟩
      dtype
  let place (i : ℕ) (make : IO Buffer) : IO Buffer :=
    match homes[i % homes.size]? with
    | some home => withDevice home make
    | none => make
  let layout : Array (ℕ × DType) := #[(3, .float32), (70000, .float64), (5, .float32),
    (1, .float64), (65536, .float32), (4, .float32), (2 ^ 22 + 1, .float32), (7, .float64),
    (100, .float32)]
  let buffers (scale : Float) : IO (Array Buffer) :=
    layout.mapIdxM fun i (n, dtype) => place i (values n scale dtype)
  -- The denominators of the first steps at even indices and of the second steps at odd ones.
  let first : FloatArray := ⟨layout.mapIdx fun i _ => if i % 2 == 0 then 1 - 0.9 else 1 - 0.81⟩
  let second : FloatArray :=
    ⟨layout.mapIdx fun i _ => if i % 2 == 0 then 1 - 0.999 else 1 - 0.999 * 0.999⟩
  let step (decay : Option Float) (parameters gradients firstMoments secondMoments : Array Buffer)
      (first second : FloatArray) : IO (Array (Buffer × Buffer × Buffer)) := do
    let together := Buffer.adamSteps parameters gradients firstMoments secondMoments
      0.9 0.1 0.999 0.001 first second 1e-8 decay (-0.01)
    unless together.size == parameters.size do
      throw <| IO.userError "Adam steps taken together: wrong count"
    let inputs := parameters.zip (gradients.zip (firstMoments.zip (secondMoments.zip
      (first.data.zip second.data))))
    for ((updated, m, v), (p, g, m₀, v₀, d₁, d₂)) in together.zip inputs do
      let (updated', m', v') :=
        Buffer.adamStep p g m₀ v₀ 0.9 0.1 0.999 0.001 d₁ d₂ 1e-8 decay (-0.01)
      for (x, y) in [(updated, updated'), (m, m'), (v, v')] do
        unless x.device == p.device do
          throw <| IO.userError "an Adam step taken together left its parameter's device"
        unless (← x.toBytesIO).data == (← y.toBytesIO).data do
          throw <| IO.userError "Adam steps taken together differ from those taken alone"
    pure together
  let reverse (a : FloatArray) : FloatArray := ⟨a.data.reverse⟩
  for decay in [none, some (-0.0001)] do
    let parameters ← buffers 1
    let gradients ← buffers (-3)
    let firstStep ← step decay parameters gradients (← parameters.mapM (Buffer.zerosLikeIO ·))
      (← parameters.mapM (Buffer.zerosLikeIO ·)) first second
    let secondStep ← step decay (firstStep.map (·.1)) (← buffers 2) (firstStep.map (·.2.1))
      (firstStep.map (·.2.2)) first second
    discard <| step decay (secondStep.map (·.1)).reverse gradients.reverse
      (secondStep.map (·.2.1)).reverse (secondStep.map (·.2.2)).reverse (reverse first)
      (reverse second)

/-- Run every check of this file. -/
def run : IO Unit := do
  IO.println "=== CUDA training steps ==="
  checkMeanUpdates
  checkAdamSteps
  checkRepeatable
  checkRunCheckpoint
  checkOptimizerValues
  checkStateValues
  checkNewtonSchulz
  checkDeviceRefusals
  checkHouseholder
  checkEigenOrder
  checkSOAPAgainstHost
  checkRunningStatistics
  checkNormalizedReplay
  checkDropout
  checkBinary64
  checkHalfPrecision
  checkMixedPrecision

end TorchLeanTest.CUDA.Steps
