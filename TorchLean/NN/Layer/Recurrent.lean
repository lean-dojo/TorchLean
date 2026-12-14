/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Layer
public import TorchLean.NN.Functional
public import TorchLean.Tensor.Layers.GRU

/-!
# Linear and recurrent layers

`linear` is the affine layer of every width and leading shape, one `Op.linear` with the weight and
bias drawn by its `Linear.Config` under two seeds; `nn.linear` builds it with seeds from the
initialization stream. The recurrent cells `rnnCell`, `lstmCell` and `gruCell` take their
parameters and the previous state as arguments, over any leading shape `lead` (a batch): each cell
operation is one operator over the whole leading shape. `Recurrent.scan` runs a cell over the
leading axis of a sequence from an initial state and returns the outputs and the final state, and
`Recurrent.scanBatch` runs it over the time axis of a batch-first sequence `lead ++ [length, width]`
with the time axis moved first and back. The layers `rnn`, `gru` (under either `GRU.Convention`)
and `lstm` take a `batchShape` and run the same cells by `Recurrent.scanBatch` from zero, a state
filled from one scalar (`functional.full`, so no host tensor of the batch's size is built at a
call), and return every hidden state, so a batch costs one operator per cell operation and time
step.
`TorchLean.NN.Layer.Recurrent.Correctness` proves that under the pure interpreter `linear` is
`Linear.batchForward`, the cells at one sequence (`lead := []`) are the Spec cells and
`Recurrent.scan` with them is the Spec sequence recursion; the cells over a nonempty leading shape
have no such theorem.
-/

@[expose] public section

namespace TorchLean

namespace nn

/-- Initializers for the weight and the bias of an affine layer. -/
structure Linear.Config where
  /--
  Weight initializer. `none` selects TorchLean's Xavier-uniform default (Glorot and Bengio,
  "Understanding the difficulty of training deep feedforward neural networks", AISTATS 2010).
  Set a scheme here to reproduce a model with a different initialization, or load the same
  parameter values into both runtimes when comparing them.
  -/
  weightInit? : Option Init.Scheme := none
  /-- Bias initializer. The default starts every output coordinate at zero. -/
  biasInit : Init.Scheme := .zeros

namespace Linear.Config

/-- Check that both widths are positive and that both initializers pass `Init.Scheme.validate`. -/
def validate (config : Linear.Config) (inputWidth outputWidth : Nat) : Except String Unit := do
  if inputWidth = 0 then
    throw "Linear: input width must be positive"
  if outputWidth = 0 then
    throw "Linear: output width must be positive"
  match config.weightInit? with
  | none => pure ()
  | some initialization => initialization.validate
  config.biasInit.validate

end Linear.Config

end nn

namespace nn.Layer

open TorchLean.Tensor
open Ops

/-! ## Convenience constructors (layers) -/

/--
Stack `count` consecutive one-row tensors starting at `start` along the leading axis.

Halves are joined pairwise, so each row is copied once per level of a balanced tree and the whole
stack costs `O(count * log count)` row copies. A full-output copy per row would cost
`O(count ^ 2)`.
-/
def stackRows {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {rows : Nat} {tail : Shape}
    (row : Fin rows → Ref (m := m) (α := α) (Shape.dim 1 tail)) :
    (start count : Nat) → start + count ≤ rows → 0 < count →
      m (Ref (m := m) (α := α) (Shape.dim count tail))
  | start, 1, hRange, _ => pure (row ⟨start, by omega⟩)
  | start, count + 2, hRange, _ => do
      let half := (count + 2) / 2
      let left ← stackRows row start half (by omega) (by omega)
      let right ← stackRows row (start + half) (count + 2 - half) (by omega) (by omega)
      let joined ← Ops.apply (m := m) (α := α)
          (.cat (s := .dim 0 tail) ⟨0, by simp⟩ [half, count + 2 - half]) (left, right, ())
      have hCount : half + (count + 2 - half) = count + 2 := by omega
      pure (hCount ▸ joined)
  termination_by _ count => count

/-- Run `step` at each leading index from `index` to `rows - 1` in order, push each output onto
`acc` as a one-row tensor, and return all `rows` rows with the final state. -/
def collectRows {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {State : Type} {rows : Nat} {tail : Shape}
    (step : Fin rows → State → m (State × Ref (m := m) (α := α) tail)) :
    (index : Nat) → index ≤ rows → State →
      (acc : Array (Ref (m := m) (α := α) (Shape.dim 1 tail))) → acc.size = index →
      m ({ result : Array (Ref (m := m) (α := α) (Shape.dim 1 tail)) // result.size = rows } ×
        State)
  | index, hIndex, state, acc, hAcc =>
      if hLt : index < rows then do
        let (next, value) ← step ⟨index, hLt⟩ state
        let row ← Ops.apply (m := m) (α := α)
            (.reshape (s := tail) (t := Shape.dim 1 tail) (by simp)) (value, ())
        collectRows step (index + 1) hLt next (acc.push row) (by rw [Array.size_push, hAcc])
      else
        pure (⟨acc, by omega⟩, state)
  termination_by index => rows - index

/--
Run `step` for each leading index in order from `initial`, and return the step outputs stacked
along a leading axis of length `rows` together with the final state. With no rows the outputs are
a zero tensor and the state is `initial`.
-/
def scanRows {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {State : Type} {rows : Nat} {tail : Shape} (initial : State)
    (step : Fin rows → State → m (State × Ref (m := m) (α := α) tail)) :
    m (Ref (m := m) (α := α) (Shape.dim rows tail) × State) := do
  let (stepRows, final) ← collectRows (m := m) (α := α) step 0 (Nat.zero_le rows) initial #[] rfl
  if hRows : 0 < rows then
    let stacked ← stackRows (m := m) (α := α) (rows := rows)
      (fun index => stepRows.val[index.val]'(by rw [stepRows.property]; exact index.isLt))
      0 rows (by omega) hRows
    pure (stacked, final)
  else
    let empty ← Ops.const (m := m) (α := α)
      (Tensor.zeros (α := α) (Shape.dim rows tail))
    pure (empty, final)

/-- Validate one positive architectural dimension. -/
def requirePositive (kind field : String) (value : Nat) : Except String Unit := do
  if value = 0 then
    throw s!"{kind}: {field} must be positive"

/-- Require positive sequence length, input width and hidden width for a recurrent layer. -/
def validateRecurrent
    (kind : String) (sequenceLength inputWidth hiddenWidth : Nat) :
    Except String Unit := do
  requirePositive kind "sequence length" sequenceLength
  requirePositive kind "input width" inputWidth
  requirePositive kind "hidden width" hiddenWidth

/--
The affine layer `y = W x + b` on the last axis of an input of shape `batchShape ++ [inputWidth]`:
one `Op.linear` at the leading shape `batchShape`, which is `Linear.forward` at `batchShape = []`
and `Linear.batchForward batchShape` otherwise (`Op.rule?_linear_forward`). The weight
`W : [outputWidth, inputWidth]` is drawn by `config.weightInit?`, Xavier uniform by default, under
`weightSeed`, and the bias `b : [outputWidth]` by `config.biasInit`, zeros by default, under
`biasSeed`. The layer's check is `config.validate inputWidth outputWidth`.

PyTorch analogue: `torch.nn.Linear(inputWidth, outputWidth)`, on an input with leading axes.
-/
def linear (inputWidth outputWidth : Nat) (batchShape : Shape := [])
    (config : Linear.Config := {}) (weightSeed biasSeed : Nat := 0) :
    Layer (batchShape ++ [inputWidth]) (batchShape ++ [outputWidth]) :=
  { kind := s!"Linear({inputWidth}, {outputWidth})"
    stateShapes := [[outputWidth, inputWidth], [outputWidth]]
    init := .cons
      (.scheme (config.weightInit?.getD (.xavierUniform inputWidth outputWidth)) weightSeed)
      (.cons (.scheme config.biasInit biasSeed) .nil)
    validateConfig := config.validate inputWidth outputWidth
    forward := fun _ {α} _ _ =>
      fun {m} _ _ =>
        fun w b x =>
          Ops.apply (m := m) (α := α)
            (.linear (lead := batchShape) (inDim := inputWidth) (outDim := outputWidth))
            (w, b, x, ())
  }

/-! ## Recurrent cells with explicit state -/

/-- The parameter shapes of an Elman RNN cell: the weight on `[x; h]` and the bias, in the order
of `Linear`. -/
def rnnCellShapes (inputWidth hiddenWidth : Nat) : List Shape :=
  [[hiddenWidth, inputWidth + hiddenWidth], [hiddenWidth]]

/-- The parameter shapes of an LSTM cell: a weight on `[x; h]` and a bias for the forget, input,
candidate and output gates, in the order of `TorchLean.LSTM`. -/
def lstmCellShapes (inputWidth hiddenWidth : Nat) : List Shape :=
  [[hiddenWidth, inputWidth + hiddenWidth], [hiddenWidth],
    [hiddenWidth, inputWidth + hiddenWidth], [hiddenWidth],
    [hiddenWidth, inputWidth + hiddenWidth], [hiddenWidth],
    [hiddenWidth, inputWidth + hiddenWidth], [hiddenWidth]]

/-- The parameter shapes of a GRU cell. Reset-before has a weight on `[x; h]` and a bias for the
reset, update and candidate gates (`GRU.ResetBefore`). Reset-after has PyTorch's packed `weight_ih`,
`weight_hh`, `bias_ih` and `bias_hh` (`GRU`). -/
def gruCellShapes : GRU.Convention → (inputWidth hiddenWidth : Nat) → List Shape
  | .resetBefore, inputWidth, hiddenWidth =>
      [[hiddenWidth, inputWidth + hiddenWidth], [hiddenWidth],
        [hiddenWidth, inputWidth + hiddenWidth], [hiddenWidth],
        [hiddenWidth, inputWidth + hiddenWidth], [hiddenWidth]]
  | .resetAfter, inputWidth, hiddenWidth =>
      [[3 * hiddenWidth, inputWidth], [3 * hiddenWidth, hiddenWidth], [3 * hiddenWidth],
        [3 * hiddenWidth]]

/-- One Elman RNN step from the previous hidden state: `tanh (W [x; h] + b)`, at every index of
the leading shape `lead` (a batch) by the same operators, each over the whole leading shape. -/
def rnnCell {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {lead : Shape}
    {inputWidth hiddenWidth : Nat}
    (params : Pack (Ref (m := m) (α := α)) (rnnCellShapes inputWidth hiddenWidth))
    (input : Ref (m := m) (α := α) (lead ++ [inputWidth]))
    (previous : Ref (m := m) (α := α) (lead ++ [hiddenWidth])) :
    m (Ref (m := m) (α := α) (lead ++ [hiddenWidth])) :=
  match params with
  | .cons weight (.cons bias .nil) => do
      let concat ← functional.catAfter (m := m) (α := α) (tail := .scalar) input previous
      let pre ← Ops.apply (m := m) (α := α)
          (.linear (lead := lead) (inDim := inputWidth + hiddenWidth) (outDim := hiddenWidth))
          (weight, bias, concat, ())
      Ops.apply (m := m) (α := α) (.tanh (s := lead ++ [hiddenWidth])) (pre, ())

/-- One LSTM step from the previous `(hidden, cell)` state to the next one, with the gate
equations of `TorchLean.LSTM.cell`, at every index of the leading shape `lead` by the same
operators, each over the whole leading shape. -/
def lstmCell {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {lead : Shape}
    {inputWidth hiddenWidth : Nat}
    (params : Pack (Ref (m := m) (α := α)) (lstmCellShapes inputWidth hiddenWidth))
    (input : Ref (m := m) (α := α) (lead ++ [inputWidth]))
    (previous : Ref (m := m) (α := α) (lead ++ [hiddenWidth]) ×
      Ref (m := m) (α := α) (lead ++ [hiddenWidth])) :
    m (Ref (m := m) (α := α) (lead ++ [hiddenWidth]) ×
      Ref (m := m) (α := α) (lead ++ [hiddenWidth])) :=
  match params with
  | .cons wF (.cons bF (.cons wI (.cons bI (.cons wC (.cons bC (.cons wO (.cons bO .nil))))))) => do
      let (hPrev, cPrev) := previous
      let concat ← functional.catAfter (m := m) (α := α) (tail := .scalar) input hPrev
      let affine (w : Ref (m := m) (α := α) [hiddenWidth, inputWidth + hiddenWidth])
          (b : Ref (m := m) (α := α) [hiddenWidth]) :=
        Ops.apply (m := m) (α := α)
          (.linear (lead := lead) (inDim := inputWidth + hiddenWidth) (outDim := hiddenWidth))
          (w, b, concat, ())
      let f_pre ← affine wF bF
      let f ← Ops.apply (m := m) (α := α)
          (.sigmoid (s := lead ++ [hiddenWidth])) (f_pre, ())
      let i_pre ← affine wI bI
      let i ← Ops.apply (m := m) (α := α)
          (.sigmoid (s := lead ++ [hiddenWidth])) (i_pre, ())
      let g_pre ← affine wC bC
      let g ← Ops.apply (m := m) (α := α) (.tanh (s := lead ++ [hiddenWidth]))
          (g_pre, ())
      let o_pre ← affine wO bO
      let o ← Ops.apply (m := m) (α := α)
          (.sigmoid (s := lead ++ [hiddenWidth])) (o_pre, ())
      let fc ← Ops.apply (m := m) (α := α) (.mul (s := lead ++ [hiddenWidth]))
          (f, cPrev, ())
      let ig ← Ops.apply (m := m) (α := α) (.mul (s := lead ++ [hiddenWidth]))
          (i, g, ())
      let c_t ← Ops.apply (m := m) (α := α) (.add (s := lead ++ [hiddenWidth]))
          (fc, ig, ())
      let tanhC ← Ops.apply (m := m) (α := α)
          (.tanh (s := lead ++ [hiddenWidth])) (c_t, ())
      let h_t ← Ops.apply (m := m) (α := α) (.mul (s := lead ++ [hiddenWidth]))
          (o, tanhC, ())
      pure (h_t, c_t)

/-- The GRU output `(1 - z) * n + z * h` from the update gate's preactivation `zPre`, its value
`z`, the candidate `n` and the previous state `h`, at every index of the leading shape `lead`, with
`1 - z` computed as `sigmoid (-zPre)`: five operators, `neg`, `sigmoid`, two `mul` and `add`. -/
def gruBlend {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {lead : Shape} {hiddenWidth : Nat}
    (zPre z n previous : Ref (m := m) (α := α) (lead ++ [hiddenWidth])) :
    m (Ref (m := m) (α := α) (lead ++ [hiddenWidth])) := do
  let hs : Shape := lead ++ [hiddenWidth]
  let complementPre ← Ops.apply (m := m) (α := α) (.neg (s := hs)) (zPre, ())
  let complement ← Ops.apply (m := m) (α := α) (.sigmoid (s := hs)) (complementPre, ())
  let newContribution ← Ops.apply (m := m) (α := α) (.mul (s := hs)) (complement, n, ())
  let previousContribution ← Ops.apply (m := m) (α := α) (.mul (s := hs)) (z, previous, ())
  Ops.apply (m := m) (α := α) (.add (s := hs)) (newContribution, previousContribution, ())

/--
One GRU step from the previous hidden state under `convention`, at every index of the leading
shape `lead` by the same operators, each over the whole leading shape.

Reset-before is Cho et al.'s cell, `n = tanh (W_n [x; r * h] + b_n)`. Reset-after is PyTorch's,
which multiplies the whole recurrent candidate block, recurrent bias included, by the reset gate
(`GRU`). Both compute `1 - z` as `sigmoid (-z_pre)`, which subtracts no rounded
gate from one but needs `neg`, so an interpreter that does not support `neg` does not support the
cell.
-/
def gruCell {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] (convention : GRU.Convention)
    {lead : Shape} {inputWidth hiddenWidth : Nat}
    (params : Pack (Ref (m := m) (α := α)) (gruCellShapes convention inputWidth hiddenWidth))
    (input : Ref (m := m) (α := α) (lead ++ [inputWidth]))
    (previous : Ref (m := m) (α := α) (lead ++ [hiddenWidth])) :
    m (Ref (m := m) (α := α) (lead ++ [hiddenWidth])) :=
  let hs : Shape := lead ++ [hiddenWidth]
  match convention, params with
  | .resetBefore,
      .cons wReset (.cons bReset (.cons wUpdate (.cons bUpdate (.cons wNew (.cons bNew .nil))))) =>
      do
      let affine (w : Ref (m := m) (α := α) [hiddenWidth, inputWidth + hiddenWidth])
          (b : Ref (m := m) (α := α) [hiddenWidth])
          (x : Ref (m := m) (α := α) (lead ++ [inputWidth + hiddenWidth])) :=
        Ops.apply (m := m) (α := α)
          (.linear (lead := lead) (inDim := inputWidth + hiddenWidth) (outDim := hiddenWidth))
          (w, b, x, ())
      let concat ← functional.catAfter (m := m) (α := α) (tail := .scalar) input previous
      let r_pre ← affine wReset bReset concat
      let r ← Ops.apply (m := m) (α := α) (.sigmoid (s := hs)) (r_pre, ())
      let z_pre ← affine wUpdate bUpdate concat
      let z ← Ops.apply (m := m) (α := α) (.sigmoid (s := hs)) (z_pre, ())
      let r_hPrev ← Ops.apply (m := m) (α := α) (.mul (s := hs)) (r, previous, ())
      let concat2 ← functional.catAfter (m := m) (α := α) (tail := .scalar) input r_hPrev
      let n_pre ← affine wNew bNew concat2
      let n ← Ops.apply (m := m) (α := α) (.tanh (s := hs)) (n_pre, ())
      gruBlend (m := m) (α := α) z_pre z n previous
  | .resetAfter, .cons inputWeight (.cons hiddenWeight (.cons inputBias (.cons hiddenBias .nil))) =>
      do
      let inputGates ← Ops.apply (m := m) (α := α)
          (.linear (lead := lead) (inDim := inputWidth) (outDim := 3 * hiddenWidth))
          (inputWeight, inputBias, input, ())
      let hiddenGates ← Ops.apply (m := m) (α := α)
          (.linear (lead := lead) (inDim := hiddenWidth) (outDim := 3 * hiddenWidth))
          (hiddenWeight, hiddenBias, previous, ())
      -- The packed gates are the blocks reset, update and candidate, in that order, and
      -- `gate values i` slices block `i`.
      let gate := fun (values : Ref (m := m) (α := α) (lead ++ [3 * hiddenWidth]))
          (index : Fin 3) =>
        functional.narrowAfter (m := m) (α := α) (tail := .scalar) values
          (index.val * hiddenWidth) hiddenWidth (by
            show _ ≤ 3 * hiddenWidth
            simpa [Nat.add_mul] using
              Nat.mul_le_mul_right hiddenWidth (Nat.succ_le_of_lt index.isLt))
      let inputReset ← gate inputGates 0
      let hiddenReset ← gate hiddenGates 0
      let resetPre ← Ops.apply (m := m) (α := α) (.add (s := hs)) (inputReset, hiddenReset, ())
      let reset ← Ops.apply (m := m) (α := α) (.sigmoid (s := hs)) (resetPre, ())
      let inputUpdate ← gate inputGates 1
      let hiddenUpdate ← gate hiddenGates 1
      let updatePre ← Ops.apply (m := m) (α := α) (.add (s := hs)) (inputUpdate, hiddenUpdate, ())
      let update ← Ops.apply (m := m) (α := α) (.sigmoid (s := hs)) (updatePre, ())
      let inputCandidate ← gate inputGates 2
      let hiddenCandidate ← gate hiddenGates 2
      let resetCandidate ← Ops.apply (m := m) (α := α)
          (.mul (s := hs)) (reset, hiddenCandidate, ())
      let candidatePre ← Ops.apply (m := m) (α := α)
          (.add (s := hs)) (inputCandidate, resetCandidate, ())
      let candidate ← Ops.apply (m := m) (α := α) (.tanh (s := hs)) (candidatePre, ())
      gruBlend (m := m) (α := α) updatePre update candidate previous

end nn.Layer

namespace Recurrent
open TorchLean.nn.Layer
open TorchLean.Ops

/--
Run `step` over the leading axis of `inputs` from `initial`: the step outputs stacked along that
axis, and the final state. An empty sequence gives a zero tensor and `initial`. The inputs are read
by `Ops.splitBatch`, so a sequence of `length` steps reads and pulls back `O(length log length)`
input rows, not a whole-input pullback per step.
-/
def scan {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {State : Type} {length : Nat}
    {σ τ : Shape} (step : Ref (m := m) (α := α) σ → State → m (State × Ref (m := m) (α := α) τ))
    (initial : State) (inputs : Ref (m := m) (α := α) (Shape.dim length σ)) :
    m (Ref (m := m) (α := α) (Shape.dim length τ) × State) := do
  let rows ← Ops.splitBatch (m := m) (α := α) inputs
  scanRows (m := m) (α := α) initial fun t state => step (Tensor.readArray rows.1 rows.2 t) state

/-- Moving the axis after `lead` first: its extent `n`, then `lead` and the axes after it. -/
theorem timeMajor_shape (lead rest : Shape) (n : Nat)
    (h : lead.length < (lead ++ n :: rest).rank) :
    (lead ++ n :: rest).extent ⟨lead.length, h⟩ :: (lead ++ n :: rest).eraseIdx lead.length =
      Shape.dim n (lead ++ rest) := by
  simp [Shape.extent, List.eraseIdx_append_of_length_le]

/--
Run `step` over the time axis of a batch-first sequence of shape `lead ++ [length, inputWidth]`
from `initial`: the time axis is moved first (`axisFirst`), `scan` runs `step` once per time on
the whole leading shape `lead`, and the outputs' time axis is moved back after `lead`
(`axisBack`). The outputs and the final state; an empty sequence gives a zero tensor and
`initial`. At `lead = []` the two moves are the identity permutation.
-/
def scanBatch {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {State : Type} {lead : Shape}
    {length inputWidth outputWidth : Nat}
    (step : Ref (m := m) (α := α) (lead ++ [inputWidth]) → State →
      m (State × Ref (m := m) (α := α) (lead ++ [outputWidth])))
    (initial : State) (inputs : Ref (m := m) (α := α) (lead ++ [length, inputWidth])) :
    m (Ref (m := m) (α := α) (lead ++ [length, outputWidth]) × State) := do
  have hIn : lead.length < (lead ++ [length, inputWidth]).rank := by simp [Shape.rank]
  have hOut : lead.length < (lead ++ [length, outputWidth]).rank := by simp [Shape.rank]
  let timeMajor ← axisFirst (m := m) (α := α) inputs ⟨lead.length, hIn⟩
  let (outputs, final) ← scan (m := m) (α := α) step initial
    (Ref.cast (timeMajor_shape lead [inputWidth] length hIn) timeMajor)
  let batchMajor ← axisBack (m := m) (α := α) (s := lead ++ [length, outputWidth])
    ⟨lead.length, hOut⟩ (Ref.cast (timeMajor_shape lead [outputWidth] length hOut).symm outputs)
  pure (batchMajor, final)

end Recurrent

namespace nn.Layer
open TorchLean.Tensor
open Ops

/--
Vanilla RNN layer over a batch-first sequence of shape `batchShape ++ [sequenceLength, inputWidth]`.

Semantics, at every index of `batchShape`:
$$
h_t=\tanh\!\left(W[x_t;h_{t-1}]+b\right),
\qquad h_{-1}=0.
$$

The layer runs `nn.Layer.rnnCell`, which is built from TorchLean operators, over the
`sequenceLength` time steps by `Recurrent.scanBatch`, each step one operator per cell operation
over the whole batch, so it runs on the CPU and CUDA backends. The weight uses Xavier uniform
initialization under `weightSeed` and the bias starts at zero.

PyTorch analogy: `torch.nn.RNN(inputWidth, hiddenWidth, nonlinearity="tanh", batch_first=True)`
for `batchShape = [batch]`, and a single sequence at the default `batchShape = []`.
Docs: https://docs.pytorch.org/docs/stable/generated/torch.nn.RNN.html
-/
def rnn (sequenceLength inputWidth hiddenWidth : Nat) (weightSeed : Nat := 0)
    (batchShape : Shape := []) :
    Layer (batchShape ++ [sequenceLength, inputWidth])
      (batchShape ++ [sequenceLength, hiddenWidth]) :=
  let WShape : Shape := [hiddenWidth, inputWidth + hiddenWidth]
  let bShape : Shape := [hiddenWidth]
  { kind := s!"RNN({inputWidth}, {hiddenWidth})"
    stateShapes := [WShape, bShape]
    init := .cons (.scheme (.xavierUniform (inputWidth + hiddenWidth) hiddenWidth) weightSeed)
      (.cons (.scheme .zeros) .nil)
    validateConfig :=
      validateRecurrent "RNN" sequenceLength inputWidth hiddenWidth
    forward := fun _ {α} _ _ =>
      fun {m} _ _ =>
        fun w b xs =>
          show m (Ref (m := m) (α := α) (batchShape ++ [sequenceLength, hiddenWidth])) from do
          let h0 ← functional.full (m := m) (α := α) (batchShape ++ [hiddenWidth]) 0
          Prod.fst <$> Recurrent.scanBatch (m := m) (α := α) (fun x_t hPrev => do
            let h_t ← rnnCell (m := m) (α := α) (.cons w (.cons b .nil)) x_t hPrev
            pure (h_t, h_t)) h0 xs
  }

/-- The initialization plan of a GRU cell's parameters under `convention`: each weight Xavier
uniform, the `i`-th in state order under the seed `weightSeeds.getD i 0`, and each bias zero. -/
def gruCellInit (convention : GRU.Convention) (inputWidth hiddenWidth : Nat)
    (weightSeeds : Array Nat) : Init.Plan (gruCellShapes convention inputWidth hiddenWidth) :=
  let seed (i : Nat) := weightSeeds.getD i 0
  match convention with
  | .resetBefore =>
      .cons (.scheme (.xavierUniform (inputWidth + hiddenWidth) hiddenWidth) (seed 0)) <|
      .cons (.scheme .zeros) <|
      .cons (.scheme (.xavierUniform (inputWidth + hiddenWidth) hiddenWidth) (seed 1)) <|
      .cons (.scheme .zeros) <|
      .cons (.scheme (.xavierUniform (inputWidth + hiddenWidth) hiddenWidth) (seed 2)) <|
      .cons (.scheme .zeros) .nil
  | .resetAfter =>
      .cons (.scheme (.xavierUniform inputWidth (3 * hiddenWidth)) (seed 0)) <|
      .cons (.scheme (.xavierUniform hiddenWidth (3 * hiddenWidth)) (seed 1)) <|
      .cons (.scheme .zeros) <| .cons (.scheme .zeros) .nil

/--
GRU sequence layer over a batch-first sequence of shape
`batchShape ++ [sequenceLength, inputWidth]` under `convention`, by default `resetAfter`, the
recurrence of `torch.nn.GRU` (`batch_first=True` for `batchShape = [batch]`, a single sequence at
the default `batchShape = []`).

Both conventions start from $h_{-1}=0$ and compute

$$
\begin{aligned}
r_t &= \operatorname{sigmoid}(W_r[x_t;h_{t-1}]+b_r),\\
z_t &= \operatorname{sigmoid}(W_z[x_t;h_{t-1}]+b_z),\\
h_t &= (1-z_t)\odot n_t+z_t\odot h_{t-1},
\end{aligned}
$$

where `resetBefore`, Cho et al.'s cell, resets the previous hidden state before the hidden columns
of the candidate matrix $W_n=[W_{nx}\;W_{nh}]$ are applied,

$$
n_t = \tanh\!\left(W_{nx}x_t+W_{nh}(r_t\odot h_{t-1})+b_n\right),
$$

and `resetAfter`, PyTorch's, applies the reset after the recurrent product, recurrent candidate
bias included:

$$
n_t = \tanh\!\left(W_{nx}x_t+b_{nx}+r_t\odot(W_{nh}h_{t-1}+b_{nh})\right).
$$

A general matrix does not commute with elementwise reset multiplication, and $r_t\odot b_{nh}$ is
not a constant bias, so concatenating or reordering checkpoint tensors and adding their biases
cannot generally turn a PyTorch GRU into the reset-before cell.

The state is `gruCellShapes convention`. Under `resetAfter` it is `weight_ih, weight_hh, bias_ih,
bias_hh`, with reset/update/candidate rows in each tensor; the fields of `GRU` come in the same
order, so copied tensors need no gate permutation or bias merging. Under `resetBefore` it is
`wReset, bReset, wUpdate, bUpdate, wNew, bNew`: every weight has shape
`[hiddenWidth, inputWidth + hiddenWidth]`, with input columns first and hidden columns second, and
every bias has shape `[hiddenWidth]`. PyTorch's reset and update bias pairs may be summed to
reproduce those gates' forward equations, but training one merged bias differs from updating two
independent bias parameters.

The `i`-th weight in state order uses Xavier uniform initialization under the seed
`weightSeeds.getD i 0`, and the biases start at zero (`gruCellInit`). Each forward call runs
`gruCell convention` over the `sequenceLength` time steps of the input by `Recurrent.scanBatch`
from a fresh zero hidden state, each step one operator per cell operation over the whole batch,
and returns every hidden state, the last one as its final time step; the layer accepts no initial
hidden state and carries none between calls. `gruCell convention` with `Recurrent.scan` runs the
same step from a supplied state and returns the final state.
-/
def gru (sequenceLength inputWidth hiddenWidth : Nat)
    (convention : GRU.Convention := .resetAfter) (weightSeeds : Array Nat := #[])
    (batchShape : Shape := []) :
    Layer (batchShape ++ [sequenceLength, inputWidth])
      (batchShape ++ [sequenceLength, hiddenWidth]) :=
  { kind := match convention with
      | .resetBefore => s!"ChoGRU({inputWidth}, {hiddenWidth})"
      | .resetAfter => s!"GRU(resetAfter, {inputWidth}, {hiddenWidth})"
    stateShapes := gruCellShapes convention inputWidth hiddenWidth
    init := gruCellInit convention inputWidth hiddenWidth weightSeeds
    validateConfig :=
      validateRecurrent "GRU" sequenceLength inputWidth hiddenWidth
    forward := fun _ {α} _ _ => fun {m} _ _ =>
      CurriedRef.curry (Ref := Ref (m := m) (α := α))
        (ss := gruCellShapes convention inputWidth hiddenWidth ++
          [batchShape ++ [sequenceLength, inputWidth]])
        (β := m (Ref (m := m) (α := α) (batchShape ++ [sequenceLength, hiddenWidth])))
        fun args => do
          let (params, inputs) := Pack.unsnoc (F := Ref (m := m) (α := α))
            (ss := gruCellShapes convention inputWidth hiddenWidth)
            (τ := batchShape ++ [sequenceLength, inputWidth]) args
          let initial ← functional.full (m := m) (α := α) (batchShape ++ [hiddenWidth]) 0
          Prod.fst <$> Recurrent.scanBatch (m := m) (α := α) (fun input previous => do
            let hidden ← gruCell (m := m) (α := α) convention params input previous
            pure (hidden, hidden)) initial inputs }

/--
LSTM layer over a batch-first sequence of shape `batchShape ++ [sequenceLength, inputWidth]`.

The layer runs `nn.Layer.lstmCell`, an LSTM step with the standard four gates, over the
`sequenceLength` time steps by `Recurrent.scanBatch` from $(h_{-1},c_{-1})=(0,0)$, each step one
operator per cell operation over the whole batch, and returns every hidden state. The four gate
weights use Xavier uniform initialization, one seed each, and the biases start at zero.

PyTorch analogy: `torch.nn.LSTM(inputWidth, hiddenWidth, batch_first=True)` for
`batchShape = [batch]`, and a single sequence at the default `batchShape = []`.
Docs: https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html
-/
def lstm (sequenceLength inputWidth hiddenWidth : Nat)
    (forgetWeightSeed inputWeightSeed candidateWeightSeed outputWeightSeed : Nat := 0)
    (batchShape : Shape := []) :
    Layer (batchShape ++ [sequenceLength, inputWidth])
      (batchShape ++ [sequenceLength, hiddenWidth]) :=
  let WShape : Shape := [hiddenWidth, inputWidth + hiddenWidth]
  let bShape : Shape := [hiddenWidth]
  { kind := s!"LSTM({inputWidth}, {hiddenWidth})"
    stateShapes := [WShape, bShape, WShape, bShape, WShape, bShape, WShape, bShape]
    init :=
      .cons (.scheme (.xavierUniform (inputWidth + hiddenWidth) hiddenWidth) forgetWeightSeed) <|
      .cons (.scheme .zeros) <|
      .cons (.scheme (.xavierUniform (inputWidth + hiddenWidth) hiddenWidth) inputWeightSeed) <|
      .cons (.scheme .zeros) <|
      .cons (.scheme (.xavierUniform (inputWidth + hiddenWidth) hiddenWidth) candidateWeightSeed) <|
      .cons (.scheme .zeros) <|
      .cons (.scheme (.xavierUniform (inputWidth + hiddenWidth) hiddenWidth) outputWeightSeed) <|
      .cons (.scheme .zeros) .nil
    validateConfig :=
      validateRecurrent "LSTM" sequenceLength inputWidth hiddenWidth
    forward := fun _ {α} _ _ =>
      fun {m} _ _ =>
        fun wF bF wI bI wC bC wO bO xs =>
          show m (Ref (m := m) (α := α) (batchShape ++ [sequenceLength, hiddenWidth])) from do
          let h0 ← functional.full (m := m) (α := α) (batchShape ++ [hiddenWidth]) 0
          let c0 ← functional.full (m := m) (α := α) (batchShape ++ [hiddenWidth]) 0
          Prod.fst <$> Recurrent.scanBatch (m := m) (α := α) (fun x_t state => do
            let next ← lstmCell (m := m) (α := α)
              (.cons wF (.cons bF (.cons wI (.cons bI (.cons wC (.cons bC (.cons wO
                (.cons bO .nil)))))))) x_t state
            pure (next, next.1)) (h0, c0) xs
  }

end nn.Layer
end TorchLean
