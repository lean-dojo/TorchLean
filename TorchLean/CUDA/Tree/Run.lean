/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.Tree.Device
public import TorchLean.CUDA.Tree.Fold
public import TorchLean.CUDA.Tree.Row
public import TorchLean.Tensor.List

/-!
# Folds on the device

The device runs a fold one level at a time, from the deepest level up. Each level is one launch
of a row kernel (`Tree.Row.emit`): thread `k` reads row `k` of the level from the columns of the
arena and the results of the next level as the input after the step's own, and writes the result
of the row. `Step.schedule` is this computation in Lean. It succeeds when every row of every
level succeeds, and `Step.schedule_eq` proves that it then gives the results of `Step.results`,
all of them successes, so each root it returns is the reference result of its value
(`Fold.schedule_decodeAt`). `Step.denotes_level` proves that the native source of a level computes
the rows of `Step.level` from the results below, failed reads included, and `Step.denotes_source`
that `Step.source` renders that source for native scalars whose words are the bits of their
literals, as they are for `Float` and `Float32` (`Scalar.bits_float`, `Scalar.bits_float32`).
The schedule and these theorems hold in the arithmetic of the step, any `Kernel.Arithmetic`.

Three parts are trusted and tested rather than proved. First, the arithmetic: the device runs a
step only with a `Scalar` instance whose arithmetic is the step's (the premise `native` of every
entry point that launches), the class relates that arithmetic to the arithmetic of its format
(`Scalar.isHom_arithmetic`), and every kernel of `Kernel.Launch` assumes that the GPU computes the
arithmetic of the format. Second, the launch contract of `tree.cpp` (one launch per level, `count`
the size of the level, its full columns, and the results of the level below as the last input),
which the tests check. Third, the rendering of configured formats through `Tree.Row.emitBinary`,
which, like upstream `Kernel.CUDA.emitBinary`, is tested only.

`Step.runDevice` launches the levels through the private `@[extern]` entry point `Arena.Handle.fold`
of `csrc/libtorch/tree.cpp`, trusted native code like the kernel launchers of `Kernel.Launch`, and
private like them, so that only kernels generated here reach it. `Step.runBlocks` does the same with
inputs packed already, as a hylomorphism folds the levels it builds on the device with the blocks of
its expansion. Both fold a `DeviceArena`, whose scalars are encoded by the `Scalar` instance
recorded in its type, the same instance the step uses. A read that fails on the device sets the
error record, every later thread returns at once, and `Fold.run` then computes the results on the
host from the downloaded arena, so a failure comes back as the error of `Step.results`.

The lemmas on optional `mapM` give each entry of a successful result at its position, the converse
of `TorchLean.List.mapM_some_of_getElem`.
-/

@[expose] public section

namespace TorchLean.List

/-- A successful optional `mapM` gives each entry of its result at its position. -/
theorem getElem?_of_mapM_some {β γ : Type} {f : β → Option γ} :
    ∀ {l : List β} {l' : List γ}, l.mapM f = some l' → ∀ m (hm : m < l.length), l'[m]? = f l[m]
  | [], _, _, _, hm => absurd hm (Nat.not_lt_zero _)
  | x :: xs, l', h, m, hm => by
      simp only [List.mapM_cons, Option.bind_eq_bind, Option.bind_eq_some_iff, pure,
        Option.some.injEq] at h
      obtain ⟨y, hy, ys, hys, rfl⟩ := h
      cases m with
      | zero => simp [hy]
      | succ m => simpa using TorchLean.List.getElem?_of_mapM_some hys m (by simpa using hm)

end TorchLean.List

namespace TorchLean.Array

/-- A successful optional `mapM` over an array keeps the size. -/
theorem size_of_mapM_some {β γ : Type} {f : β → Option γ} {xs : Array β} {ys : Array γ}
    (h : xs.mapM f = some ys) : ys.size = xs.size := by
  rw [Array.mapM_eq_mapM_toList] at h
  cases hl : xs.toList.mapM f with
  | none => simp [hl] at h
  | some l =>
    simp [hl] at h
    subst h
    simpa using TorchLean.List.mapM_some_length hl

/-- A successful optional `mapM` over an array gives each entry of its result at its position. -/
theorem getElem?_of_mapM_some {β γ : Type} {f : β → Option γ} {xs : Array β} {ys : Array γ}
    (h : xs.mapM f = some ys) (k : Nat) (hk : k < xs.size) : ys[k]? = f xs[k] := by
  rw [Array.mapM_eq_mapM_toList] at h
  cases hl : xs.toList.mapM f with
  | none => simp [hl] at h
  | some l =>
    simp [hl] at h
    subst h
    rw [List.getElem?_toArray]
    exact TorchLean.List.getElem?_of_mapM_some hl k (by simpa using hk)

end TorchLean.Array

namespace TorchLean.Except

/-- The option of an `Except` value is `some y` exactly when the value is the success `y`. -/
theorem toOption_eq_some_iff {ε β : Type} {x : Except ε β} {y : β} :
    x.toOption = some y ↔ x = .ok y := by
  cases x <;> simp [Except.toOption]

end TorchLean.Except

namespace TorchLean.Kernel

variable {α : Type}

/-- The words of `Float` scalars are the bits of their binary64 literals. -/
theorem Scalar.bits_float (x : Float) :
    (Kernel.instScalarFloat.toBits x).toNat.toUInt64 =
    (Kernel.CUDA.Literal.ofValue .binary64 x).bits :=
  UInt64.ofNat_toNat

/-- The words of `Float32` scalars are the bits of their binary32 literals. -/
theorem Scalar.bits_float32 (x : Float32) :
    (Kernel.instScalarFloat32.toBits x).toNat.toUInt64 =
    (Kernel.CUDA.Literal.ofValue .binary32 x).bits := by
  apply UInt64.toNat.inj
  simp [Kernel.CUDA.Literal.ofValue, Kernel.CUDA.Literal.bits, Numeric.Word.toBits]

end TorchLean.Kernel

namespace TorchLean.Tree

variable {α : Type}

namespace Step

section

variable {m s : Nat} [Inhabited α]

/-- A level has one result per row. -/
@[simp] theorem size_level (S : Step α m s) (read : Kernel.Reader α) (level : Arena.Level α)
    (below : Array (Except Kernel.Error α)) : (S.level read level below).size = level.tag.size :=
  Array.size_ofFn

/-- Row `k` of a level computes its result from the variables of the row. -/
theorem getElem_level (S : Step α m s) (read : Kernel.Reader α) (level : Arena.Level α)
    (below : Array (Except Kernel.Error α)) {k : Nat} (hk : k < (S.level read level below).size) :
    (S.level read level below)[k] =
      S.expr.eval S.arithmetic (reader read S.inputs below) (level.env m s k) := by
  have hk' : k < level.tag.size := by simpa using hk
  simp [Step.level, Arena.Level.env, hk']

/-- The device schedule of a fold: the results of the levels from the deepest up, each level from
the results of the next, and no results at all once a row fails. -/
def schedule (S : Step α m s) (read : Kernel.Reader α) (levels : List (Arena.Level α)) :
    Option (Array α) :=
  levels.foldr (fun level below => below.bind fun below =>
    (S.level read level (below.map .ok)).mapM Except.toOption) (some #[])

private theorem map_ok_of_mapM {ε β : Type} {xs : Array (Except ε β)} {vs : Array β}
    (h : xs.mapM Except.toOption = some vs) : vs.map .ok = xs := by
  have hs := TorchLean.Array.size_of_mapM_some h
  apply Array.ext (by simp [hs])
  intro k _ hk
  have hv := TorchLean.Array.getElem?_of_mapM_some h k hk
  rw [Array.getElem?_eq_getElem (by omega)] at hv
  simp [TorchLean.Except.toOption_eq_some_iff.1 hv.symm]

/-- A schedule that succeeds gives the results of the levels, all of them successes. -/
theorem schedule_eq (S : Step α m s) (read : Kernel.Reader α) :
    ∀ (levels : List (Arena.Level α)) {vs : Array α}, S.schedule read levels = some vs →
      vs.map .ok = levels.foldr (S.level read) #[]
  | [], vs, h => by simp [schedule] at h; simp [← h]
  | level :: levels, vs, h => by
    simp only [schedule, List.foldr_cons] at h
    obtain ⟨below, hb, hvs⟩ := Option.bind_eq_some_iff.1 h
    rw [List.foldr_cons, ← schedule_eq S read levels hb]
    exact map_ok_of_mapM hvs

end

/-- The native source of a level computes the rows of `Step.level`. Thread `index` of a launch
over the columns of `level`, whose last input holds the results `below` of the next level, gives
the result of row `index`, failed reads included. -/
theorem denotes_level {format : Kernel.CUDA.Format} {m s : Nat} [Inhabited format.Value]
    (S : Step format.Value m s)
    (read : Kernel.Reader format.Value) (size : Nat → UInt64) (load : Nat → UInt64 → format.Value)
    (hRead : ∀ op, op < S.inputs → ∀ i, read op i = if i ≥ size op then
      .error (.bounds op i (size op).toNat) else .ok (load op i))
    (level : Arena.Level format.Value) (below : Array format.Value)
    (hBelow : below.size < UInt64.size) {generated : Kernel.CUDA.Source}
    (hSource : Row.emit format (fun x => (Kernel.CUDA.Literal.ofValue format x).bits)
    (S.inputs + 1) S.expr =
      .ok generated) :
    Row.Denotes format S.arithmetic (S.inputs + 1)
      (fun op => if op = S.inputs then below.size.toUInt64 else size op)
      (fun op i => if op = S.inputs then below[i.toNat]?.getD default else load op i)
      (fun index => level.env m s index.toNat) generated.text
      (fun recorded block blockSize thread count _ =>
        let index := block.toUInt64 * blockSize.toUInt64 + thread.toUInt64
        if index ≥ count then some (.ok none)
        else if recorded then some (.ok none)
        else some ((S.expr.eval S.arithmetic (reader read S.inputs (below.map .ok))
          (level.env m s index.toNat)).map some)) := by
  refine Row.denotes_emit format S.arithmetic (reader read S.inputs (below.map .ok))
    (S.inputs + 1) _ _ (fun op hop i => ?_) (fun index => level.env m s index.toNat) S.expr hSource
  have hs : below.size.toUInt64.toNat = below.size := UInt64.toNat_ofNat_of_lt' hBelow
  by_cases h : op = S.inputs
  · subst h
    by_cases hi : i ≥ below.size.toUInt64
    · have hle : below.size ≤ i.toNat := by
        rw [← hs]
        exact UInt64.le_iff_toNat_le.1 hi
      simp [reader, hi, hs, hle]
    · have hlt : i.toNat < below.size := by
        rw [← hs]
        exact UInt64.lt_iff_toNat_lt.1 (UInt64.not_le.1 hi)
      simp [reader, hi, hlt]
  · simp [reader, h, hRead op (by omega) i]

end Step

/-- The levels of a native handle, of the sizes it keeps (`Arena.Handle.sizes`), folded from the
deepest up by the row kernel `source`, one launch per level over its rows, with the blocks `inputs`
as the kernel's first `arity` inputs and the results of the next level as its last. Returns the
results of level zero as words of `width` bytes, or `none` when a read failed on the device. The
runtime reads the handle with the checks of `Arena.Handle.words`, checks its slots, and rejects
a count of blocks other than `arity` and a block that ends in a partial word before it uploads
any. -/
@[never_extract, extern "torchlean_tree_fold"]
private opaque Arena.Handle.fold (handle : @& Arena.Handle) (format : UInt32)
    (descriptor : @& String) (width indexSlots scalarSlots : UInt64) (source : @& String)
    (arity : UInt64) (inputs : @& Array ByteArray) : IO (Option ByteArray)

/-- The inputs of the row kernels that read `count` inputs, packed for the native entry points by
`Inputs.pack` only, with the codec of the scalars `scalar`: one block per input, so that every
block is at the position of the kernel's argument that reads it. Two scalars of one type can read
one word as two values, so a consumer takes the inputs of its own scalars and reads every block
with the codec that wrote it. -/
structure Inputs {α : Type} (scalar : Kernel.Scalar α) (count : Nat) where
  private mk ::
  /-- Block `op` holds the words of input `op`. -/
  blocks : Array ByteArray
  /-- There is one block per input. -/
  size_blocks : blocks.size = count

/-- The arrays `inputs` packed for kernels that read `count` inputs: block `op` holds the scalars
of `inputs[op]` as `scalar.packArray` writes them, and is empty past the end of `inputs`, where
every read of the kernel fails, as with `Kernel.Reader.ofArrays`. -/
@[no_expose] def Inputs.pack (scalar : Kernel.Scalar α) (count : Nat) (inputs : Array (Array α)) :
    Inputs scalar count :=
  ⟨(Array.range count).map fun op => scalar.packArray (inputs[op]?.getD #[]), by simp⟩

namespace Step

variable {m s : Nat} [Inhabited α]

/-- The source of the row kernel of `e` with `inputs` inputs, for the precision of the scalars
`scalar`: thread `index` reads variable `p` from column `p` and writes `e` to `output[index]`. -/
@[no_expose] def rowSource (scalar : Kernel.Scalar α) (inputs : Nat)
    {Γ : List Kernel.Ty} {t : Kernel.Ty}
    (e : Kernel.Expr α Γ t) : Except String String :=
  match scalar.precision with
  | .native format => do
    let generated ← Row.emit format (fun x => (scalar.toBits x).toNat.toUInt64) inputs e
    return generated.text
  | .binary format => Row.emitBinary format (fun x => (scalar.toBits x).toNat) inputs e

/-- The source of the row kernel of a step for the precision of the scalars `scalar`, with the
results of the next level as the input after the step's own. The source computes the step's
expression in the arithmetic of the scalars, which `_native` requires to be the step's. -/
-- `_native` ties the scalars' arithmetic to the step's. The body does not use it, which is what
-- unusedArguments reports.
@[no_expose, nolint unusedArguments]
def source [scalar : Kernel.Scalar α] (S : Step α m s)
    (_native : S.arithmetic = scalar.arithmetic := by rfl) : Except String String :=
  rowSource scalar (S.inputs + 1) S.expr

/-- For native scalars whose words are the bits of their literals, the text of `Step.source` is
the row kernel of `Step.denotes_level`: it computes the rows of a level from the results below,
failed reads included. -/
theorem denotes_source {format : Kernel.CUDA.Format} {m s : Nat} [Inhabited format.Value]
    [scalar : Kernel.Scalar format.Value] (S : Step format.Value m s)
    (hNative : scalar.precision = .native format)
    (hBits : ∀ x, (scalar.toBits x).toNat.toUInt64 = (Kernel.CUDA.Literal.ofValue format x).bits)
    (native : S.arithmetic = scalar.arithmetic) {text : String}
    (hSource : S.source native = .ok text)
    (read : Kernel.Reader format.Value) (size : Nat → UInt64) (load : Nat → UInt64 → format.Value)
    (hRead : ∀ op, op < S.inputs → ∀ i, read op i = if i ≥ size op then
      .error (.bounds op i (size op).toNat) else .ok (load op i))
    (level : Arena.Level format.Value) (below : Array format.Value)
    (hBelow : below.size < UInt64.size) :
    Row.Denotes format S.arithmetic (S.inputs + 1)
      (fun op => if op = S.inputs then below.size.toUInt64 else size op)
      (fun op i => if op = S.inputs then below[i.toNat]?.getD default else load op i)
      (fun index => level.env m s index.toNat) text
      (fun recorded block blockSize thread count _ =>
        let index := block.toUInt64 * blockSize.toUInt64 + thread.toUInt64
        if index ≥ count then some (.ok none)
        else if recorded then some (.ok none)
        else some ((S.expr.eval S.arithmetic (reader read S.inputs (below.map .ok))
          (level.env m s index.toNat)).map some)) := by
  unfold source rowSource at hSource
  rw [hNative] at hSource
  simp only [hBits] at hSource
  cases hEmit : Row.emit format
      (fun x => (Kernel.CUDA.Literal.ofValue format x).bits) (S.inputs + 1)
      S.expr with
  | error message => simp [hEmit, bind, Except.bind] at hSource
  | ok generated =>
      simp [hEmit, bind, Except.bind, pure, Except.pure] at hSource
      subst hSource
      exact denotes_level S read size load hRead level below hBelow hEmit

/-- The results of level zero of a device arena under a step: one launch of `Step.source` per
level of the sizes its handle keeps, from the deepest up, with the inputs `blocks`, packed by the
scalars `scalar`, as the step's inputs. The arena's scalars are encoded by `scalar` too, and the
device computes in its arithmetic, which `native` requires to be the step's. Returns `none` when a
read failed on the device. Fails when the source does not render or compile, or when the arena has
other numbers of slots than the step. -/
@[no_expose] def runBlocks [scalar : Kernel.Scalar α] (S : Step α m s) (d : DeviceArena α)
    (blocks : Inputs scalar S.inputs) (native : S.arithmetic = scalar.arithmetic := by rfl) :
    IO (Option (Array α)) := do
  unless d.indexSlots = m ∧ d.scalarSlots = s do
    throw <| IO.userError "tree fold: the arena has other slots than the step"
  let source ← IO.ofExcept (S.source native)
  let precision := scalar.precision
  let width := precision.bytes
  unless m < UInt64.size ∧ s < UInt64.size ∧ S.inputs < UInt64.size do
    throw <| IO.userError "tree fold: the step has more slots or inputs than 64 bits count"
  let some bytes ← d.handle.fold precision.tag precision.descriptor width.toUInt64
      m.toUInt64 s.toUInt64 source S.inputs.toUInt64 blocks.blocks
    | return none
  let roots := ((← d.handle.sizes)[0]?.getD 0).toNat
  let result ← IO.ofExcept ((scalar.unpackWords roots bytes).mapError ("tree fold: " ++ ·))
  return some <| Array.ofFn fun k : Fin roots => result k

/-- The results of level zero of a device arena under a step, computed on the device by one launch
of `Step.source` per level from the deepest up, with the arrays `inputs` as the step's inputs
(`Step.runBlocks`). Returns `none` when a read failed on the device. Fails when the source does
not render or compile, or when the arena has other numbers of slots than the step. -/
@[no_expose] def runDevice [scalar : Kernel.Scalar α] (S : Step α m s) (d : DeviceArena α)
    (inputs : Array (Array α)) (native : S.arithmetic = scalar.arithmetic := by rfl) :
    IO (Option (Array α)) :=
  S.runBlocks d (Inputs.pack scalar S.inputs inputs) native

end Step

namespace Fold

variable {σ : Sig} {T : Fin σ.sorts → Type} [σ.Inductive α T] [Inhabited α]

/-- When the schedule of an arena succeeds, each root that decodes has the reference result of
its value, which is then a success. -/
theorem schedule_decodeAt (F : Fold σ α T) (read : Kernel.Reader α) {a : Arena α} {vs : Array α}
    (h : F.schedule read a.levels.toList = some vs) {fuel k : Nat} {s : Fin σ.sorts} {y : T s}
    (hy : a.decodeAt T fuel 0 k s = some y) :
    (vs.map .ok)[k]? = some (F.reference read s y) := by
  rw [F.schedule_eq read _ h]
  simpa [Step.results] using F.results_of_decodeAt read a hy

/-- The results of the roots of a device arena under a fold, with the arrays `inputs` as the
fold's inputs. They come from the device (`Step.runDevice`), in the arithmetic of the arena's
scalars, which `native` requires to be the fold's, or, when a read failed there, from
`Step.results` on the downloaded arena, which gives each failure as the error of its row. -/
@[no_expose] def run [scalar : Kernel.Scalar α] (F : Fold σ α T) (d : DeviceArena α)
    (inputs : Array (Array α)) (native : F.arithmetic = scalar.arithmetic := by rfl) :
    IO (Array (Except Kernel.Error α)) := do
  if let some vs ← F.runDevice d inputs native then
    return vs.map .ok
  let a ← d.download
  return F.results (Kernel.Reader.ofArrays inputs) a 0

end Fold

end TorchLean.Tree
