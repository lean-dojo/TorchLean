/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Lean.Data.Json.Parser
public import TorchLean.NN.PyTorch.Import.Conventions
public import TorchLean.NN.Models.CausalTransformer.LanguageModel
public import TorchLean.NN.Models.BERT
public import TorchLean.NN.Module

/-!
# Hugging Face weights in TorchLean models

`torchlean safetensors MODEL DIR --tokens 464,3290,318` reads a Hugging Face model directory (its
`config.json` and `model.safetensors`, or `--weights FILE`) into the TorchLean model of the same
architecture through a name map (`--convention huggingface`, the default, `flax` or `mlx`),
evaluates it on the tokens, and writes the logits as a safetensors file (`--out`, default
`logits.safetensors`): for `gpt2` and `llama` the tensor `logits` of shape `[tokens, vocabulary]`,
for `bert` the masked-LM logits `mlm` and the next-sentence logits `nsp`. `--segments 0,0,1` gives
BERT's token types (all `0` by default). `--save FILE` writes the state it read back through the
same map over the file it was read from (`NameMap.write`), so each tensor it writes is that file's
whole, the rows of a position table beyond the model's taken from the file, in the file's order and
with its metadata (derived buffers such as causal masks are not written), or through the map of
`--save-convention` (with no file of that convention to take such rows from, it writes the model's
rows only). Over the file, a tensor the save starts from the file's tensor of that name (one of a
shape the map reads the model's from) is saved in that file tensor's dtype when it holds the
state's elements exactly, so an unchanged state saves the tensors it writes bit for bit; every
other tensor is saved in the state's dtype (`F32` at `binary32`, `F64` at `binary64`), a position
table the file holds fewer rows of than the model included. `--save-dtype` names one dtype for
every tensor, to which the elements are converted exactly. An element no dtype holds exactly is an
error that names it.
`--device cuda` runs on the GPU, and `--precision binary64` evaluates in `Float` instead of
`Float32`.

`torchlean safetensors inspect FILE` prints a file as JSON (each tensor's dtype, shape and bytes in
hexadecimal, or with `--hash` their 64-bit FNV-1a hash, and the metadata), and
`torchlean safetensors copy IN OUT` reads `IN` and writes its canonical encoding to `OUT`.

- `gpt2`: `nn.CausalTransformer.indexed` with GPT-2's sizes (`n_embd`, `n_head`, `n_layer`,
  `vocab_size`, `n_inner`), biased query, key and value projections and the token table as the
  output projection (`tieWordEmbeddings`). GPT-2's `gelu_new` is TorchLean's tanh GELU and its
  LayerNorm epsilon `1e-5` TorchLean's.
- `bert`: `nn.bert` with BERT's sizes and `layer_norm_eps`. TorchLean's BERT has the tanh GELU; a
  configuration with `hidden_act` `gelu` (the exact GELU, which TorchLean's BERT, written for every
  scalar, does not compute) is refused unless `--approximate` is given, which runs the tanh GELU
  on those weights.
- `llama`: `nn.CausalTransformer.indexed` with LLaMA's sizes (`hidden_size`,
  `num_attention_heads`, `num_key_value_heads`, `head_dim`, `intermediate_size`,
  `num_hidden_layers`, `vocab_size`), RMSNorm with `rms_norm_eps`, rotary positions at `rope_theta`,
  SwiGLU and no biases, the token table as the output projection when `tie_word_embeddings`. A
  configuration with `rope_scaling`, attention or MLP biases or an activation other than `silu` is
  refused: TorchLean's causal Transformer has none of them.

The configuration is read here, in the example; the library's part is the name map
(`Checkpoint.Safetensors.NameMap`) and the format.
-/

@[expose] public section

namespace TorchLeanExamples.Interop.Safetensors

open Lean
open TorchLean
open TorchLean.Checkpoint.Safetensors

/-- The options of a run. -/
structure Options where
  /-- `gpt2`, `bert` or `llama`. -/
  family : String
  /-- The model directory. -/
  dir : System.FilePath
  /-- The weights file, by default `dir/model.safetensors`. -/
  weights? : Option System.FilePath := none
  /-- The convention (`NameMap.conventions`: `huggingface`, `flax` or `mlx`). -/
  convention : String := "huggingface"
  /-- The token ids. -/
  tokens : Array Nat := #[]
  /-- BERT's token types. -/
  segments? : Option (Array Nat) := none
  /-- Where the logits go. -/
  out : System.FilePath := "logits.safetensors"
  /-- Where the state read goes, written back through the map. -/
  save? : Option System.FilePath := none
  /-- The dtype every saved tensor is converted to exactly; `none`: a tensor the save starts from
  the file's tensor of that name in that tensor's dtype when it holds it exactly, and every tensor
  in the state's dtype otherwise. -/
  saveDtype? : Option DType := none
  /-- The convention the state is saved in, by default the one it was read in. -/
  saveConvention? : Option String := none
  /-- The device. -/
  device : Backend.Device := .cpu
  /-- `binary32` (`Float32`) or `binary64` (`Float`). -/
  precision : String := "binary32"
  /-- Run TorchLean's architecture on a configuration it does not have. -/
  approximate : Bool := false

/-- Comma-separated natural numbers. -/
def parseNats (text : String) : Except String (Array Nat) :=
  (text.splitOn ",").toArray.mapM fun part =>
    match part.trimAscii.toString.toNat? with
    | some n => .ok n
    | none => .error s!"safetensors: {part} is not a natural number"

/-- Parse the command line. -/
def parse : List String → Options → Except String Options
  | [], o => .ok o
  | "--weights" :: v :: rest, o => parse rest { o with weights? := some v }
  | "--convention" :: v :: rest, o => parse rest { o with convention := v }
  | "--tokens" :: v :: rest, o => do parse rest { o with tokens := ← parseNats v }
  | "--segments" :: v :: rest, o => do parse rest { o with segments? := some (← parseNats v) }
  | "--out" :: v :: rest, o => parse rest { o with out := v }
  | "--save" :: v :: rest, o => parse rest { o with save? := some v }
  | "--save-dtype" :: v :: rest, o =>
    match DType.ofName? v with
    | some d => parse rest { o with saveDtype? := some d }
    | none => .error s!"safetensors: unknown dtype {v}"
  | "--save-convention" :: v :: rest, o => parse rest { o with saveConvention? := some v }
  | "--device" :: v :: rest, o => do parse rest { o with device := ← Backend.Device.parse v }
  | "--precision" :: v :: rest, o => parse rest { o with precision := v }
  | "--approximate" :: rest, o => parse rest { o with approximate := true }
  | arg :: _, _ => .error s!"safetensors: unknown argument {arg}"

/-- A natural number of the configuration. -/
def natField (config : Json) (key : String) : Except String Nat :=
  (config.getObjValAs? Nat key).mapError fun e => s!"config.json: {key}: {e}"

/-- A number of the configuration as an exact rational, or `default` when it is absent or `null`. -/
def ratField (config : Json) (key : String) (default : Rat) : Except String Rat :=
  match config.getObjVal? key with
  | .ok (.num n) => .ok (mkRat n.mantissa (10 ^ n.exponent))
  | .ok .null | .error _ => .ok default
  | .ok other => .error s!"config.json: {key}: {other.compress} is not a number"

/-- TorchLean's GPT-2 for a Hugging Face `GPT2Config` with tied word embeddings, its default, over
`length` tokens. -/
def gpt2Config (config : Json) (length : Nat) (approximate : Bool) :
    Except String nn.CausalTransformer.Config := do
  let width ← natField config "n_embd"
  let heads ← natField config "n_head"
  let inner := (natField config "n_inner").toOption.getD (4 * width)
  let act := (config.getObjValAs? String "activation_function").toOption.getD "gelu_new"
  unless approximate || (act == "gelu_new" || act == "gelu_pytorch_tanh") do
    throw s!"gpt2: activation {act} is not TorchLean's tanh GELU (--approximate runs it anyway)"
  unless (config.getObjValAs? Bool "tie_word_embeddings").toOption.getD true do
    throw "gpt2: tie_word_embeddings is false, but the gpt2 map reads the output projection from \
      the token table and ignores lm_head.weight"
  pure { sequenceLength := length, vocabularySize := ← natField config "vocab_size",
         headCount := heads, headWidth := width / heads, feedForwardWidth := inner,
         layerCount := ← natField config "n_layer", attentionInputBias := true,
         normEpsilon := ← ratField config "layer_norm_epsilon" normalizationEpsilon }

/-- TorchLean's causal Transformer for a Hugging Face `LlamaConfig`, over `length` tokens, and
whether its output projection is the token table. -/
def llamaConfig (config : Json) (length : Nat) :
    Except String (nn.CausalTransformer.Config × Bool) := do
  let width ← natField config "hidden_size"
  let heads ← natField config "num_attention_heads"
  let keyValueHeads := (natField config "num_key_value_heads").toOption.getD heads
  let headWidth := (natField config "head_dim").toOption.getD (width / heads)
  unless heads * headWidth = width do
    throw s!"llama: {heads} heads of width {headWidth} are not the hidden size {width}"
  let act := (config.getObjValAs? String "hidden_act").toOption.getD "silu"
  unless act == "silu" do throw s!"llama: activation {act} is not SiLU"
  for key in ["rope_scaling"] do
    unless (config.getObjVal? key).toOption.getD .null == .null do
      throw s!"llama: {key} is not supported: TorchLean's rotary positions have no scaling"
  for key in ["attention_bias", "mlp_bias"] do
    if (config.getObjValAs? Bool key).toOption.getD false then
      throw s!"llama: {key} is not supported: TorchLean's LLaMA layout has no such biases"
  let tied := (config.getObjValAs? Bool "tie_word_embeddings").toOption.getD false
  pure ({ sequenceLength := length, vocabularySize := ← natField config "vocab_size",
          headCount := heads, headWidth, feedForwardWidth := ← natField config "intermediate_size",
          layerCount := ← natField config "num_hidden_layers", activation := .silu,
          attentionOutputBias := false, learnedPositions := false,
          rope? := some { base := ← ratField config "rope_theta" 10000 },
          keyValueHeadCount? := some keyValueHeads, rmsNorm := true, gatedFeedForward := true,
          normEpsilon := ← ratField config "rms_norm_eps" 1e-6 }, tied)

/-- TorchLean's BERT for a Hugging Face `BertConfig`, over `length` tokens. -/
def bertConfig (config : Json) (length : Nat) (approximate : Bool) :
    Except String nn.BERT.Config := do
  let width ← natField config "hidden_size"
  let heads ← natField config "num_attention_heads"
  let act := (config.getObjValAs? String "hidden_act").toOption.getD "gelu"
  unless approximate || (act == "gelu_new" || act == "gelu_pytorch_tanh") do
    throw s!"bert: activation {act} is not TorchLean's tanh GELU (--approximate runs it anyway)"
  pure { sequenceLength := length, vocabularySize := ← natField config "vocab_size",
         normEpsilon := ← ratField config "layer_norm_eps" 1e-12,
         segmentCount := (natField config "type_vocab_size").toOption.getD 2,
         headCount := heads, headWidth := width / heads,
         feedForwardWidth := ← natField config "intermediate_size",
         layerCount := ← natField config "num_hidden_layers" }

/-- The token ids as a tensor of `Fin vocabulary`, each checked to be below it. -/
def tokenTensor (vocabulary : Nat) (shape : Shape) (ids : Array Nat) :
    Except String (Tensor (Fin vocabulary) shape) := do
  unless ids.size = shape.size do
    throw s!"safetensors: {ids.size} tokens for a model of {shape.size}"
  if h : 0 < vocabulary then
    for id in ids do
      unless id < vocabulary do throw s!"safetensors: token {id} is not below {vocabulary}"
    pure (Tensor.ofFlatFn fun i => ⟨(ids[i.val]?.getD 0) % vocabulary, Nat.mod_lt _ h⟩)
  else throw "safetensors: empty vocabulary"

/-- The one-hot rows of `segments`, `count` segment kinds, in `α`. -/
def segmentTensor {α : Type} [Storage α] [Context α] (count length : Nat) (segments : Array Nat) :
    Except String (Tensor α [length, count]) := do
  unless segments.size = length do
    throw s!"safetensors: {segments.size} segments for {length} tokens"
  for s in segments do
    unless s < count do throw s!"safetensors: segment {s} is not below {count}"
  pure (Tensor.ofFlatFn fun i =>
    if segments[i.val / count]? = some (i.val % count) then (1 : α) else 0)

section Run

variable (α : Type) [Storage α] [Context α] [FromFloat α] [TensorTransfer α]
  [Checkpoint.Encoding α]

/-- Write `tensors` as a safetensors file, each as the entry of its name. -/
def writeTensors (path : System.FilePath) (tensors : List (String × Σ s : Shape, Tensor α s)) :
    IO Unit := do
  let entries ← IO.ofExcept (tensors.mapM fun (name, ⟨_, t⟩) => entryOf name t)
  if let some parent := path.parent then IO.FS.createDirAll parent
  write path { entries }

/-- Save the state read, through the map, when asked: over the file it was read from (its tensors
whole, each the save starts from the file's in that file tensor's dtype when it holds the elements
exactly, unless `--save-dtype` names one), or through the map of another convention with no file
to start from. -/
def saveState (o : Options) (m : NameMap) (facts : NameMap.Facts) (file : File)
    {shapes : List Shape} (state : TensorPack α shapes) : IO Unit := do
  if let some path := o.save? then
    if let some parent := path.parent then IO.FS.createDirAll parent
    match o.saveConvention? with
    | some name =>
      let m ← IO.ofExcept (NameMap.lookup name o.family facts)
      m.save state path o.saveDtype?
    | none => m.save state path o.saveDtype? (base := file)
    IO.println s!"  saved the state through the map to {path}"

/-- Run a causal language model of the configuration `cfg` (GPT-2's or LLaMA's), its output
projection the token table when `tied`. -/
def runCausal (o : Options) (cfg : nn.CausalTransformer.Config) (tied : Bool) (file : File)
    (m : NameMap) (facts : NameMap.Facts) : IO Unit := do
  let model := nn.build 0 (nn.CausalTransformer.indexed cfg (tieWordEmbeddings := tied))
  let initial : TensorPack α model.stateShapes :=
    model.initState.map fun t => Tensor.map (ofFloat (α := α)) t
  let state : TensorPack α model.stateShapes ←
    IO.ofExcept (m.read model.stateShapes file (initial := some initial))
  saveState α o m facts file state
  let module ← nn.Module.create model { backend := .maintained o.device } α
    (initialState? := some state)
  let tokens ← IO.ofExcept (tokenTensor cfg.vocabularySize (cfg.tokenShape []) o.tokens)
  let logits ← module.run .nil (.cons tokens .nil) (mode := some .eval)
  writeTensors α o.out [("logits", ⟨_, logits⟩)]
  IO.println s!"  {o.family}: {cfg.layerCount} blocks of width {cfg.modelWidth}, \
    {o.tokens.size} tokens, logits {cfg.vocabularyShape []} written to {o.out}"

/-- Run the BERT family of the configuration `cfg`. -/
def runBERT (o : Options) (cfg : nn.BERT.Config) (file : File) (m : NameMap)
    (facts : NameMap.Facts) : IO Unit := do
  let bert := nn.build 0 (nn.bert cfg [])
  let state : TensorPack α bert.stateShapes ← IO.ofExcept (m.read bert.stateShapes file)
  saveState α o m facts file state
  let runtime : Session.Config := { backend := .maintained o.device }
  let mlm ← nn.Module.create (bert.mlm .ids) runtime α (initialState? := some state)
  let nsp ← nn.Module.create (bert.nsp .ids) runtime α (initialState? := some state)
  let tokens ← IO.ofExcept (tokenTensor cfg.vocabularySize (cfg.tokenShape []) o.tokens)
  let segments : Tensor α (cfg.segmentShape []) ← IO.ofExcept
    (segmentTensor cfg.segmentCount cfg.sequenceLength
      (o.segments?.getD (Array.replicate o.tokens.size 0)))
  let mlmLogits ← mlm.run (.cons segments .nil) (.cons tokens .nil) (mode := some .eval)
  let nspLogits ← nsp.run (.cons segments .nil) (.cons tokens .nil) (mode := some .eval)
  writeTensors α o.out [("mlm", ⟨_, mlmLogits⟩), ("nsp", ⟨_, nspLogits⟩)]
  IO.println s!"  bert: {cfg.layerCount} layers of width {cfg.modelWidth}, {o.tokens.size} \
    tokens, MLM logits {cfg.vocabularyShape []} and NSP logits written to {o.out}"

end Run

/-- Read the model directory and run the family in the precision asked for, through the map of
its architecture in the convention asked for (`NameMap.lookup`). -/
def run (o : Options) : IO Unit := do
  let config ← IO.ofExcept (Json.parse (← IO.FS.readFile (o.dir / "config.json")))
  let file ← read (o.weights?.getD (o.dir / "model.safetensors"))
  let lookup (facts : NameMap.Facts) := IO.ofExcept (NameMap.lookup o.convention o.family facts)
  let wrongPrecision := IO.userError s!"safetensors: no precision {o.precision} \
    (binary32|binary64)"
  if o.family == "bert" then
    let cfg ← IO.ofExcept (bertConfig config o.tokens.size o.approximate)
    let facts : NameMap.Facts := { blocks := cfg.layerCount }
    let m ← lookup facts
    match o.precision with
    | "binary32" => runBERT Float32 o cfg file m facts
    | "binary64" => runBERT Float o cfg file m facts
    | _ => throw wrongPrecision
  else
    let (c, tied) ← IO.ofExcept <| match o.family with
      | "gpt2" => (gpt2Config config o.tokens.size o.approximate).map (·, true)
      | "llama" => llamaConfig config o.tokens.size
      | family => .error s!"safetensors: no model {family} (gpt2|bert|llama)"
    let facts : NameMap.Facts :=
      { blocks := c.layerCount, headWidth := c.headWidth, tiedEmbeddings := tied }
    let m ← lookup facts
    match o.precision with
    | "binary32" => runCausal Float32 o c tied file m facts
    | "binary64" => runCausal Float o c tied file m facts
    | _ => throw wrongPrecision

/-- The 64-bit FNV-1a hash of some bytes. -/
def fnv1a (bytes : ByteArray) : UInt64 :=
  bytes.foldl (fun h b => (h ^^^ b.toUInt64) * 0x100000001b3) 0xcbf29ce484222325

/-- The bytes in lowercase hexadecimal. -/
def hex (bytes : ByteArray) : String :=
  bytes.foldl (fun out b =>
    out.push (Nat.digitChar (b.toNat / 16)) |>.push (Nat.digitChar (b.toNat % 16))) ""

/-- A file as JSON: each tensor's dtype, shape and bytes (or their hash), and the metadata. -/
def inspectJson (f : File) (hash : Bool) : Json :=
  Json.mkObj <|
    [("__metadata__", match f.metadata with
      | some m => Json.mkObj (m.map fun (k, v) => (k, Json.str v))
      | none => Json.null)] ++
    f.entries.map fun e => (e.name, Json.mkObj
      [("dtype", Json.str e.dtype.name), ("shape", toJson e.shape),
        if hash then ("fnv1a", Json.str (toString (fnv1a e.data)))
        else ("hex", Json.str (hex e.data))])

/-- `torchlean safetensors MODEL DIR [options]`, `inspect FILE [--hash]` or `copy IN OUT`. -/
def main (args : List String) : IO Unit := do
  match args with
  | ["inspect", path] => IO.println (inspectJson (← read path) false).compress
  | ["inspect", path, "--hash"] => IO.println (inspectJson (← read path) true).compress
  | ["copy", input, output] =>
    let bytes ← IO.FS.readBinFile input
    let f ← IO.ofExcept ((decode bytes).mapError fun e => s!"{input}: {e}")
    write output f
    IO.println s!"  {f.entries.length} tensors; the canonical encoding is \
      {if encode f == bytes then "the same file" else "another file"}"
  | family :: dir :: rest =>
    run (← IO.ofExcept (parse rest { family, dir }))
  | _ => throw <| IO.userError "usage: torchlean safetensors gpt2|bert|llama DIR --tokens IDS \
      [--segments IDS] [--weights FILE] [--convention huggingface|flax|mlx] [--out FILE] \
      [--save FILE] [--save-dtype DTYPE] [--save-convention NAME] [--device cpu|cuda] \
      [--precision binary32|binary64] [--approximate]"

end TorchLeanExamples.Interop.Safetensors
