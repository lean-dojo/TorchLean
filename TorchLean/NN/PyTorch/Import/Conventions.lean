/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.PyTorch.Import.Names

/-!
# Conventions: each architecture once, each framework's names rendered from it

An `Architecture` lists the tensors of a TorchLean model's state in order, each as a `Param`: what
it is (`Kind`: a table, a linear or `Conv1D` weight, a bias, a LayerNorm's or RMSNorm's weight, a
tensor the architecture does not have, a buffer the model computes) and where the architecture's
module tree puts it (its path, `{i}` for the block index, under the base model or in a head). It
also lists, once, the names a file may hold that the state has no tensor for: the buffers the
module derives from its configuration (`derived`: causal masks, position ids, rotary inverse
frequencies) and the tied aliases (`tiedHead`, a tied output projection; `Param.aliases`, PyTorch's
other paths of a parameter; `Param.tied`, a weight that holds a table's values). A `Convention`
says how one framework names and lays out each kind: its last names (`weight`, `kernel`,
`embedding`, `scale`), the steps from its layout to TorchLean's (`kernel` is `[in, out]`,
transposed), the axis a packed projection is split along, and how it spells the base model's
prefix. `Convention.render` turns any architecture into the `NameMap` of any convention by these
rules, so a new architecture is one description and a new convention one rule. Every convention's
map ignores the derived buffers and the tied aliases on reading (`Convention.ignore`), so a file
that holds them reads under every convention, and no map writes a derived buffer.

The architectures, with the model's configuration (`Facts`: the number of blocks, the head width
of the rotary row order, whether the output projection is the token table):

- `gpt2`: `GPT2LMHeadModel` for `nn.CausalTransformer.indexed config (tieWordEmbeddings := true)`
  with `attentionInputBias := true`;
- `bert`: `BertForPreTraining` for `nn.bert config`;
- `llama`: `LlamaForCausalLM` (and every model with its names: Mistral, Qwen 2 without biases,
  SmolLM) for `nn.CausalTransformer.indexed config (tieWordEmbeddings := tied)` with RMSNorm, rotary
  positions, SwiGLU and grouped-query attention, no biases and no learned positions.

The conventions:

- `huggingFace`: `transformers`' `save_pretrained` names. A base model's tensor is read with or
  without the base prefix (`transformer.`, `bert.`, `model.`) and a LayerNorm's as `weight`/`bias`
  or the older `gamma`/`beta`, as `from_pretrained` reads them. Candle's `candle-transformers` and
  Burn's `burn-import` load these names (their model loaders were not run here).
- `flax`: the parameter paths of Hugging Face's Flax models joined with `.`, as
  `FlaxPreTrainedModel.save_pretrained` writes them: `embedding`, `scale` and `Dense` kernels
  `[in, out]`. `FlaxLlamaForCausalLM` does not tie its output projection (`transformers` 4.57.6), so
  a tied LLaMA writes the token table again, transposed, as `lm_head.kernel`.
- `mlx`: `mlx-lm`'s names after its `sanitize`, every base model under `model.`, `nn.Linear`
  weights `[out, in]`; `mlx-lm` has GPT-2 and LLaMA.

`render` gives, for every convention and family, the groups, slots, steps, kept and zero slots and
mirrors of the checkpoints' layouts, Hugging Face's prefix-free and `gamma`/`beta` names included,
and ignores, in every convention, the derived buffers and tied aliases of each architecture. The
maps are checked on values and against the frameworks (`TorchLeanTest.Interop.Safetensors`), not
proved.
-/

@[expose] public section

namespace TorchLean.Checkpoint.Safetensors.NameMap

/-- What a map needs of the model's configuration: the number of repeated blocks, the width of an
attention head (`Step.riffle`), and whether the output projection is the token table
(`tie_word_embeddings`). -/
structure Facts where
  /-- The number of repeated blocks (layers). -/
  blocks : Nat := 0
  /-- The width of an attention head. -/
  headWidth : Nat := 0
  /-- Whether the output projection is the token table. -/
  tiedEmbeddings : Bool := false
  deriving Repr, Inhabited

/-- What one tensor of a TorchLean state is, which decides how a convention names and lays it out.
-/
inductive Kind where
  /-- An embedding table `[rows, width]`. -/
  | table
  /-- An `nn.Linear` weight, `[out, in]` in TorchLean and PyTorch. -/
  | linear
  /-- A `Conv1D` weight of GPT-2, `[out, in]` in TorchLean and `[in, out]` in PyTorch. -/
  | conv1d
  /-- A bias. -/
  | bias
  /-- A LayerNorm's weight. -/
  | normScale
  /-- A LayerNorm's bias. -/
  | normShift
  /-- An RMSNorm's weight. -/
  | rmsScale
  /-- A tensor TorchLean's layer has and the architecture does not (a bias): zero, not stored. -/
  | zero
  /-- A buffer the model computes itself (the rotary tables): kept, not stored. -/
  | own
  deriving DecidableEq, Repr, Inhabited

/-- One tensor of a TorchLean model's state as an architecture's module tree has it. -/
structure Param where
  /-- What it is. -/
  kind : Kind
  /-- Its module path, `{i}` standing for the block index. -/
  path : String := ""
  /-- Whether the path is outside the base model (a head), so no convention prefixes it. -/
  head : Bool := false
  /-- Part `k` of `n` of a tensor that packs `n` projections along its output axis. -/
  part : Option (Nat × Nat) := none
  /-- Steps in TorchLean's layout after the convention's: a crop, the rotary row order. -/
  steps : List Step := []
  /-- The path of the table (under the base model) that holds the same values: read where the
  tensor itself is not stored, and read instead of it where the convention lays the two out
  differently, its own names then being tied aliases (`Convention.sources`). -/
  tied : Option String := none
  /-- Tied aliases: other paths that PyTorch's module gives the same parameter, read where the
  parameter's own path is not stored and ignored where it is. -/
  aliases : List String := []
  deriving Repr, Inhabited

/-- The tensors of a TorchLean model's state in order, as an architecture has them. -/
structure Architecture where
  /-- The module holding everything but the heads (Hugging Face's `base_model_prefix`). -/
  base : String
  /-- The parameters, in the order of the TorchLean state. -/
  params : List (Group Param)
  /-- The buffers the PyTorch module derives from its configuration (causal masks, position ids,
  rotary inverse frequencies), as paths under the base model, `{i}` standing for the block index. A
  file may hold them: every convention's map ignores them on reading, and none writes them. -/
  derived : List String := []
  /-- The output projection's path (in a head) and the table's (under the base model) when the model
  ties them, so that its state has no output projection. Its names are tied aliases of the table,
  which every convention's map ignores on reading. -/
  tiedHead : Option (String × String) := none
  /-- The conventions whose implementation of the architecture stores the tied output projection
  anyway: their maps write it again as a mirror of the table (`Slot.mirrors`). -/
  untiedIn : List String := []
  /-- Whether the model is a causal language model, which predicts each token from the ones before
  it (GPT-2 and LLaMA; not BERT). -/
  causal : Bool := false
  deriving Repr, Inhabited

/-- How a convention spells one kind of tensor. -/
structure Spelling where
  /-- The last names, the first one written. -/
  names : List String
  /-- The steps from the convention's layout to TorchLean's. -/
  steps : List Step := []
  /-- The axis of the convention's tensor that is TorchLean's first, the output axis a packed
  projection is split along. -/
  outAxis : Nat := 0
  deriving Repr, Inhabited

/-- A framework's naming and layout rule. -/
structure Convention where
  /-- Its name (`--convention`). -/
  name : String
  /-- An embedding table. -/
  table : Spelling
  /-- An `nn.Linear` weight. -/
  linear : Spelling
  /-- A `Conv1D` weight. -/
  conv1d : Spelling
  /-- A bias. -/
  bias : Spelling := { names := ["bias"] }
  /-- A LayerNorm's weight. -/
  normScale : Spelling
  /-- A LayerNorm's bias. -/
  normShift : Spelling := { names := ["bias"] }
  /-- An RMSNorm's weight. -/
  rmsScale : Spelling := { names := ["weight"] }
  /-- The base model's prefix for every architecture, or `none` for the architecture's own. -/
  base : Option String := none
  /-- Whether a base model's tensor is also read without the prefix. -/
  bare : Bool := false
  /-- Whether the framework holds causal language models only (`Architecture.causal`), as
  `mlx-lm` does. -/
  causalOnly : Bool := false
  /-- The metadata written with a state. -/
  metadata : List (String × String)
  deriving Repr, Inhabited

namespace Convention

/-- The spelling of a kind; none for a tensor no file stores. -/
def spelling (c : Convention) : Kind → Spelling
  | .table => c.table | .linear => c.linear | .conv1d => c.conv1d | .bias => c.bias
  | .normScale => c.normScale | .normShift => c.normShift | .rmsScale => c.rmsScale
  | .zero | .own => { names := [] }

/-- The prefixes of a path: none in a head, the base model's otherwise (and none, when the
convention also reads a base model's tensors without it). -/
def prefixes (c : Convention) (a : Architecture) (head : Bool) : List String :=
  if head then [""] else (c.base.getD a.base ++ ".") :: if c.bare then [""] else []

/-- The names of the tensor at `path` with the last names `leaves`: each last name under each
prefix. -/
def names (c : Convention) (a : Architecture) (head : Bool) (path : String)
    (leaves : List String) : List String :=
  leaves.flatMap fun leaf => (c.prefixes a head).map fun p => p ++ path ++ "." ++ leaf

/-- Where a parameter spelled `sp` is read from: the names of its slot, the spelling of the layout
they hold, and its tied aliases, the names of the same values it is not read from first, which
reading ignores. A parameter is read from its own names, then its aliases' (`Param.aliases`), then,
when it is tied to a table (`Param.tied`), the table's; where the convention lays the table out
differently, from the table's alone, and its own and its aliases' names are all tied aliases. -/
def sources (c : Convention) (a : Architecture) (p : Param) (sp : Spelling) :
    List String × Spelling × List String :=
  let own := c.names a p.head p.path sp.names
  let others := p.aliases.flatMap (c.names a p.head · sp.names)
  match p.tied with
  | none => (own ++ others, sp, others)
  | some t =>
    let table := c.names a false t c.table.names
    if sp.steps = c.table.steps then (own ++ others ++ table, sp, others)
    else (table, c.table, own ++ others)

/-- The slot of a parameter: its names (`sources`); the part of a packed tensor, the convention's
steps and the parameter's; and, for the table of an output projection that the convention stores
anyway, that projection as a mirror. -/
def slot (c : Convention) (a : Architecture) (p : Param) : Slot :=
  match p.kind with
  | .zero => { sources := [] }
  | .own => { sources := [], keep := true }
  | kind =>
    let (sources, sp, _) := c.sources a p (c.spelling kind)
    let chunk := match p.part with
      | some (k, n) => [Step.chunk sp.outAxis n k]
      | none => []
    let mirrors := match a.tiedHead with
      | some (h, t) =>
        if kind = .table ∧ p.path = t ∧ c.name ∈ a.untiedIn then
          (c.names a true h c.linear.names).take 1 |>.map fun n => (n, c.linear.steps)
        else []
      | none => []
    { sources, steps := chunk ++ sp.steps ++ p.steps, mirrors }

/-- The names reading ignores, in every convention: the buffers the module derives from its
configuration (`Architecture.derived`) under every prefix of the base model, and the tied aliases,
the tied output projection's names and those of each parameter (`sources`). -/
def ignore (c : Convention) (a : Architecture) : List String :=
  a.derived.flatMap (fun b => (c.prefixes a false).map (· ++ b)) ++
  (match a.tiedHead with
    | some (h, _) => c.names a true h c.linear.names
    | none => []) ++
  (a.params.flatMap Group.items).flatMap fun p => (c.sources a p (c.spelling p.kind)).2.2

/-- The map of an architecture in this convention. -/
def render (c : Convention) (a : Architecture) : NameMap where
  groups := a.params.map (Group.map (c.slot a))
  ignore := c.ignore a
  metadata := some c.metadata

end Convention

/-! ## The conventions -/

/-- Hugging Face `transformers`' names (`save_pretrained`, `from_pretrained`). -/
def huggingFace : Convention where
  name := "huggingface"
  table := { names := ["weight"] }
  linear := { names := ["weight"] }
  conv1d := { names := ["weight"], steps := [.transpose], outAxis := 1 }
  normScale := { names := ["weight", "gamma"] }
  normShift := { names := ["bias", "beta"] }
  bare := true
  metadata := [("format", "pt")]

/-- The parameter paths of Hugging Face's Flax models joined with `.`. -/
def flax : Convention where
  name := "flax"
  table := { names := ["embedding"] }
  linear := { names := ["kernel"], steps := [.transpose], outAxis := 1 }
  conv1d := { names := ["kernel"] }
  normScale := { names := ["scale"] }
  metadata := [("format", "flax")]

/-- `mlx-lm`'s names after its `sanitize`. -/
def mlx : Convention where
  name := "mlx"
  table := { names := ["weight"] }
  linear := { names := ["weight"] }
  conv1d := { names := ["weight"] }
  normScale := { names := ["weight"] }
  base := some "model"
  causalOnly := true
  metadata := [("format", "mlx")]

/-- Every convention. -/
def conventions : List Convention := [huggingFace, flax, mlx]

/-! ## The architectures -/

/-- A parameter of kind `kind` at `path`, in a head when `head`. -/
def param (kind : Kind) (path : String) (head : Bool := false) : Param := { kind, path, head }

/-- A layer's weight of kind `kind` and its bias. -/
def layer (kind : Kind) (path : String) (head : Bool := false) : List Param :=
  [param kind path head, param .bias path head]

/-- A LayerNorm's weight and bias. -/
def norm (path : String) (head : Bool := false) : List Param :=
  [param .normScale path head, param .normShift path head]

/-- The `n` parts of a packed projection of kind `kind`. -/
def packed (kind : Kind) (path : String) (n : Nat) : List Param :=
  (List.range n).map fun k => { kind, path, part := some (k, n) }

/-- `GPT2LMHeadModel`: the token and position tables, per block the two LayerNorms, the packed
`c_attn` projection split into query, key and value, `c_proj` and the two `Conv1D` layers of the
MLP, then `ln_f`. The output projection `lm_head` is the token table. Derived buffers: each block's
causal mask `attn.bias` and the constant `attn.masked_bias`. -/
def gpt2 (facts : Facts) : Architecture where
  base := "transformer"
  causal := true
  derived := ["h.{i}.attn.bias", "h.{i}.attn.masked_bias"]
  tiedHead := some ("lm_head", "wte")
  params := [
    .once [param .table "wte", { kind := .table, path := "wpe", steps := [.crop 0] }],
    .each facts.blocks (norm "h.{i}.ln_1" ++ packed .conv1d "h.{i}.attn.c_attn" 3 ++
      [param .conv1d "h.{i}.attn.c_proj"] ++ packed .bias "h.{i}.attn.c_attn" 3 ++
      [param .bias "h.{i}.attn.c_proj"] ++ norm "h.{i}.ln_2" ++ layer .conv1d "h.{i}.mlp.c_fc" ++
      layer .conv1d "h.{i}.mlp.c_proj"),
    .once (norm "ln_f")]

/-- `BertForPreTraining`: the word, token-type and position tables and their LayerNorm, per layer
the query, key, value and output projections with their biases, the attention's LayerNorm, the
two feed-forward layers and the output LayerNorm, then the MLM transform, the decoder (tied to the
word table) and its bias (aliased as `cls.predictions.decoder.bias`), the pooler and the
next-sentence classifier. Derived buffers: the embeddings' `position_ids` and `token_type_ids`. -/
def bert (facts : Facts) : Architecture where
  base := "bert"
  derived := ["embeddings.position_ids", "embeddings.token_type_ids"]
  params :=
    let l := "encoder.layer.{i}."
    let projections := ["attention.self.query", "attention.self.key", "attention.self.value",
      "attention.output.dense"].map (l ++ ·)
    [.once ([param .table "embeddings.word_embeddings",
        param .table "embeddings.token_type_embeddings",
        { kind := .table, path := "embeddings.position_embeddings", steps := [.crop 0] }] ++
        norm "embeddings.LayerNorm"),
      .each facts.blocks (projections.map (param .linear) ++ projections.map (param .bias) ++
        norm (l ++ "attention.output.LayerNorm") ++ layer .linear (l ++ "intermediate.dense") ++
        layer .linear (l ++ "output.dense") ++ norm (l ++ "output.LayerNorm")),
      .once (layer .linear "cls.predictions.transform.dense" true ++
        norm "cls.predictions.transform.LayerNorm" true ++
        [{ param .linear "cls.predictions.decoder" true with
            tied := some "embeddings.word_embeddings" },
          { param .bias "cls.predictions" true with aliases := ["cls.predictions.decoder"] }] ++
        layer .linear "pooler.dense" ++ layer .linear "cls.seq_relationship" true)]

/-- `LlamaForCausalLM`: the token table, per layer the RMSNorm before attention, the query, key,
value and output projections, the rotary tables (the model's own), the RMSNorm before the MLP, the
SwiGLU projections `gate_proj` (activated, TorchLean's first map), `up_proj` (the gate) and
`down_proj`, their biases absent (zeros), then the final norm and, unless the output projection is
the token table, `lm_head` and a zero bias. The query and key rows of each head are riffled from
Hugging Face's rotary layout to TorchLean's (`Step.riffle`). Derived buffers: the rotary inverse
frequencies `inv_freq`, of the model (`transformers` 4.57) or of each layer's attention (older
versions). -/
def llama (facts : Facts) : Architecture where
  base := "model"
  causal := true
  derived := ["rotary_emb.inv_freq", "layers.{i}.self_attn.rotary_emb.inv_freq"]
  tiedHead := if facts.tiedEmbeddings then some ("lm_head", "embed_tokens") else none
  untiedIn := ["flax"]
  params :=
    let l := "layers.{i}."
    let rotary (p : String) : Param :=
      { kind := .linear, path := l ++ p, steps := [.riffle 0 facts.headWidth 2] }
    [.once [param .table "embed_tokens"],
      .each facts.blocks [param .rmsScale (l ++ "input_layernorm"), rotary "self_attn.q_proj",
        rotary "self_attn.k_proj", param .linear (l ++ "self_attn.v_proj"),
        param .linear (l ++ "self_attn.o_proj"), param .own "", param .own "",
        param .rmsScale (l ++ "post_attention_layernorm"), param .linear (l ++ "mlp.gate_proj"),
        param .zero "", param .linear (l ++ "mlp.up_proj"), param .zero "",
        param .linear (l ++ "mlp.down_proj"), param .zero ""],
      .once ([param .rmsScale "norm"] ++
        if facts.tiedEmbeddings then [] else [param .linear "lm_head" true, param .zero ""])]

/-- Every architecture, by family name. -/
def architectures : List (String × (Facts → Architecture)) :=
  [("gpt2", gpt2), ("bert", bert), ("llama", llama)]

/-- The map of `architecture` in the convention `c`, or an error where the convention holds causal
language models only (`Convention.causalOnly`) and the architecture is not one. -/
def Convention.mapOf (c : Convention) (architecture : Architecture) : Except String NameMap := do
  if c.causalOnly && !architecture.causal then
    throw s!"name map: the convention {c.name} holds causal language models only"
  pure (c.render architecture)

/-- The map of the architecture `family` in the convention `convention`, for a model with the
facts `facts` (`Convention.mapOf`). -/
def lookup (convention family : String) (facts : Facts) : Except String NameMap := do
  let some c := conventions.find? (·.name == convention)
    | throw s!"name map: no convention {convention} ({conventions.map (·.name)})"
  let some a := architectures.lookup family
    | throw s!"name map: no architecture {family} ({architectures.map (·.1)})"
  c.mapOf (a facts)

end TorchLean.Checkpoint.Safetensors.NameMap
