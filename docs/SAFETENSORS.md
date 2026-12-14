# Safetensors

TorchLean reads and writes [safetensors](https://github.com/huggingface/safetensors) files
entirely in Lean. To load weights from another framework, we provide a map from the parameter
names in the checkpoint to the names in our model.

| Module | What it holds |
| --- | --- |
| `TorchLean/Tensor/List/Nodup.lean` | `nodupB`, `List.Nodup` decided in linear time with a hash set; `nodupKeys`, a check of distinct entries that the kernel evaluates |
| `TorchLean/NN/Checkpoint/Safetensors/Json.lean` | JSON readers specified on lists, run on byte arrays (`Reader.agrees`), their round trips; any JSON value with `serde_json`'s number range and nesting limit |
| `TorchLean/NN/Checkpoint/Safetensors/Header.lean` | The JSON of a header: reader, writer into a byte array, round trip |
| `TorchLean/NN/Checkpoint/Safetensors.lean` | Dtypes, files, the validator, `encode`/`decode`, their theorems, exact float conversions, `read`/`write` |
| `TorchLean/NN/PyTorch/Import/Safetensors.lean` | Model states (`PyTorch.StateEntry` signatures, `TensorPack`s) as files |
| `TorchLean/NN/PyTorch/Import/Names.lean` | Name maps, layout steps, their round trip for plain maps (no step, mirror or zero slot, no name written twice) |
| `TorchLean/NN/PyTorch/Import/Conventions.lean` | Each architecture described once, each convention's naming rule |
| `TorchLeanExamples/Interop/Safetensors.lean` | `torchlean safetensors`: Hugging Face GPT-2, BERT and LLaMA in TorchLean, `inspect`, `copy` |
| `TorchLeanTest/Interop/Safetensors.lean` | Malformed files, conversions, maps, and the checks against Python |

## The format

A file is an unsigned 64-bit little-endian header length `n`, `n` bytes of JSON, then the tensors'
bytes. The JSON is one object: each tensor's name maps to `{"dtype": ..., "shape": [...],
"data_offsets": [begin, end]}`, offsets counted from the end of the header, and the optional
`__metadata__` maps strings to strings. A tensor's bytes are its elements in row-major order, each
little-endian; the 4- and 6-bit floats are packed.

`Checkpoint.Safetensors.File` is the optional metadata and the tensors (`Entry`: name, `DType`,
shape, bytes) in the order of their data. `DType` has the 22 dtypes of `safetensors` 0.8.0, with
their names and bit widths.

`encode` writes the header compactly: the metadata first, then the tensors in order, each with its
keys in the order `dtype`, `shape`, `data_offsets`. It escapes `"` and `\` with a backslash and a
control character as `\u00XX` with lowercase digits, as `serde_json` writes them. It pads the header
with spaces to a multiple of 8 bytes, as the Rust crate pads it. A file whose tensors are in the
crate's order (dtype, then name) and whose metadata has at most one key is the crate's own output
byte for byte (the permanent test checks this on a PyTorch-written file of every dtype).

`decode` reads every file that the format and the Rust reader (`read_metadata` and
`Metadata::validate` of `safetensors` 0.8.0, which parses the header with `serde_json` into its
`HashMetadata`) accept, except what the format forbids, and checks what the crate checks:

- at least 8 bytes, a header length of at most 100,000,000 bytes and inside the file, and a header
  that starts with `{` ("The header data MUST begin with a `{` character");
- a header that is a JSON object with whitespace anywhere between tokens, any key order, every JSON
  string escape (`\uXXXX` with surrogate pairs, a lone surrogate refused), raw UTF-8 and nothing
  after it but whitespace;
- `__metadata__` an object of strings or `null` (the crate's `Option`);
- every other member a tensor: an object with the keys `dtype` (a dtype name, or `serde`'s one-key
  form `{"F32":null}`), `shape` (natural numbers) and `data_offsets` (two natural numbers), in any
  order, any other key's value ignored, or the array `[dtype, shape, data_offsets]`, `serde`'s
  sequence form of the crate's `TensorInfo`;
- an ignored value is any JSON value: strings, `true`, `false`, `null`, arrays and objects nested at
  most as deep as `serde_json`'s recursion limit allows (the header and a tensor's entry are 2 of
  its 127 levels), and numbers in `serde_json`'s range as its default parser decides it
  (`Json.numberInRange`: a 64-bit significand, extra integer digits counted as powers of ten, the
  binary64 significand times the binary64 `10 ^ e`, so `1.7976931348623158e308` is out of range
  there as in the crate);
- sorted by their offsets, the tensors start at 0, each starts where the one before stops, and the
  last stops at the end of the file: no overlap, gap, reversed pair, offset past the end or trailing
  byte;
- each byte range holds exactly the shape's elements (`8 * (end - begin) = numel * bits`), and no
  number, running product of dimensions or bit count overflows 64 bits;
- no key appears twice in any object of the header ("Duplicate keys are disallowed").

`decode` runs in time linear in the header's bytes and `n log n` in the number of tensors: the
header is parsed from the file's bytes as a `ByteArray` with positions (no list of bytes is
built), names and keys are checked distinct with a hash set (`TorchLean.List.nodupB`), and the
tensors are sorted once by their offsets. `encode` writes the header into a byte array and the
file into one array of its size.

### Every difference from the Rust reader

TorchLean refuses exactly these files that the Rust reader accepts, each forbidden by the format;
it accepts nothing the Rust reader refuses. The permanent test checks both on 586 edge headers
against the installed `safetensors` (0.8.0), 542 of them numbers at the edge of `serde_json`'s
range:

| File | Rust reader | TorchLean | The format |
| --- | --- | --- | --- |
| whitespace before the opening `{` | accepts (`serde_json` skips it) | refuses | "MUST begin with a `{`" |
| a tensor name twice | the last one wins, then the layout is checked | refuses | duplicate keys disallowed |
| a metadata key twice | the last one wins | refuses | duplicate keys disallowed |
| a key twice in a tensor's entry that `TensorInfo` does not know, or in an object inside an ignored value | accepts | refuses | duplicate keys disallowed |

Two keys `TensorInfo` knows (`dtype` twice) and `__metadata__` twice are refused by both.

## What is proved

For every file and every list of tensors (`TorchLean/NN/Checkpoint/Safetensors.lean`):

- `decode_encode (f : File) (hf : f.Valid) (hfits : f.Fits) : decode (encode f) = .ok f`.
  `File.Valid` is what the format requires of the content: distinct names other than
  `__metadata__`, distinct metadata keys, each tensor's bytes of its shape and dtype with 64-bit
  dimensions and sizes. `File.Fits` says the canonical header is at most 100,000,000 bytes. Both
  are decidable, and `encodeChecked` checks them (`decode_encodeChecked`).
- `valid_of_decode : decode b = .ok f → f.Valid`: everything `decode` returns is valid, so
  `decode_encode_decode` gives `decode (encode f) = .ok f` for every file read whose canonical
  header fits.
- `encode_decode : Canonical b → ∃ f, decode b = .ok f ∧ encode f = b`, with
  `Canonical b := ∃ f, f.Valid ∧ f.Fits ∧ encode f = b`: on the files `encode` writes, `encode`
  inverts `decode`. A file written another way (key order, whitespace, escapes, padding) is not
  canonical, and `encode (decode b)` is its canonical form, not `b`. That is the strongest true
  statement for arbitrary files.
- `encode_injective` on valid files whose header fits.
- `convertWord_same : convertWord src dst w = some w' → w' < 2 ^ dst.bits ∧ ∃ v v', src.value? w
  = some v ∧ dst.value? w' = some v' ∧ v'.Same v`: a converted element is a word of the
  destination with the value of the element it came from, for every pair of dtypes; the values are
  FloatLib's exact values of float words (`KernelPath.exactValue`) and the integers of integer and
  Boolean words (`DType.value?`).
- `Entry.valid_convert : e.convert dst = .ok e' → e.Valid ∧ e'.Valid ∧ e'.name = e.name ∧
  e'.shape = e.shape ∧ e'.dtype = dst`: the exact conversion between dtypes accepts only a valid
  tensor (bytes of its shape and dtype) and returns a valid one.

The JSON layer (`Json.lean`, `Header.lean`) is proved once per way of combining readers: `Reads put
r` says that the reader `r` inverts the writer `put` in front of any remainder that does not start
with a digit, proved for numbers (`reads_nat`), strings with every byte (`reads_string`), `null`
(`reads_null`), arrays and objects of any items (`reads_seq`, `reads_member`), and so for fields,
values and headers (`reads_field`, `reads_value`, `reads_header`, `readList_bytes`). Every reader
is specified on a list of bytes and runs on a `ByteArray`; `Reader.agrees` proves for every array
and position that the array reader returns what the list reader returns on the bytes from that
position, proved once per primitive and once per combinator (`map`, `filterMap`, `orElse`,
`andThen`, `dispatch`, `seq`, `member`), so `read_eq : read b = readList b.data.toList` holds and
`read_bytes` is the round trip of the reader `decode` runs. `write_toList` proves the byte-array
writer writes `bytes`. Not proved: that the number range is `serde_json`'s; it is checked against
the crate on the 542 numbers.

For model states (`TorchLean/NN/PyTorch/Import/Safetensors.lean`):

- `toState_fromState : (∀ entry ∈ signature, entry.Exact) → fromState signature s m = .ok f →
  toState signature f = .ok s`, for every signature whose words decode to the scalars they encode
  (every `Kernel.Scalar`, integer and Boolean encoding), and every state of it; `toState` looks the
  tensors up in a hash map (`File.index`) and checks the file's names with a hash set, so it is
  linear in the number of tensors;
- `nodup_of_toState : toState signature f = .ok s → f.names.Nodup` (and `nodup_of_stateOf`): a file
  built in Lean with a name twice, which `decode` never returns, is refused rather than read with
  the later tensor;
- `Checkpoint.tensorOfBytes_tensorBytes`, the round trip of the word layout that safetensors and
  TorchLean's own checkpoints share.

For name maps (`TorchLean/NN/PyTorch/Import/Names.lean`), every map that is `NameMap.Plain`
(decidable): no slot has a step or a mirror, every slot has a name or is kept (no zero slot, a
tensor the convention does not store), and no name is written twice, whatever its groups, their
counts and its kept slots, written with no file to write over and no dtype asked for (`m.write es`,
`m.file s`):

- `NameMap.write_plain : m.Plain → m.slots.length = es.length → m.write es = .ok { metadata :=
  m.metadata, entries := NameMap.written m.slots es }`: each tensor the model does not keep, of
  every dtype (the packed `F4` and `F6` included), under its slot's first name;
- `NameMap.entries_write`: reading that file back (`m.entries f (es.map (·.shape)) dtype (initial
  := es)`) gives the tensors written, dtype, shape and bytes in state order
  (`List.Forall₂ Entry.Renames es es'`);
- `NameMap.read_file : m.Plain → dtypeFor α = .ok d → (∀ x : α, decode (encode x) = .ok x) →
  m.file s = .ok f → m.read shapes f (initial := some s) = .ok s`, for a model state of every
  scalar type with a safetensors dtype whose words decode to the scalars they encode;
- the identity map `NameMap.pytorch names` of distinct names is plain (`pytorch_plain`), so
  `entries_write_pytorch` and `read_file_pytorch` (no initial state needed) are its instances. For
  a list of names written out, `NameMap.pytorch_plain (by decide +kernel)` proves the names
  distinct: the kernel compares every pair, which took 17 s at 128 names and 59 s at 256 (Lean
  4.36), while plain `decide` stops at the elaborator's recursion limit near 128 names.
  `NameMap.pytorch_plain (List.nodup_of_nodupKeys List.stringKey (by decide +kernel))` proves the
  same without comparing pairs: `stringKey` turns each name into a number once, and the kernel
  sorts the numbers by merging and checks that they increase (`TorchLean.List.nodupKeys`,
  `O(n log n)` comparisons), which takes 7.4 s at 256 names and 23 s at 1,024.
  `nodup_of_nodupKeys` takes any key, so the same proof works for any written list whose entries
  have distinct numbers, and for an injective key such as `stringKey` (`stringKey_injective`) every
  list without repeats passes the check (`nodupKeys_of_nodup`).

and for every map, `NameMap.nodup_of_entries` and `nodup_of_read`: a file it reads holds no name
twice.

`#print axioms` of each of these shows `propext`, `Classical.choice` and `Quot.sound` at most.

Not proved:

- maps with steps, mirrors, zero slots or two slots of one file tensor. That is every convention's
  map of `Conventions.lean` with at least one block, since each has steps. At 0 blocks the Hugging
  Face and MLX maps of a tied LLaMA are plain.
- writes over a file and in a dtype asked for, which are checked on values and models (below).
- that an element converts whenever the destination holds its value, which is checked from every
  word of the dtypes of 8 and 16 bits to every dtype of whole bytes (below).
- the file system.

## Model states

`dtypeOf α` names the safetensors dtype of a TorchLean scalar by its checkpoint encoding's format
tag: `F64` (`Float`, binary64), `F32` (`Float32`, binary32), `F16` and `BF16` (native and
configured), `F8_E5M2`, `F8_E4M3`, `F8_E4M3FNUZ`, `F8_E5M2FNUZ` (configured binary formats of
those layouts), `BOOL`, `I8`–`I64` and `U8`–`U64` (`Checkpoint.Encoding.integer`), and `C64`
(complex binary32). The packed `F4`, `F6_E2M3`, `F6_E3M2` and the exponent-only `F8_E8M0` have no
TorchLean scalar here; such tensors are read and written as bytes (`File`) but not into a typed
state.

`fromState signature s` writes a state of a `PyTorch.StateEntry` signature, `toState signature f`
reads one, by name, with the messages of PyTorch's `load_state_dict` for missing and unexpected
keys, dtype and size mismatches, and refuses a file that holds a name twice. `save` and `load` do
the same on disk; a `TensorPack` named by a list of distinct names goes through the identity map
`NameMap.pytorch names` (`read_file_pytorch`).

Reading a tensor of another dtype than the model's converts it exactly or fails (`convertWord`,
`Entry.convert`), between every two dtypes of whole bytes: an element is read as its value
(`DType.value?`: FloatLib's exact value of a word of binary16, bfloat16, binary32, binary64, E5M2,
E4M3, E4M3FNUZ or E5M2FNUZ; the integer of an `I8`–`I64` or `U8`–`U64` word; `0` or `1` for `BOOL`;
`2 ^ (w - 127)` for `F8_E8M0`; the real part of a `C64` element whose imaginary part is `+0`), and
converted when the destination has a word of that value (`DType.word?`: the one candidate word,
checked to have the same value; for a number FloatLib's nearest-even rounding, for an infinity or a
NaN the word of its sign and fraction in the exponent field the destination's encoding gives it,
`Elem.nanExponent?`). So integers widen, and narrow when they fit. A Boolean converts to `0` or `1`
of any integer or float dtype. A float converts to an integer only when it is one (`-0` is not).
`F32` weights read into a `Float` state, and a `Float` state of binary32 values writes as `F32`. A
NaN keeps its
sign and its fraction bits read as a binary fraction (widening appends zero bits, narrowing may drop
only zeros). So FNUZ's NaN (the word of `-0`: negative, no fraction bits) converts between
`F8_E4M3FNUZ` and `F8_E5M2FNUZ` and to no other dtype: an IEEE NaN's fraction is not zero, E4M3's
NaNs have the fraction `7/8`, and `F8_E8M0`'s NaN is positive. The packed `F4`, `F6_E2M3` and
`F6_E3M2` convert to no other dtype: the format does not say in which order a byte holds their
elements. No rounding happens anywhere. A tensor whose bytes are not those of its shape and dtype is
refused, not converted. A tensor of `2 ^ 16` elements or more converts in eight tasks
(`convertUnits`). A source of 8 or 16 bits converts through a table of `convertWord` of its words,
and a destination of 8 or 16 bits through the source words of its words, each found word checked
against that table (`Converter.convert_same`). A conversion between two dtypes of 32 or 64 bits
runs FloatLib's word code for every element, a few microseconds each.

## Name maps

A `NameMap` says, for each tensor of a TorchLean model's state in order, where it is in a file of
some convention: a `Slot` of candidate names (`{i}` the block index; the first present is read, the
first is written) and `Step`s from the file's layout to TorchLean's:

| Step | Meaning | Used for |
| --- | --- | --- |
| `transpose` | swap the last two axes | `Conv1D` and Flax `Dense` weights `[in, out]` |
| `permute axes` | axis `k` of the result is axis `axes[k]` | convolution kernels `HWIO` → `OIHW` |
| `chunk axis parts index` | part `index` of `parts` along `axis` | packed query/key/value |
| `crop axis` | the first entries, as many as the model has | position tables |
| `reorder axis order` | blocks along `axis` in another order | recurrent gate orders |
| `riffle axis block parts` | in each run of `block` entries, its `parts` runs interleaved | the query and key rows of each head from Hugging Face's rotary layout (`j` with `j + d / 2`) to TorchLean's (`2 k` with `2 k + 1`) |

`Group.once` lists slots once, `Group.each count` once per block `i < count`, so a map lists its
slots for one model (`NameMap.slots`) and reading and writing go through that one list: any groups,
of any counts, starting with any slot, are read and written alike. A slot with no step reads and
writes its tensor's bytes as they are, of every dtype (the packed `F4` and `F6` included); a step
moves elements and needs a dtype of whole bytes. A slot with no name is a tensor the convention does
not store: reading gives zeros, writing requires zeros; with `keep` it is a buffer the model
computes itself (the rotary tables), read from the model's initial state (`nn.initialState`,
`StateSpec.initState`) and not written. A slot's `mirrors` are further file tensors holding the same
TorchLean tensor with their own steps, written too and not read: `FlaxLlamaForCausalLM` does not tie
its output projection, so a tied LLaMA writes the token table again, transposed, as
`lm_head.kernel`.

`NameMap.read shapes f (initial := some s)` reads a model's state (`TensorPack α shapes`) from a
file. Every tensor of the file must be read or listed in `ignore` unless `strict := false`.

`NameMap.file s (as? := d) (base := f)` writes a state as the convention's file. The inverse of the
steps places each TorchLean tensor in its file tensor, and two slots of one file tensor (a tied
output projection, the three parts of a packed projection) must agree. Every element of a file
tensor must be written, except in a tensor that `base` holds under that name in a shape the slot's
steps read the state's tensor from. That tensor starts from `base`'s elements, so the state may
leave some. A tensor of `base` in another shape is replaced by the state's, which must then write
it whole. Each file tensor is written in the first dtype that holds every element exactly
(`Fill.finish`): `d` when given (`--save-dtype`), else the dtype of `base`'s tensor when the write
starts from it (`Fill.start`), else the state's. An element none of them holds (a row the state
leaves that has no exact value in the state's dtype, while the file's dtype has none for an element
the state writes) is an error that names it, never a cropped table. A file tensor the write does not
start from (an invalid one, one of a shape the steps do not read the state's from, such as a table
with fewer rows than the model, or one of a packed dtype other than the state's) is replaced by the
state's, in the state's dtype or `d`. Over `base`, the tensors come in `base`'s order (those it
lacks after them) and `base`'s metadata is kept (the map's when it has none). So a state read from a
file and saved over it unchanged keeps every tensor it writes bit for bit, and is the whole file bit
for bit when the map reads every tensor of it and the file's header is canonical, as
`safetensors.torch` writes it (`encode` writes every header in canonical form): a
binary64 state saved over an `F32` file writes `F32`, a state read through `crop` gets its full
stored table back, and saved as `F64` every tensor is the original's converted. The tensors the map
ignores (`Architecture.derived`, such as the causal masks `attn.bias` of distilgpt2's file, and the
tied aliases) are not written back, as `transformers` 4.57 does not write them either, so such a
file comes back without them. With no such file (another convention's names) only the model's rows
exist and are written, in the state's dtype or `d`. Reading and writing refuse a file that holds a
name twice.

### Architectures and conventions

The maps of other frameworks are not written per framework. An `Architecture`
(`TorchLean/NN/PyTorch/Import/Conventions.lean`) lists the tensors of a TorchLean model's state in
order, each a `Param` of a `Kind` (`table`, `linear`, `conv1d`, `bias`, `normScale`, `normShift`,
`rmsScale`, `zero` for a tensor the architecture does not have, `own` for a buffer the model
computes) at its module path, under the base model or in a head, with what only it has: the part of
a packed projection, a crop, the rotary row order, the table a tied weight is read from, PyTorch's
other names of the parameter. A `Convention` is one naming rule: per kind its last names and the
steps from its layout to TorchLean's, the axis a packed projection is split along, the base model's
prefix and whether a base model's tensor is also read without it. An architecture also lists, once,
what a file may hold that the state has no tensor for: the buffers the PyTorch module derives from
its configuration (`derived`: GPT-2's causal masks `attn.bias` and `attn.masked_bias`, BERT's
`position_ids` and `token_type_ids`, LLaMA's rotary `inv_freq`, per layer in older `transformers`
and per model in 4.57) and its tied aliases (a tied output projection `lm_head`, BERT's
`cls.predictions.decoder.bias` for `cls.predictions.bias`, and the decoder weight where a
convention reads it from the word table). Every convention's map ignores both on reading, so a
file that holds them reads under every convention, and no map writes a derived buffer.
`NameMap.lookup convention family facts` renders the map, with the model's `Facts`: the block
count, the head width (for `riffle`) and whether the output projection is the token table. A new
architecture is one description; a new convention is one rule.

| Architecture | Module | TorchLean model |
| --- | --- | --- |
| `gpt2` | `GPT2LMHeadModel` | `nn.CausalTransformer.indexed config (tieWordEmbeddings := true)`, `attentionInputBias := true` |
| `bert` | `BertForPreTraining` | `nn.bert config` |
| `llama` | `LlamaForCausalLM` and every model with its names | `nn.CausalTransformer.indexed config (tieWordEmbeddings := tied)` with RMSNorm, rotary positions, SwiGLU, grouped-query attention, no biases, no learned positions |

| Convention | Names | Architectures |
| --- | --- | --- |
| `NameMap.pytorch names` | a module's `state_dict()` names in the model's order, PyTorch's layout | any model |
| `huggingface` | `transformers`' `save_pretrained` names; a base model's tensor also without its prefix and a LayerNorm's as `gamma`/`beta`, as `from_pretrained` reads them | all three |
| `flax` | Hugging Face Flax parameter paths joined with `.`: `embedding`, `scale`, `Dense` kernels `[in, out]` | all three (`FlaxGPT2LMHeadModel`, `FlaxBertForPreTraining`, `FlaxLlamaForCausalLM`; the last computes its rotary table at base 10000 whatever `rope_theta` says, in `transformers` 4.57.6, so it runs only LLaMA checkpoints of `rope_theta` 10000) |
| `mlx` | `mlx-lm`'s names after its `sanitize`: every base model under `model.`, `nn.Linear` weights `[out, in]` | `gpt2`, `llama` (the ones `mlx-lm` has) |

The rendering gives Hugging Face's prefix-free and `gamma`/`beta` names for GPT-2, BERT and
LLaMA, and ignores, in every convention, each architecture's derived buffers and tied aliases.

Candle's `candle-transformers` and Burn's `burn-import` load Hugging Face and PyTorch names, so
their files are those of `huggingface` and `pytorch`; Candle's file reader was checked on these
files (below), Candle's and Burn's model loaders were not.

## Hugging Face models

`torchlean safetensors gpt2|bert|llama DIR --tokens IDS` builds the TorchLean model from the
directory's `config.json`, reads `model.safetensors` through the architecture's map in a convention
(`--convention huggingface|flax|mlx`), runs it on the tokens and writes the logits as a safetensors
file. `--save FILE` writes the state back over the file it read, every tensor whole. A tensor the
save starts from the file's keeps the file's dtype when that holds the state's elements exactly,
so an unchanged state saves the tensors it writes bit for bit (the derived buffers and tied aliases
the map ignores are not written). Every other tensor is written in the state's dtype, or every
tensor in `--save-dtype`'s, to which the elements are converted exactly. `--save-convention` writes
another convention's names. Every normalization epsilon comes from the configuration
(`layer_norm_epsilon`, `layer_norm_eps`, `rms_norm_eps`, which `TransformerEncoderLayer.Config`,
`CausalTransformer.Config`, `BERT.Config` and `ViT.EncoderConfig` carry as `normEpsilon`), and so
do LLaMA's `rope_theta`, head counts and tied embeddings. The `gpt2` map is that of the tied model,
whose output projection is the token table, so a GPT-2 configuration with `tie_word_embeddings`
false is refused. TorchLean's BERT has the tanh GELU, and a configuration whose `hidden_act` is
`gelu` (the exact GELU, BERT-base's) is refused unless `--approximate` is given, which runs the tanh
GELU on its weights. A LLaMA configuration with `rope_scaling`, attention or MLP biases or another
activation than `silu` is refused. `torchlean safetensors inspect FILE [--hash]` prints a file as
JSON, and `copy IN OUT` writes its canonical encoding.

## What was checked

The permanent test (`TorchLeanTest/Interop/Safetensors.lean`, in `lake test`):

- the malformed files and accepted forms of its `#guard`s, each with its message, and the Rust
  reader rejecting its 12 malformed files;
- 586 edge headers of `scripts/checks/safetensors_interop.py edges` (542 of them numbers at the
  edge of `serde_json`'s range): TorchLean's verdict is the Rust reader's on every one, except the
  6 the format forbids and the Rust reader accepts (whitespace before the header, a name, metadata
  key, ignored key or nested key twice), which TorchLean refuses;
- a PyTorch file of all 18 dtypes `safetensors.torch` writes, with negative zeros, subnormals,
  infinities and NaN payloads: decoded to the bytes PyTorch reports, its canonical copy the same
  file, loaded back bit for bit by PyTorch and by JAX (`safetensors.flax`), and the 14 tensors with
  a TorchLean scalar read into it and written back bit for bit;
- exact conversions between dtypes (integers, Booleans, floats, `F8_E8M0`, `C64`, none for packed
  dtypes, and the refusal of bytes of another shape), name patterns and the steps on values
  (`riffle`, mirrors, kept buffers, a cropped table written over its file); writes over a file whose
  tensor has another dtype (`I64` over `I32`, `U8` over `I8`, `BOOL` over `U8`, `F32` over
  `F8_E4M3`, a cropped table over another float dtype, a state of every value two FNUZ formats share
  over a file of the other, a crop over it: in the file's dtype when it holds every element, else
  the state's, in the dtype asked for, refused with the elements named only when no dtype holds
  them, packed elements counted as elements) or another shape (the state's tensor, in the state's
  dtype), in the file's order with its metadata;
  instances of the round trip of plain maps (packed `F4` and `F6_E2M3` tensors through the identity
  map, a repeat group that starts with a kept slot, two repeat groups of different depths); slots of
  the rendered conventions; every convention's map of every architecture, tied and untied, reading
  its own file with every derived buffer and tied alias added and writing no derived buffer; a file
  built with a name twice refused by `toState`, `entries` and a write over it;
- every word of every dtype of 8 or 16 bits converted to every dtype of whole bytes: what converts
  converts back to the same word; to a dtype of 8 or 16 bits it converts to the word of the same
  value exactly when that dtype has one (found among all its words by sign and rational value, and
  no value has two words); every value converts to binary32, binary64 and `C64` but a NaN with no
  fraction bits (no IEEE format has one), and to `I32` to `U64` when it is an integer of their
  range other than `-0`; integers and Booleans convert to binary64 as Lean's `Float.ofInt` does;
- random two-layer GPT-2, BERT (epsilon `1e-12`) and LLaMA models (grouped-query attention, with
  and without a tied output projection) read from `save_pretrained`, their binary64 logits within
  `1e-12` of `transformers`' float64 (the LLaMA reference with its rotary tables, RMSNorms and
  attention in float64), the binary64 states written back over their `F32` files (in the files'
  dtype) each the file bit for bit and loaded by `from_pretrained` with every tensor equal bit for
  bit, the full position tables included, and written back as `F64` (`--save-dtype`), every tensor
  the file's converted exactly, the full position tables included.

Outside `lake test`, on 2026-12-11, with `transformers`
4.57.6, PyTorch 2.13.0, `safetensors` 0.8.0, JAX 0.12.1 with Flax 0.12.12 and MLX 0.26.3 with
`mlx-lm` 0.26.3:

| Check | Result |
| --- | --- |
| Decode time (`torchlean safetensors inspect FILE --hash`, CPU, one run; the process alone takes 0.6 s and 590 MB) against the Rust reader's `safe_open` | 1,000 tensors 0.80 s, 10,000 0.67 s, 200,000 2.04 s (Rust 0.0015 s, 0.019 s, 0.62 s); a 100 MB header holding one metadata string 1.97 s and 1.06 GB RSS (Rust 0.11 s); `copy` of the 200,000-tensor file 2.53 s, the canonical encoding the same file |
| GPT-2 small (`openai-community/gpt2`, 13 tokens) in `nn.CausalTransformer.indexed`, CUDA, binary32 | largest logit difference `1.07e-4` from `transformers`' float32 and `8.9e-5` from its float64 (`transformers`' own float32: `5.1e-5`), logits up to `142`; argmax equal |
| SmolLM-135M (`HuggingFaceTB/SmolLM-135M`, `LlamaForCausalLM`: 30 layers, 9 heads, 3 key-value heads, tied, 13 tokens), CUDA, binary32 | `2.0e-4` from float32 and `1.2e-4` from float64 with its rotary tables and RMSNorms in float64 (`transformers`' own float32: `8.8e-5`; its float32 tables and RMSNorms move its float64 logits by `6.5e-6`), logits up to `29.2`; argmax equal |
| BERT-base (`google-bert/bert-base-uncased`, 16 tokens, two segments) with its epsilon `1e-12` from `config.json`, `--approximate` for the tanh GELU, CUDA, binary32 | against `BertForPreTraining` with only `hidden_act = gelu_pytorch_tanh`: MLM `2.7e-5` / `1.3e-5` (float32 / float64; `transformers`' own `2.3e-5`), NSP `4.8e-7`; against the stock model: MLM `3.95e-2`, NSP `4.9e-3`, which is the GELU alone (`transformers`' tanh and exact GELU models differ by `3.95e-2` and `4.9e-3`); argmax equal |
| The GPT-2, BERT and SmolLM states written back over their files, loaded by `from_pretrained` with the original configuration | 149 of 149, 208 of 208 and 273 of 273 tensors equal bit for bit, the 1024- and 512-row position tables included |
| SmolLM written as `flax` and loaded by `FlaxLlamaForCausalLM`; as `mlx` and loaded by `mlx_lm` | logits within `9.4e-5` and `3.8e-4` of `transformers`' float64, argmax equal |
| The independent check's 39 malformed files | TorchLean's verdict is the Rust reader's on 38; the 39th has a metadata key twice (the format forbids it, Rust accepts it) |

## Models that can't load yet

The library's other model families with checkpoints on the Hugging Face Hub differ from the
architectures of those checkpoints, so no architecture is described for them:

- BERT-base and ViT (`google/vit-base-patch16-224`) use the exact GELU (`hidden_act = gelu`).
  `Op.gelu .none` has rules at `Float` and `Float32` (their `Erf` is FloatLib's `Model.erf`) and a
  LibTorch kernel (`gelu_erf`), but `Activation.Kind`, which the models' layers take, has no exact
  GELU: a layer's `forward` is polymorphic over every scalar with a `Context`, which does not
  include `Erf`. With `--approximate` the weights load and the tanh GELU runs; the difference is
  the one in the BERT row above.
- ResNet (`microsoft/resnet-18`): TorchLean's `resnet` has no batch normalization and no max pool.
- Mamba (`state-spaces/mamba-130m-hf`): TorchLean's `Mamba.languageModel` has no normalization or
  residual connection between layers.
- MobileNetV2 (`google/mobilenet_v2_1.0_224`): `transformers`' port pads as TensorFlow does
  (`tf_padding`), which TorchLean's convolutions do not.
- T5: TorchLean's `T5.forward` runs over records, not a model state (`nn.Model`), which name maps
  fill; CLIP composes any two encoders of one width, not `transformers`' towers (QuickGELU, class
  and position embeddings, end-of-text pooling).
- DenseNet, U-Net and the VAE have no `transformers` checkpoints (torchvision, timm and diffusers
  hold theirs).

These are fixed files and models, not every file.
