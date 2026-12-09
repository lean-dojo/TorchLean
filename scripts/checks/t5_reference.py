"""Reference values for ``TorchLeanTest/Models/T5.lean`` from Hugging Face ``transformers``.

It prints, as Lean literals, the buckets of ``T5Attention._relative_position_bucket`` at the
relative positions of the test, and the logits of ``T5ForConditionalGeneration`` in binary64 at the
test's parameters and tokens, for T5 v1.0 (ReLU, tied head) and v1.1 (gated GELU, its own head).
Entry ``i`` of state tensor ``k``, row-major in TorchLean's state order, is
``((7 k + 13 i + 5 i^2) mod 17 - 8) / 16``; every weight, the attention projections included, is
``[out, in]`` as a ``torch.nn.Linear`` weight. The reference casts the RMSNorm statistics and the
softmax to binary32, which moves these logits by up to ``2.5e-8``, so those two steps run here in
binary64. It needs PyTorch and ``transformers``; nothing is downloaded and nothing listens on a
port.

    python3 scripts/checks/t5_reference.py
"""

import torch
import transformers
import transformers.models.t5.modeling_t5 as t5
from transformers import T5Config, T5ForConditionalGeneration


def layer_norm_forward(self, hidden):
    variance = hidden.pow(2).mean(-1, keepdim=True)
    return self.weight * (hidden * torch.rsqrt(variance + self.variance_epsilon))


t5.T5LayerNorm.forward = layer_norm_forward
binary32 = torch.Tensor.float
torch.Tensor.float = lambda self, *a, **k: (
    self if self.dtype == torch.float64 else binary32(self, *a, **k))

VOCABULARY, WIDTH, HEADS, HEAD_WIDTH, FEED_FORWARD, BUCKETS, DISTANCE, LAYERS = 6, 4, 2, 2, 6, 8, 12, 2
SOURCE = [[1, 4, 2, 5, 3], [5, 0, 3, 3, 1]]
TARGET = [[0, 2, 4, 1], [0, 5, 5, 2]]
POSITIONS = list(range(-40, 41)) + [-1000, -300, -129, -128, -127, -100, 100, 127, 128, 129, 300,
                                    1000]
BUCKET_CONFIGURATIONS = [(32, 128, True), (32, 128, False), (8, 12, True), (8, 12, False),
                         (17, 27, False)]


def value(k, i):
    return ((7 * k + 13 * i + 5 * i * i) % 17 - 8) / 16


def state_shapes():
    d, inner, f = WIDTH, HEADS * HEAD_WIDTH, FEED_FORWARD
    shapes = [("embedding", [VOCABULARY, d]), ("encoderPositionBias", [BUCKETS, HEADS]),
              ("encoderNorm", [d]), ("decoderPositionBias", [BUCKETS, HEADS]), ("decoderNorm", [d])]
    feed_forward = [("w1", [f, d]), ("gate", [f, d]), ("w2", [d, f])]
    for l in range(LAYERS):
        shapes += [(f"e{l}.{n}", [d, inner] if n == "o" else [inner, d]) for n in "qkvo"]
        shapes += [(f"e{l}.{n}", s) for n, s in feed_forward] + [(f"e{l}.s1", [d]), (f"e{l}.s2", [d])]
    for l in range(LAYERS):
        shapes += [(f"d{l}.{n}", [d, inner] if n in ("so", "co") else [inner, d])
                   for n in ["sq", "sk", "sv", "so", "cq", "ck", "cv", "co"]]
        shapes += [(f"d{l}.{n}", s) for n, s in feed_forward]
        shapes += [(f"d{l}.s{j}", [d]) for j in (1, 2, 3)]
    return shapes + [("lmHead", [VOCABULARY, d])]


def logits(gated, tied):
    config = T5Config(vocab_size=VOCABULARY, d_model=WIDTH, d_kv=HEAD_WIDTH, d_ff=FEED_FORWARD,
                      num_layers=LAYERS, num_decoder_layers=LAYERS, num_heads=HEADS,
                      relative_attention_num_buckets=BUCKETS,
                      relative_attention_max_distance=DISTANCE, dropout_rate=0.0,
                      layer_norm_epsilon=1e-6, feed_forward_proj="gated-gelu" if gated else "relu",
                      tie_word_embeddings=tied, decoder_start_token_id=0, pad_token_id=0)
    model = T5ForConditionalGeneration(config).double().eval()
    ps = {}
    for k, (name, shape) in enumerate(state_shapes()):
        size = 1
        for n in shape:
            size *= n
        ps[name] = torch.tensor([value(k, i) for i in range(size)],
                                dtype=torch.float64).reshape(shape)
    state = {"shared.weight": ps["embedding"], "encoder.embed_tokens.weight": ps["embedding"],
             "decoder.embed_tokens.weight": ps["embedding"],
             "lm_head.weight": ps["embedding"] if tied else ps["lmHead"],
             "encoder.final_layer_norm.weight": ps["encoderNorm"],
             "decoder.final_layer_norm.weight": ps["decoderNorm"]}
    for stack in ("encoder", "decoder"):
        state[f"{stack}.block.0.layer.0.SelfAttention.relative_attention_bias.weight"] = \
            ps[f"{stack}PositionBias"]

    def feed_forward(prefix, p):
        if gated:
            state[prefix + "DenseReluDense.wi_0.weight"] = ps[p + "w1"]
            state[prefix + "DenseReluDense.wi_1.weight"] = ps[p + "gate"]
        else:
            state[prefix + "DenseReluDense.wi.weight"] = ps[p + "w1"]
        state[prefix + "DenseReluDense.wo.weight"] = ps[p + "w2"]

    for l in range(LAYERS):
        block = f"encoder.block.{l}.layer."
        for n in "qkvo":
            state[block + f"0.SelfAttention.{n}.weight"] = ps[f"e{l}.{n}"]
        state[block + "0.layer_norm.weight"] = ps[f"e{l}.s1"]
        feed_forward(block + "1.", f"e{l}.")
        state[block + "1.layer_norm.weight"] = ps[f"e{l}.s2"]
        block = f"decoder.block.{l}.layer."
        for n in "qkvo":
            state[block + f"0.SelfAttention.{n}.weight"] = ps[f"d{l}.s{n}"]
            state[block + f"1.EncDecAttention.{n}.weight"] = ps[f"d{l}.c{n}"]
        for j in range(3):
            state[block + f"{j}.layer_norm.weight"] = ps[f"d{l}.s{j + 1}"]
        feed_forward(block + "2.", f"d{l}.")
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    with torch.no_grad():
        out = model(input_ids=torch.tensor(SOURCE), decoder_input_ids=torch.tensor(TARGET)).logits
    return out.reshape(-1).tolist()


def lean_float(x):
    text = repr(x)
    if "e" in text:
        mantissa, exponent = text.split("e")
        text = f"{mantissa}e{int(exponent)}"
    return text


def lean_array(entries, indent="  "):
    lines, line = [], indent + "#["
    for n, entry in enumerate(entries):
        piece = entry + (", " if n + 1 < len(entries) else "]")
        if len(line) + len(piece.rstrip()) > 100:
            lines.append(line.rstrip())
            line = indent + "  "
        line += piece
    return "\n".join(lines + [line])


print(f"-- transformers {transformers.__version__}, torch {torch.__version__}")
print("def referencePositions : Array Int :=")
print(lean_array([str(p) for p in POSITIONS]))
print("def referenceBuckets : List (Nat × Nat × Bool × Array Nat) := [")
for n, (buckets, distance, bidirectional) in enumerate(BUCKET_CONFIGURATIONS):
    values = t5.T5Attention._relative_position_bucket(
        torch.tensor(POSITIONS), bidirectional=bidirectional, num_buckets=buckets,
        max_distance=distance).tolist()
    end = "," if n + 1 < len(BUCKET_CONFIGURATIONS) else "]"
    print(f"  ({buckets}, {distance}, {'true' if bidirectional else 'false'},")
    print(lean_array([str(v) for v in values], "    ") + ")" + end)
for gated, tied, name in [(False, True, "referenceLogitsV10"), (True, False, "referenceLogitsV11")]:
    print(f"def {name} : Array Float :=")
    print(lean_array([lean_float(v) for v in logits(gated, tied)]))
