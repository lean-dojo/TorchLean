"""The Python side of TorchLean's safetensors checks (`TorchLeanTest/Interop/Safetensors.lean`).

Each command prints one JSON object on stdout.

    write DIR          Write DIR/reference.safetensors with one tensor of every dtype the installed
                       writer has (PyTorch's `safetensors.torch` when torch imports, NumPy's
                       otherwise), with negative zeros, subnormals, infinities and NaN payloads, and
                       DIR/reference.json with each tensor's dtype, shape and bytes in hexadecimal.
    check DIR          Load DIR/lean.safetensors (TorchLean's copy of the reference) and
                       DIR/typed.safetensors (the tensors TorchLean read into its own scalar types
                       and wrote back) with `safetensors.torch` or `safetensors.numpy`, and with
                       `safetensors.flax` when JAX imports, and compare every tensor with the
                       reference byte for byte (a tensor of a dtype `safetensors.flax` cannot
                       load, such as the FNUZ float8 types, is skipped and listed). Reports
                       whether the copy is the same file as the reference.
    reject DIR         Try `safetensors.safe_open` on each DIR/bad/*.safetensors and
                       DIR/edges/*.safetensors and report which ones the Rust reader rejects.
    edges DIR          Write DIR/edges/*.safetensors, headers at the edges of what the format and
                       the Rust reader take (`null` metadata, keys the reader ignores with any JSON
                       value, `serde`'s array and one-key forms, nesting at `serde_json`'s
                       recursion limit, numbers at the edge of its range, keys twice, whitespace
                       before the header), and report each one's class: "agree" where TorchLean
                       must give the Rust reader's verdict, "forbidden" where the format forbids
                       what the Rust reader accepts, which TorchLean must refuse.
    tiny DIR           Save random two-layer models with `save_pretrained` under DIR/NAME: a
                       GPT2LMHeadModel (gpt2), a BertForPreTraining with BERT's LayerNorm epsilon
                       1e-12 and the tanh GELU (bert), and two LlamaForCausalLM with grouped-query
                       attention, one with its own output projection (llama) and one tied to the
                       token table (llama-tied); and their float64 logits on fixed tokens in
                       DIR/NAME/reference.json. The LLaMA references compute the rotary tables and
                       the RMSNorms in float64 (transformers computes both in float32 at every
                       dtype) and attention with `sdpa` (its eager softmax is float32 too).
    tiny-check DIR     Load DIR/NAME/saved (TorchLean's state written back through the Hugging
                       Face name map over the original file) with `from_pretrained`, and report
                       whether every tensor of the state dict equals the original bit for bit,
                       the full position tables included.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
from safetensors import safe_open

try:
    import torch
except ImportError:  # pragma: no cover - the NumPy writer covers fewer dtypes
    torch = None


def hexbytes(array) -> str:
    """The bytes of a NumPy array in hexadecimal."""
    return np.ascontiguousarray(array).view(np.uint8).tobytes().hex()


def torch_bytes(t) -> str:
    """The bytes of a PyTorch tensor in hexadecimal (`hexbytes` of its bytes)."""
    if t.numel() == 0:
        return ""
    return hexbytes(t.contiguous().reshape(-1).view(torch.uint8).numpy())


def write(directory: pathlib.Path) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "reference.safetensors"
    if torch is not None:
        from safetensors.torch import save_file

        f32 = torch.tensor([0.0, -0.0, 1.5, float("inf"), float("-inf"), 1e-45, 3.4e38, 7.0])
        payload = torch.tensor([0x7FC00001, -1, 0x7F800001, 0x7FC00000], dtype=torch.int32)
        tensors = {
            "f64": torch.tensor([[0.1, -2.0], [2.2250738585072014e-308, 5e-324]],
                                dtype=torch.float64),
            "f32": f32.reshape(2, 4),
            "f32_nan": payload.view(torch.float32),
            "f16": torch.tensor([0.5, 5.96e-8, -65504.0, float("inf")], dtype=torch.float16),
            "bf16": torch.tensor([-3.25, 9.2e-41, 1.0], dtype=torch.bfloat16),
            "i64": torch.tensor([-(2**63), 2**62, -1], dtype=torch.int64),
            "i32": torch.tensor([[-(2**31), 7]], dtype=torch.int32),
            "i16": torch.tensor([-(2**15), 2**15 - 1], dtype=torch.int16),
            "i8": torch.tensor([-128, 127, 0], dtype=torch.int8),
            "u8": torch.tensor([0, 255], dtype=torch.uint8),
            "u16": torch.tensor([0, 2**16 - 1], dtype=torch.uint16),
            "u32": torch.tensor([2**32 - 1], dtype=torch.uint32),
            "u64": torch.tensor([2**63 + 5], dtype=torch.uint64),
            "bool": torch.tensor([True, False, True]),
            "c64": torch.tensor([1 + 2j, -0.0 - 3.5j], dtype=torch.complex64),
            "f8e4m3": torch.tensor([1.0, -448.0, 0.0625], dtype=torch.float8_e4m3fn),
            "f8e5m2": torch.tensor([1.0, -57344.0, float("inf")], dtype=torch.float8_e5m2),
            "f8e4m3fnuz": torch.tensor([1.0, -240.0], dtype=torch.float8_e4m3fnuz),
            "f8e5m2fnuz": torch.tensor([1.0, 2.0], dtype=torch.float8_e5m2fnuz),
            "scalar": torch.tensor(2.5),
            "empty": torch.zeros(0, 3),
        }
        save_file(tensors, str(path), metadata={"format": "pt"})
        dump = {k: {"dtype": str(v.dtype).removeprefix("torch."), "shape": list(v.shape),
                    "hex": torch_bytes(v)} for k, v in tensors.items()}
        writer = f"torch {torch.__version__}"
    else:
        from safetensors.numpy import save_file

        tensors = {
            "f64": np.array([0.1, -2.0], dtype=np.float64),
            "f32": np.array([0.0, -0.0, 1.5, np.inf], dtype=np.float32),
            "f16": np.array([0.5, -65504.0], dtype=np.float16),
            "i64": np.array([-1, 2**62], dtype=np.int64),
            "u8": np.array([0, 255], dtype=np.uint8),
            "bool": np.array([True, False]),
        }
        save_file(tensors, str(path), metadata={"format": "np"})
        dump = {k: {"dtype": str(v.dtype), "shape": list(v.shape), "hex": hexbytes(v)}
                for k, v in tensors.items()}
        writer = f"numpy {np.__version__}"
    (directory / "reference.json").write_text(json.dumps(dump))
    return {"writer": writer, "tensors": len(dump)}


def loaded(path: pathlib.Path) -> dict:
    """Every tensor of `path` as hexadecimal bytes, through PyTorch or NumPy."""
    if torch is not None:
        from safetensors.torch import load_file

        return {k: torch_bytes(v) for k, v in load_file(str(path)).items()}
    from safetensors.numpy import load_file

    return {k: hexbytes(v) for k, v in load_file(str(path)).items()}


def check(directory: pathlib.Path) -> dict:
    reference = json.loads((directory / "reference.json").read_text())
    copy = loaded(directory / "lean.safetensors")
    typed = loaded(directory / "typed.safetensors")
    copy_ok = sorted(copy) == sorted(reference) and all(
        copy[k] == reference[k]["hex"] for k in reference)
    typed_ok = all(typed[k] == reference[k]["hex"] for k in typed) and len(typed) > 0
    identical = ((directory / "lean.safetensors").read_bytes()
                 == (directory / "reference.safetensors").read_bytes())
    result = {"copy": copy_ok, "typed": typed_ok, "typed_names": sorted(typed),
              "identical": identical}
    try:
        import jax
        import safetensors.flax  # noqa: F401
    except ImportError:
        result["flax"] = None
    else:
        # Without 64-bit types JAX narrows float64, int64 and uint64 arrays.
        jax.config.update("jax_enable_x64", True)
        flax, skipped = {}, []
        with safe_open(str(directory / "lean.safetensors"), framework="flax") as f:
            for k in f.keys():
                try:
                    flax[k] = hexbytes(np.asarray(f.get_tensor(k)))
                except (AttributeError, TypeError, ValueError):  # a dtype it lacks (FNUZ)
                    skipped.append(k)
        result["flax"] = all(v == reference[k]["hex"] for k, v in flax.items())
        result["flax_names"] = len(flax)
        result["flax_skipped"] = skipped
    return result


def reject(directory: pathlib.Path) -> dict:
    out = {}
    paths = sorted((directory / "bad").glob("*.safetensors")) + sorted(
        (directory / "edges").glob("*.safetensors"))
    for path in paths:
        try:
            with safe_open(str(path), "np") as f:
                for k in f.keys():
                    f.get_tensor(k)
            out[path.stem] = False
        except Exception:  # every failure of the reader counts as a rejection
            out[path.stem] = True
    return out


def edge_numbers() -> list[str]:
    """JSON numbers around the largest binary64, its rounding boundary and `serde_json`'s 64-bit
    significand and 32-bit exponent, in every spelling of the grammar."""
    import random

    rng = random.Random(0)
    out = ["0", "-0", "1", "-1", "0.5", "-0e-0", "1e308", "1.7e308", "1E+308", "1e309", "1e400",
           "1e-400", "0e99999999999", "1e99999999999", "1e-99999999999", "0.0e2147483648",
           "1e2147483647", "1e2147483648", "1e-2147483649", "-1e2147483648",
           "18446744073709551615", "18446744073709551616", "18446744073709551616.5",
           "1844674407370955161.5", "1844674407370955161.6e290", "9" * 308, "9" * 309,
           "1" + "0" * 308, "1" + "0" * 307 + ".5", "0." + "0" * 400 + "1", "1" * 400 + "e-100",
           "1.7976931348623157e308", "1.7976931348623158e308", "1.79769313486231570e308",
           "17976931348623157e292", "179769313486231570e291", "0.17976931348623157e309",
           "-1.7976931348623157e308", "1.797693134862315708145274237317043567981e308",
           "2.2250738585072014e-308", "4.9e-324", "1e-324"]
    for _ in range(300):
        digits = "".join(rng.choice("0123456789") for _ in range(rng.randint(1, 24)))
        digits = digits.lstrip("0") or "1"
        e = rng.randint(280, 330) - len(digits) + 1
        cut = rng.randint(1, len(digits))
        frac = digits[cut:]
        mantissa = digits[:cut] + ("." + frac if frac else "")
        out.append(f"{mantissa}e{e - len(frac)}")
    for _ in range(200):
        base = "17976931348623157"
        tail = "".join(rng.choice("0123456789") for _ in range(rng.randint(0, 6)))
        digits = base[: rng.randint(14, 17)] + tail
        out.append(f"{digits}e{308 - len(digits) + 1}")
    return out


def edges(directory: pathlib.Path) -> dict:
    d = directory / "edges"
    d.mkdir(parents=True, exist_ok=True)
    one = '"dtype":"U8","shape":[1],"data_offsets":[0,1]'
    t = '"t":{' + one + '}'
    agree = {
        "md_null": '{"__metadata__":null,' + t + '}',
        "md_null_after": '{' + t + ',"__metadata__":null}',
        "md_value_null": '{"__metadata__":{"a":null},' + t + '}',
        "md_array": '{"__metadata__":[],' + t + '}',
        "md_twice": '{"__metadata__":{},"__metadata__":{},' + t + '}',
        "extra_null": '{"t":{' + one + ',"x":null}}',
        "extra_values": '{"t":{' + one + ',"x":{"a":[1,-2.5e-3,true,false,null,"s\\u00e9",{}]}}}',
        "extra_bad_escape": '{"t":{' + one + ',"x":"\\q"}}',
        "extra_lone_surrogate": '{"t":{' + one + ',"x":"\\ud800"}}',
        "extra_dot": '{"t":{' + one + ',"x":1.}}',
        "extra_leading_zero": '{"t":{' + one + ',"x":01}}',
        "extra_minus": '{"t":{' + one + ',"x":-}}',
        "array_form": '{"t":["U8",[1],[0,1]]}',
        "array_form_space": '{"t":[ "U8" , [ 1 ] , [ 0 , 1 ] ]}',
        "array_two": '{"t":["U8",[1]]}',
        "array_four": '{"t":["U8",[1],[0,1],5]}',
        "dtype_tag": '{"t":{"dtype":{"U8":null},"shape":[1],"data_offsets":[0,1]}}',
        "dtype_tag_in_array": '{"t":[{"U8":null},[1],[0,1]]}',
        "dtype_tag_value": '{"t":{"dtype":{"U8":1},"shape":[1],"data_offsets":[0,1]}}',
        "dtype_tag_array": '{"t":{"dtype":{"U8":[]},"shape":[1],"data_offsets":[0,1]}}',
        "dtype_tag_two": '{"t":{"dtype":{"U8":null,"F32":null},"shape":[1],"data_offsets":[0,1]}}',
        "dtype_tag_none": '{"t":{"dtype":{},"shape":[1],"data_offsets":[0,1]}}',
        "dtype_number": '{"t":{"dtype":7,"shape":[1],"data_offsets":[0,1]}}',
        "dtype_escaped": '{"t":{"dtype":"U\\u0038","shape":[1],"data_offsets":[0,1]}}',
        "tensor_null": '{"t":null}',
        "tensor_empty": '{"t":{}}',
        "field_twice": '{"t":{"dtype":"U8",' + one + '}}',
        "shape_object": '{"t":{"dtype":"U8","shape":{"0":1},"data_offsets":[0,1]}}',
        "offsets_object": '{"t":{"dtype":"U8","shape":[1],"data_offsets":{"0":0,"1":1}}}',
        "offsets_three": '{"t":{"dtype":"U8","shape":[1],"data_offsets":[0,1,1]}}',
        "shape_minus_zero": '{"t":{"dtype":"U8","shape":[-0],"data_offsets":[0,0]}}',
        "trailing_whitespace": '{' + t + '}\n\t\r ',
    }
    for depth in (124, 125, 126, 127):
        agree[f"nesting_{depth}"] = '{"t":{' + one + ',"x":' + "[" * depth + "]" * depth + '}}'
    agree["nesting_object_125"] = ('{"t":{' + one + ',"x":' + '{"k":' * 124 + '{}' + '}' * 124
                                   + '}}')
    agree["nesting_object_126"] = ('{"t":{' + one + ',"x":' + '{"k":' * 125 + '{}' + '}' * 125
                                   + '}}')
    for k, number in enumerate(edge_numbers()):
        agree[f"number_{k:03d}"] = '{"t":{' + one + ',"x":' + number + '}}'
    forbidden = {
        "leading_space": ' {' + t + '}',
        "leading_newline": '\n{' + t + '}',
        "name_twice": '{"t":{"dtype":"U8","shape":[0],"data_offsets":[0,0]},' + t + '}',
        "metadata_key_twice": '{"__metadata__":{"a":"1","a":"2"},' + t + '}',
        "ignored_key_twice": '{"t":{' + one + ',"x":1,"x":2}}',
        "nested_key_twice": '{"t":{' + one + ',"x":{"a":1,"a":2}}}',
    }
    classes = {}
    for cls, table in (("agree", agree), ("forbidden", forbidden)):
        for name, text in table.items():
            header = text.encode()
            data = b"" if '"data_offsets":[0,0]}}' in text and "[0,1]" not in text else b"x"
            (d / f"{name}.safetensors").write_bytes(
                len(header).to_bytes(8, "little") + header + data)
            classes[name] = cls
    return classes


TOKENS = [5, 17, 3, 29, 11, 2]
SEGMENTS = [0, 0, 0, 1, 1, 1]


def float64_rmsnorm(model) -> None:
    """Make every RMSNorm of a LLaMA model compute in its own dtype (transformers' `LlamaRMSNorm`
    computes in float32 at every dtype)."""
    for module in model.modules():
        if type(module).__name__.endswith("RMSNorm"):
            def forward(x, module=module):
                variance = x.pow(2).mean(-1, keepdim=True)
                return module.weight * (x * torch.rsqrt(variance + module.variance_epsilon))
            module.forward = forward


def float64_rotary(model) -> None:
    """Replace the rotary tables of a LLaMA model by their float64 values."""
    rotary = model.model.rotary_emb
    config = model.config
    width = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads

    def forward(x, position_ids):
        inv = 1.0 / (config.rope_theta ** (torch.arange(0, width, 2, dtype=torch.float64) / width))
        freqs = position_ids[0].to(torch.float64)[:, None] * inv[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)[None]
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)

    rotary.forward = forward


def tiny_models() -> dict:
    """The tiny models of the checks: name -> (a function that makes it, the class loading it)."""
    from transformers import (AutoModelForCausalLM, BertConfig, BertForPreTraining, GPT2Config,
                              GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM)

    llama = dict(vocab_size=37, hidden_size=8, intermediate_size=12, num_hidden_layers=2,
                 num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=16,
                 rms_norm_eps=1e-6, rope_theta=10000.0, hidden_act="silu",
                 attn_implementation="sdpa")
    return {
        "gpt2": (lambda: GPT2LMHeadModel(GPT2Config(
            vocab_size=37, n_positions=16, n_embd=8, n_layer=2, n_head=2,
            activation_function="gelu_new", layer_norm_epsilon=1e-5)), AutoModelForCausalLM),
        "bert": (lambda: BertForPreTraining(BertConfig(
            vocab_size=37, hidden_size=8, num_hidden_layers=2, num_attention_heads=2,
            intermediate_size=12, max_position_embeddings=16, hidden_act="gelu_pytorch_tanh",
            layer_norm_eps=1e-12)), BertForPreTraining),
        "llama": (lambda: LlamaForCausalLM(LlamaConfig(**llama, tie_word_embeddings=False)),
                  AutoModelForCausalLM),
        "llama-tied": (lambda: LlamaForCausalLM(LlamaConfig(**llama, tie_word_embeddings=True)),
                       AutoModelForCausalLM),
    }


def tiny(directory: pathlib.Path) -> dict:
    torch.manual_seed(0)
    out = {}
    for name, (make, _) in tiny_models().items():
        model = make()
        model.eval()
        with torch.no_grad():
            for p in model.parameters():
                p.copy_(torch.randn_like(p) * 0.5)
        d = directory / name
        model.save_pretrained(str(d), safe_serialization=True)
        wide = type(model)(model.config).double().eval()
        wide.load_state_dict(model.state_dict())
        if name.startswith("llama"):
            float64_rotary(wide)
            float64_rmsnorm(wide)
        with torch.no_grad():
            ids = torch.tensor([TOKENS])
            if name == "bert":
                o = wide(ids, token_type_ids=torch.tensor([SEGMENTS]))
                logits = {"mlm": o.prediction_logits[0].flatten().tolist(),
                          "nsp": o.seq_relationship_logits[0].flatten().tolist()}
            else:
                logits = {"logits": wide(ids).logits[0].flatten().tolist()}
        (d / "reference.json").write_text(json.dumps(logits))
        out[name] = len(model.state_dict())
    return out


def tiny_check(directory: pathlib.Path) -> dict:
    out = {}
    for name, (_, cls) in tiny_models().items():
        original = cls.from_pretrained(str(directory / name)).state_dict()
        saved_dir = directory / name / "saved"
        (saved_dir / "config.json").write_text((directory / name / "config.json").read_text())
        saved = cls.from_pretrained(str(saved_dir)).state_dict()
        out[name] = sorted(original) == sorted(saved) and all(
            original[k].dtype == saved[k].dtype and original[k].shape == saved[k].shape
            and torch_bytes(original[k]) == torch_bytes(saved[k]) for k in original)
    return out


def main() -> None:
    command, directory = sys.argv[1], pathlib.Path(sys.argv[2])
    handlers = {"write": write, "check": check, "reject": reject, "edges": edges, "tiny": tiny,
                "tiny-check": tiny_check}
    print(json.dumps(handlers[command](directory)))


if __name__ == "__main__":
    main()
