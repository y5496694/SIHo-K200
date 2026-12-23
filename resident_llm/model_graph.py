"""Resident Qwen2.5-0.5B graph. Only model/constant setup touches torch."""
import json
from time import perf_counter

from safetensors import safe_open
import torch
from tokenizers import Tokenizer

from . import MODEL

H, DIM, HEADS, KV, FFN, BLOCKS = 896, 64, 14, 2, 4864, 24
VOCAB, CONTEXT, EPS = 151936, 32768, 1e-6
GROUP = HEADS // KV
ROPE_BASE = 1_000_000.0
END = {151643, 151645}


def tokenizer():
    return Tokenizer.from_file(str(MODEL / "tokenizer.json"))


def encode(tok, prompt, system="한국어로 간결하게 답하세요.", raw=False):
    if not raw:
        prompt = (f"<|im_start|>system\n{system}<|im_end|>\n"
                  f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
    ids = tok.encode(prompt, add_special_tokens=False).ids
    if not ids:
        raise ValueError("An empty input is not valid.")
    return ids


def constants(device, limit, chunk):
    # The same static RoPE tables and triangular mask are used for all layers,
    # cached prefixes and generated steps. No trig on the host while decoding.
    inv = 1.0 / (ROPE_BASE ** (torch.arange(0, DIM, 2).float() / DIM))
    angles = torch.outer(torch.arange(limit).float(), inv)
    cos, sin = angles.cos(), angles.sin()
    cos = torch.cat([cos, cos], dim=1).reshape(limit, 1, DIM)
    sin = torch.cat([-sin, sin], dim=1).reshape(limit, 1, DIM)
    # The zero prefix allows slicing a causal mask for a block after any prefix.
    mask = torch.full((chunk, limit + chunk), -1.0e9).triu_(limit + 1)
    return device.tensor(cos), device.tensor(sin), device.tensor(mask)


def attention(d, x, w, kv_cache, cos, sin, mask):
    batch = x.shape[0]
    qkv = d.linear(x, w["qkv"], w["qkv_bias"])
    qk_width = (HEADS + KV) * DIM
    qk = d.slice(qkv, 1, 0, qk_width).reshape(batch, HEADS + KV, DIM)
    v = d.slice(qkv, 1, qk_width, qk_width + KV * DIM).reshape(batch, KV, DIM)
    # RoPE sign is included in the sine table. Rotate Q and K together.
    rev = d.concat([d.slice(qk, 2, DIM // 2, DIM), d.slice(qk, 2, 0, DIM // 2)], 2)
    qk = d.add(d.mul(qk, cos), d.mul(rev, sin))
    # With one new position the first two axes can be swapped without a copy.
    qk = qk.reshape(HEADS + KV, 1, DIM) if batch == 1 else d.transpose(qk, (1, 0, 2))
    q = d.slice(qk, 0, 0, HEADS).reshape(KV, GROUP * batch, DIM)
    k = d.slice(qk, 0, HEADS, HEADS + KV)
    v = v.reshape(KV, 1, DIM) if batch == 1 else d.transpose(v, (1, 0, 2))
    if kv_cache is not None:
        k = d.concat([kv_cache[0], k], 1)
        v = d.concat([kv_cache[1], v], 1)
    # Fold the seven query heads per KV head into the row dimension. This
    # avoids materializing 7x copies of either KV tensor.
    scores = d.scale(d.bmm(q, k, trans_b=True), 0.125)
    total = k.shape[1]
    if mask is not None:
        scores = d.add(scores.reshape(HEADS, batch, total), mask).reshape(KV, GROUP * batch, total)
    out = d.bmm(d.softmax(scores), v).reshape(HEADS, batch, DIM)
    if batch > 1:
        out = d.transpose(out, (1, 0, 2))
    return d.linear(out.reshape(batch, H), w["out"]), (k, v)


class Stage:
    """One consecutive group of decoder layers, its weights and KV live on the same PD."""
    def __init__(self, device, src, layer_range, limit, chunk, pack):
        self.d, self.limit, self.chunk = device, limit, chunk
        self.cos, self.sin, self.mask = constants(device, limit, chunk)
        self.layers = []
        self.cache = []
        for i in layer_range:
            def upload(*names):
                tensors = [src.get_tensor(f"model.layers.{i}.{name}") for name in names]
                w = tensors[0] if len(tensors) == 1 else torch.cat(tensors)
                return device.tensor(w.float())

            def matrix(*names):
                w = upload(*names)
                return device.pack(w) if pack else w

            self.layers.append({
                "input_norm": upload("input_layernorm.weight"),
                "qkv": matrix(*(f"self_attn.{name}_proj.weight" for name in "qkv")),
                "qkv_bias": upload(*(f"self_attn.{name}_proj.bias" for name in "qkv")),
                "out": matrix("self_attn.o_proj.weight"),
                "post_norm": upload("post_attention_layernorm.weight"),
                "gate_up": matrix("mlp.gate_proj.weight", "mlp.up_proj.weight"),
                "down": matrix("mlp.down_proj.weight"),
            })
        self.reset()

    def reset(self):
        self.cache = [None] * len(self.layers)

    def run(self, x, position):
        d, count = self.d, x.shape[0]
        cos = d.slice(self.cos, 0, position, position + count)
        sin = d.slice(self.sin, 0, position, position + count)
        mask = None
        if count > 1:
            mask = d.slice(self.mask, 0, 0, count)
            mask = d.slice(mask, 1, self.limit - position, self.limit + count).reshape(1, count, position + count)
        for i, w in enumerate(self.layers):
            norm = d.rms_norm(x, w["input_norm"], EPS)
            y, self.cache[i] = attention(d, norm, w, self.cache[i], cos, sin, mask)
            x = d.add(x, y)
            pair = d.linear(d.rms_norm(x, w["post_norm"], EPS), w["gate_up"])
            gate = d.silu(d.slice(pair, 1, 0, FFN))
            up = d.slice(pair, 1, FFN, FFN * 2)
            x = d.add(x, d.linear(d.mul(gate, up), w["down"]))
        return x


class Qwen:
    """Single sequence. Pass one or two resident Device instances in layer order."""
    @torch.inference_mode()
    def __init__(self, devices, limit, *, pack=False, pack_head=None, chunk=128):
        if not 1 <= limit <= CONTEXT or not 1 <= chunk <= 128 or len(devices) not in (1, 2):
            raise ValueError("Expected 1–2 devices, context up to 32768 and a chunk size of 1–128")
        cfg = json.loads((MODEL / "config.json").read_text())
        expected = dict(hidden_size=H, num_attention_heads=HEADS, num_key_value_heads=KV,
                        intermediate_size=FFN, num_hidden_layers=BLOCKS, vocab_size=VOCAB,
                        rope_theta=ROPE_BASE, rms_norm_eps=EPS, tie_word_embeddings=True,
                        model_type="qwen2", use_sliding_window=False)
        if any(cfg.get(key) != value for key, value in expected.items()):
            raise ValueError("Expected the pinned Qwen2.5-0.5B-Instruct configuration")
        self.devices, self.d = devices, devices[0]
        self.limit, self.chunk = limit, min(limit, chunk)
        self.position = 0
        self.stages = []
        per_device = BLOCKS // len(devices)
        with safe_open(MODEL / "model.safetensors", framework="pt", device="cpu") as src:
            self.embedding = self.d.tensor(src.get_tensor("model.embed_tokens.weight").float())
            if tuple(self.embedding.shape) != (VOCAB, H):
                raise ValueError("Unexpected vocabulary embedding shape")
            self.norm = self.d.tensor(src.get_tensor("model.norm.weight").float())
            self.head = self.d.pack(self.embedding) if (pack if pack_head is None else pack_head) else self.embedding
            for i, device in enumerate(devices):
                layers = range(i * per_device, (i + 1) * per_device)
                self.stages.append(Stage(device, src, layers, limit, self.chunk, pack))
        for d in self.devices:
            d.sync()

    def reset(self):
        for stage in self.stages:
            stage.reset()
        self.position = 0

    def step(self, ids, logits=True):
        count = len(ids)
        if not 0 < count <= self.chunk or self.position + count > self.limit:
            raise ValueError("Token batch or context limit exceeded")
        x = self.d.embedding(self.embedding, ids).reshape(count, H)
        for i, stage in enumerate(self.stages):
            if i:
                x = stage.d.peer(x)
            x = stage.run(x, self.position)
        self.position += count
        if not logits:
            return None
        if count > 1:
            x = self.stages[-1].d.slice(x, 0, count - 1, count)
        if len(self.stages) > 1:
            x = self.d.peer(x)
        return self.d.linear(self.d.rms_norm(x, self.norm, EPS), self.head)

    def generate(self, prompt_ids, tokens):
        if tokens < 1 or not prompt_ids or len(prompt_ids) + tokens - 1 > self.limit:
            raise ValueError("Generation exceeds context or has an empty prompt")
        self.reset()
        start = perf_counter()
        for offset in range(0, len(prompt_ids), self.chunk):
            last = offset + self.chunk >= len(prompt_ids)
            logits = self.step(prompt_ids[offset:offset+self.chunk], logits=last)
        generated = []
        first = None
        for _ in range(tokens):
            if generated:
                logits = self.step([generated[-1]])
            token = int(self.d.argmax(logits))
            if not 0 <= token < VOCAB:
                raise RuntimeError(f"Unexpected token ID {token}")
            if first is None:
                first = perf_counter()
            if token in END:
                break
            generated.append(token)
        for d in self.devices:
            d.sync()
        end = perf_counter()
        selected = len(generated) + int(token in END)
        return generated, {
            "prompt_tokens": len(prompt_ids), "answer_tokens": len(generated),
            "selected_tokens": selected, "stop": "eos" if token in END else "length",
            "first_token_s": first - start, "total_s": end - start,
            "decode_tps": (selected-1)/(end-first) if selected > 1 else None,
        }
