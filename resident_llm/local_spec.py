"""Local causal model metadata, safetensors catalog and resident placement."""
from contextlib import ExitStack
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path

from safetensors import safe_open


MIB = 1 << 20
MAX_ELEMENTS = 1 << 28          # native::count, FP32 elements
TABLE_ELEMENTS = 192 * MIB      # split large tables before FP32 staging
BUDGET = 6656 * MIB             # native::Device::alloc
EMBED = "model.embed_tokens.weight"
HEAD = "lm_head.weight"
FINAL = "model.norm.weight"
ARCHITECTURES = {
    "qwen2": "Qwen2ForCausalLM", "qwen3": "Qwen3ForCausalLM",
    "llama": "LlamaForCausalLM", "mistral": "MistralForCausalLM", "phi3": "Phi3ForCausalLM",
    "gemma": "GemmaForCausalLM", "gemma2": "Gemma2ForCausalLM", "gemma3_text": "Gemma3ForCausalLM",
    "phi": "PhiForCausalLM", "starcoder2": "Starcoder2ForCausalLM", "granite": "GraniteForCausalLM",
}
GEMMA = ("gemma", "gemma2", "gemma3_text")
GEMMA_POST_NORM = ("gemma2", "gemma3_text")
QWEN = ("qwen2", "qwen3")
LAYER_NORM = ("phi", "starcoder2")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def object_no_duplicates(items):
    result = {}
    for key, value in items:
        require(key not in result, f"duplicate metadata key {key}")
        result[key] = value
    return result


def read_json(file, optional=False):
    if optional and not file.exists():
        return {}
    require(file.is_file() and file.stat().st_size <= 32*MIB, f"missing or oversized metadata: {file}")
    value = json.loads(file.read_text(encoding="utf-8"), object_pairs_hook=object_no_duplicates)
    require(isinstance(value, dict), f"expected JSON object in {file.name}")
    return value


def positive(x, name, cap=MAX_ELEMENTS):
    require(type(x) is int and 0 < x <= cap, f"invalid {name}: {x}")
    return x


def coefficient(x, name):
    require(type(x) in (int, float) and 1e-30 <= x <= 1e30 and isfinite(x), f"invalid {name}: {x}")
    return float(x)


def boolean(c, key, default=False):
    value = c.get(key, default)
    require(type(value) is bool, f"{key} must be boolean")
    return value


def windows(c, family, layers):
    """Resolve the HF layer schedule. A dormant Qwen window must stay disabled."""
    full, local = "full_attention", "sliding_attention"
    enabled = boolean(c, "use_sliding_window")
    window = c.get("sliding_window")
    layout = c.get("layer_types")
    if layout is not None:
        require(isinstance(layout, list) and len(layout) == layers and
                all(kind in (full, local) for kind in layout), "invalid attention layer_types")
    require(not enabled or family in QWEN, "unexpected use_sliding_window")
    require(c.get("sliding_window_pattern") is None or family == "gemma3_text",
            "unexpected sliding_window_pattern")
    if family in QWEN:
        if not enabled:
            require(window is None or c.get("use_sliding_window") is False,
                    "ambiguous Qwen sliding_window")
            window = None
        else:
            positive(window, "sliding_window")
            first = c.get("max_window_layers", 28)
            require(type(first) is int and first >= 0, "invalid max_window_layers")
            if layout is None:
                layout = [local if i >= first else full for i in range(layers)]
    elif family in ("mistral", "phi3", "starcoder2"):
        window = c.get("sliding_window", 4096 if family == "mistral" else None)
        uniform = [local if window is not None else full] * layers
        require(layout is None or layout == uniform, f"{family} requires uniform attention")
        layout = uniform
    elif family in GEMMA_POST_NORM:
        window = c.get("sliding_window", 4096)
        period = 2 if family == "gemma2" else positive(
            c.get("sliding_window_pattern", 6), "sliding_window_pattern")
        if layout is None:
            layout = [local if (i+1) % period else full for i in range(layers)]
    else:
        require(window is None, f"unsupported sliding_window for {family}")
    if window is not None:
        positive(window, "sliding_window")
    indices = tuple(i for i, kind in enumerate(layout or ()) if kind == local)
    require(not indices or window is not None, "sliding layers require an active window")
    return window if indices else None, indices


def rope(c, dim, theta, limit):
    """Normalize static scaling and the two Phi-3 frequency sets before placement."""
    require(c.get("rope_parameters") is None, "only rope_theta/rope_scaling are supported")
    r = c.get("rope_scaling")
    if r is None:
        return {"rope_type": "default"}
    require(isinstance(r, dict), "invalid rope_scaling")
    kind = r.get("rope_type", r.get("type"))
    require(kind in ("default","linear","llama3","yarn","longrope","su") and r.get("type",kind) == kind,
            f"unsupported RoPE scheme {kind}")
    # Older Phi-3 checkpoints use "su" or "yarn" for the two vector
    # format. This is distinct from the static YaRN interpolation scheme.
    phi3 = c["model_type"] == "phi3"
    if kind in ("longrope","su") or (phi3 and kind == "yarn"):
        require(phi3 and (kind == "longrope" or "type" in r), "expected Phi-3 LongRoPE")
        require(not (set(r) - {"type","rope_type","short_factor","long_factor"}),
                "unsupported Phi-3 LongRoPE parameters")
        original = positive(c.get("original_max_position_embeddings",4096),
                            "original_max_position_embeddings")
        require(1 < original <= limit, "invalid Phi-3 LongRoPE switch position")
        out = {"rope_type":"longrope", "original_max_position_embeddings":original}
        for key in ("short_factor","long_factor"):
            values = r.get(key)
            require(isinstance(values,list) and len(values)==dim//2,
                    f"LongRoPE {key} needs {dim//2} entries")
            out[key] = [coefficient(x,key) for x in values]
            require(max(out[key])*max(1.,theta) <= 3.4e38 and
                    min(out[key])*min(1.,theta) >= limit/3.4e38, f"invalid {key} frequency range")
        return out
    out = {"rope_type": kind}
    if kind != "default":
        out["factor"] = coefficient(r.get("factor"), "RoPE factor")
        require(out["factor"] >= 1, "RoPE scaling factor must be >= 1")
    if kind == "llama3":
        for key in ("low_freq_factor", "high_freq_factor"):
            out[key] = coefficient(r.get(key), key)
        require(out["low_freq_factor"] < out["high_freq_factor"], "invalid Llama3 frequency interval")
        key = "original_max_position_embeddings"
        out[key] = positive(r.get(key),key)
    if kind == "yarn":
        require(theta > 1 and theta*out["factor"] <= 3.4e38, "invalid YaRN frequency range")
        key = "original_max_position_embeddings"
        out[key] = positive(r.get(key,limit),key,limit)
        for key,default in (("beta_fast",32),("beta_slow",1)):
            out[key] = coefficient(r.get(key,default), key)
        require(out["beta_fast"] >= out["beta_slow"], "reversed YaRN correction interval")
        out["truncate"] = boolean(r,"truncate",True)
        if "attention_factor" in r:
            out["attention_factor"] = coefficient(r["attention_factor"],"attention_factor")
        for key in ("mscale","mscale_all_dim"):
            if key in r:
                x = r[key]
                require(type(x) in (int,float) and 0 <= x <= 1e30, f"invalid {key}")
                out[key] = float(x)
    require(not (set(r) - set(out) - {"type"}), "unsupported RoPE parameters")
    return out


def activation_name(c, family):
    default = "gelu_pytorch_tanh" if family in (*GEMMA, "starcoder2") else "silu"
    if family == "phi":
        default = "gelu_new"
    name = c.get("hidden_activation" if family in GEMMA_POST_NORM else "hidden_act", default)
    require(name == "silu" or (family in (*GEMMA,*LAYER_NORM) and
            name in ("gelu_pytorch_tanh","gelu","gelu_new")), f"unsupported activation for {family}")
    require(c.get("hidden_activation") in (None,name) and c.get("hidden_act",name) == name,
            "conflicting activation settings")
    return name


def projection_biases(c, family):
    if family in LAYER_NORM:
        bias = boolean(c, "use_bias", True)
        require(family != "phi" or bias, "Phi requires projection biases")
        require(boolean(c,"attention_bias",bias) == bias and boolean(c,"mlp_bias",bias) == bias,
                "conflicting projection biases")
        return bias, bias, bias
    require(c.get("use_bias") is None, f"unsupported use_bias for {family}")
    attn = boolean(c, "attention_bias", family == "qwen2")
    require(family != "qwen2" or attn, "Qwen2 requires QKV bias")
    require(not attn or family not in ("mistral","phi3"), f"unsupported {family} attention bias")
    mlp = boolean(c, "mlp_bias")
    require(not mlp or family in ("llama","granite"), "unsupported MLP bias")
    return attn, attn and family != "qwen2", mlp


def model_scales(c, family):
    """Validate model-specific scales before allocating any device memory."""
    result = {}
    defaults = {}
    if family in GEMMA_POST_NORM:
        defaults["query_pre_attn_scalar"] = 256
        defaults["final_logit_softcapping"] = 30 if family == "gemma2" else None
    if family == "gemma2":
        defaults["attn_logit_softcapping"] = 50
    if family == "granite":
        defaults.update(embedding_multiplier=1, residual_multiplier=1,
                        attention_multiplier=1, logits_scaling=1)
    for key in ("query_pre_attn_scalar", "final_logit_softcapping", "attn_logit_softcapping",
                "embedding_multiplier", "residual_multiplier", "attention_multiplier", "logits_scaling"):
        if key not in defaults:
            require(c.get(key) is None, f"unsupported model setting {key}")
            continue
        value = c.get(key, defaults[key])
        if value is None and key.endswith("_softcapping"):
            continue
        result[key] = coefficient(value, key)
    return result


@dataclass(frozen=True)
class Spec:
    family: str
    hidden: int
    layers: int
    ffn: int
    heads: int
    kv: int
    dim: int
    vocab: int
    max_positions: int
    epsilon: float
    theta: float
    rope: dict
    tied: bool
    qkv_bias: bool
    out_bias: bool
    mlp_bias: bool
    eos: tuple
    activation: str = "silu"
    sliding_window: int | None = None
    sliding_layers: tuple = ()
    partial_rotary_factor: float = 1.0
    local_theta: float | None = None
    query_pre_attn_scalar: float | None = None
    attn_logit_softcapping: float | None = None
    final_logit_softcapping: float | None = None
    qk_layernorm: bool = False
    embedding_multiplier: float = 1.0
    residual_multiplier: float = 1.0
    attention_multiplier: float | None = None
    logits_scaling: float = 1.0

    @property
    def q_heads_norm(self):
        return self.family in ("qwen3", "gemma3_text") or self.qk_layernorm

    @property
    def offset_norm(self):
        return self.family in GEMMA

    @property
    def post_norm(self):
        return self.family in GEMMA_POST_NORM

    @property
    def rotary_dim(self):
        return int(self.dim * self.partial_rotary_factor)

    @property
    def longrope_boundary(self):
        if self.rope["rope_type"] == "longrope":
            return self.rope["original_max_position_embeddings"]
        return None

    @property
    def layer_norm(self):
        return self.family in LAYER_NORM

    @property
    def parallel(self):
        return self.family == "phi"

    @property
    def gated(self):
        return self.family not in ("phi","starcoder2")

    @property
    def final_norm(self):
        return "model.final_layernorm" if self.family == "phi" else FINAL.removesuffix(".weight")

    @property
    def head_bias(self):
        return self.family == "phi"

    @property
    def attention_scale(self):
        return self.attention_multiplier or (self.query_pre_attn_scalar or self.dim) ** -0.5

    @property
    def embedding_scale(self):
        return self.hidden ** 0.5 if self.offset_norm else self.embedding_multiplier

    @property
    def query_width(self):
        return self.heads * self.dim

    @property
    def kv_width(self):
        return self.kv * self.dim

    @classmethod
    def load(cls, folder):
        c = read_json(folder / "config.json")
        family = c.get("model_type")
        require(isinstance(family, str) and family in ARCHITECTURES,
                f"unsupported model_type {family}, expected one of {', '.join(ARCHITECTURES)}")
        arch = c.get("architectures")
        require(arch is None or arch == [ARCHITECTURES[family]], f"unsupported architectures {arch}")
        for name in ("auto_map", "quantization_config", "vision_config", "text_config", "num_local_experts",
                     "num_experts", "attention_chunk_size", "logit_scale", "scale_emb",
                     "rope_pct", "compression_config", "encoder_config"):
            require(c.get(name) is None, f"unsupported model setting {name}")
        for name in ("is_encoder_decoder","add_cross_attention","alibi","rope_interleaved",
                     "use_bidirectional_attention","use_qk_norm"):
            require(not boolean(c,name), f"unsupported model setting {name}")
        require(boolean(c,"use_parallel_residual", family=="phi") == (family=="phi"),
                f"unexpected residual layout for {family}")
        qk_layernorm = boolean(c,"qk_layernorm")
        require(not qk_layernorm or family=="phi", "unsupported qk_layernorm")
        hidden = positive(c.get("hidden_size"),"hidden_size")
        layers = positive(c.get("num_hidden_layers"),"num_hidden_layers",4096)
        window, sliding = windows(c, family, layers)
        heads = positive(c.get("num_attention_heads"),"num_attention_heads")
        default_kv = {"qwen2":32, "qwen3":32, "mistral":8, "gemma":16, "gemma2":4, "gemma3_text":4,
                      "starcoder2":2}
        kv = c.get("num_key_value_heads", default_kv.get(family,heads))
        kv = positive(heads if kv is None else kv,"num_key_value_heads")
        require(heads % kv == 0, "query head count must be divisible by KV head count")
        dim = c.get("head_dim", 256 if family in GEMMA else 128 if family == "qwen3" else None)
        if dim is None:
            require(hidden % heads == 0, "missing head_dim")
            dim = hidden // heads
        dim = positive(dim,"head_dim")
        require(dim % 2 == 0, "RoPE requires an even head dimension")
        require(not qk_layernorm or dim*heads == hidden, "incompatible Phi Q/K LayerNorm width")
        factor = coefficient(c.get("partial_rotary_factor",0.5 if family=="phi" else 1.0), "partial_rotary_factor")
        require(factor == 1.0 or (family in ("phi","phi3") and factor < 1 and
                int(dim * factor) > 0 and int(dim * factor) % 2 == 0), "unsupported partial RoPE width")
        local_theta = None
        if family == "gemma3_text":
            local_theta = coefficient(c.get("rope_local_base_freq",10000), "rope_local_base_freq")
        else:
            require(c.get("rope_local_base_freq") is None, "unsupported rope_local_base_freq")
        eps_key = {"phi":"layer_norm_eps","starcoder2":"norm_epsilon"}.get(family,"rms_norm_eps")
        eps_default = 1e-5 if family in (*LAYER_NORM,"phi3") else 1e-6
        vocab = positive(c.get("vocab_size"), "vocab_size")
        gen = read_json(folder / "generation_config.json", optional=True)
        default_eos = 1 if family in GEMMA else {"qwen2":None,"qwen3":None,"phi3":32000,
                                                 "starcoder2":50256}.get(family,2)
        eos = gen.get("eos_token_id", c.get("eos_token_id", default_eos))
        eos = () if eos is None else tuple(eos) if isinstance(eos, list) else (eos,)
        require(all(type(i) is int and 0 <= i < vocab for i in eos), "invalid EOS token ID")
        limit = positive(c.get("max_position_embeddings"),"max_position_embeddings")
        theta = coefficient(c.get("rope_theta",1e6 if family == "gemma3_text" else 10000),"rope_theta")
        return cls(family, hidden, layers, positive(c.get("intermediate_size"),"intermediate_size"),
                   heads, kv, dim, vocab, limit, coefficient(c.get(eps_key,eps_default),eps_key), theta,
                   rope(c,int(dim*factor),theta,limit), boolean(c, "tie_word_embeddings", family in (*GEMMA,"starcoder2")),
                   *projection_biases(c,family), eos, activation=activation_name(c,family),
                   sliding_window=window, sliding_layers=sliding, partial_rotary_factor=factor,
                   local_theta=local_theta, qk_layernorm=qk_layernorm, **model_scales(c,family))

    def norms(self):
        """Yield the graph slot, checkpoint module and normalized width."""
        yield "input_norm", "input_layernorm", self.hidden
        if not self.parallel:
            yield "post_norm", "post_attention_layernorm", self.hidden
        if self.post_norm:
            yield "pre_ffn", "pre_feedforward_layernorm", self.hidden
            yield "post_ffn", "post_feedforward_layernorm", self.hidden
        if self.q_heads_norm:
            suffix = "layernorm" if self.qk_layernorm else "norm"
            for key in ("q", "k"):
                yield key+"_norm", f"self_attn.{key}_{suffix}", self.dim

    def projections(self):
        """Yield slot, input width, bias flag and ordered (module, output width) blocks.

        Validation, HBM planning and the uploader must use the same row order.
        """
        h, f, q, k = self.hidden, self.ffn, self.query_width, self.kv_width
        qkv = (("self_attn.q_proj",q),("self_attn.k_proj",k),("self_attn.v_proj",k))
        output = "self_attn.o_proj"
        up, down = (("mlp.gate_proj",f),("mlp.up_proj",f)), "mlp.down_proj"
        if self.family == "phi3":
            qkv = (("self_attn.qkv_proj",q+2*k),)
            up = (("mlp.gate_up_proj",2*f),)
        elif self.family == "phi":
            output, up, down = "self_attn.dense", (("mlp.fc1",f),), "mlp.fc2"
        elif self.family == "starcoder2":
            up, down = (("mlp.c_fc",f),), "mlp.c_proj"
        yield "qkv", h, self.qkv_bias, qkv
        yield "output", q, self.out_bias, ((output,h),)
        yield "up", h, self.mlp_bias, up
        yield "down", f, self.mlp_bias, ((down,h),)

    def shapes(self):
        yield EMBED, (self.vocab,self.hidden)
        if not self.tied:
            yield HEAD, (self.vocab,self.hidden)
        if self.head_bias:
            yield "lm_head.bias", (self.vocab,)
        yield self.final_norm + ".weight", (self.hidden,)
        if self.layer_norm:
            yield self.final_norm + ".bias", (self.hidden,)
        for layer in range(self.layers):
            root = f"model.layers.{layer}."
            for _, name, width in self.norms():
                yield root + name + ".weight", (width,)
                if self.layer_norm:
                    yield root + name + ".bias", (width,)
            for _, cols, bias, modules in self.projections():
                for name, rows in modules:
                    yield root + name + ".weight", (rows,cols)
                    if bias:
                        yield root + name + ".bias", (rows,)


class Weights:
    """Open only safetensors files, checking exact names and shapes before upload."""
    def __init__(self, folder, spec):
        self.folder, self.spec = Path(folder), spec
        self.sources = {}
        self.file_count = 0
        self.types = set()
        self.stack = ExitStack()

    def __enter__(self):
        try:
            self.check()
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self, *exc):
        self.stack.close()
        self.sources.clear()

    def check(self):
        index = self.folder / "model.safetensors.index.json"
        mapping = None
        if index.exists():
            mapping = read_json(index).get("weight_map")
            require(isinstance(mapping, dict) and mapping, "invalid safetensors weight_map")
            require(all(isinstance(v, str) and v.endswith(".safetensors") and
                        Path(v).name == v and "\\" not in v for v in mapping.values()),
                    "safetensors shards must be local filenames")
            files = sorted(set(mapping.values()))
        else:
            files = ["model.safetensors"]
        expected = dict(self.spec.shapes())
        self.file_count = len(files)
        for filename in files:
            path = self.folder / filename
            require(path.is_file(), f"missing local weight file {path}")
            src = self.stack.enter_context(safe_open(path,framework="pt",device="cpu"))
            for name in src.keys():
                require(name not in self.sources and (mapping is None or mapping.get(name) == filename),
                        f"duplicate or misindexed tensor {name}")
                if name == HEAD and self.spec.tied:
                    expected[name] = expected[EMBED]
                require(name in expected, f"unexpected tensor {name}")
                buf = src.get_slice(name)
                require(tuple(buf.get_shape()) == expected[name],
                        f"{name}: expected {expected[name]}, got {buf.get_shape()}")
                dtype = buf.get_dtype()
                require(dtype in ("F16","F32","BF16"), f"unsupported {dtype} for {name}")
                self.types.add(dtype)
                self.sources[name] = src
        missing = expected.keys() - self.sources.keys()
        require(not missing, f"missing tensors: {sorted(missing)[:4]}")
        require(mapping is None or mapping.keys() == self.sources.keys(), "index has missing or unknown tensors")

    def get(self, name):
        return self.sources[name].get_tensor(name)

    def rows(self, name, start, end):
        return self.sources[name].get_slice(name)[start:end,:]

    def columns(self, name, start, end):
        return self.sources[name].get_slice(name)[:,start:end]


def parts(length, other, alignment):
    """Column blocks for the embedding, row blocks for an independent head."""
    size = TABLE_ELEMENTS // other
    require(size > 0, "one vocabulary row or column exceeds staging limit")
    if size < length and size >= alignment:
        size -= size % alignment
    return tuple((i,min(length,i+size)) for i in range(0,length,size))


def placement(spec, limit, chunk, devices=(0,), pack=True, pack_head=True, split=None):
    """Conservative estimate including live KV, setup staging and attention temporaries."""
    require(1 <= limit <= spec.max_positions, f"requested context exceeds {spec.max_positions}")
    require(limit <= (1 << 23), "context exceeds device causal mask range")
    require(1 <= chunk <= 128, "chunk must be in 1..128")
    n = len(devices)
    require(n in (1,2) and len(set(devices)) == n and set(devices) <= {0,1}, "expected PD 0 and/or 1")
    require(spec.layers >= n, "each PD needs at least one layer")
    require(split is None or (n == 2 and 0 < split < spec.layers), "split needs two nonempty stages")
    chunk = min(limit,chunk)
    h, f, q, k = spec.hidden, spec.ffn, spec.query_width, spec.kv_width
    count = spec.vocab * h
    matrices = []
    widths = sum(width for _,_,width in spec.norms()) * (2 if spec.layer_norm else 1)
    for _,cols,bias,modules in spec.projections():
        rows_out = sum(width for _,width in modules)
        matrices.append(rows_out*cols)
        if bias:
            widths += rows_out
    # Each sliding layer retains W-1 previous positions and adds at most one chunk.
    # Keep prefix counts so testing every split point remains linear in layer count.
    sliding = set(spec.sliding_layers)
    prefix = [0]
    for i in range(spec.layers):
        prefix.append(prefix[-1] + (i in sliding))
    history = min(limit,spec.sliding_window-1) if sliding else 0
    local_span = min(limit, history+chunk)
    span = limit if len(sliding) < spec.layers else local_span
    require(max(*matrices, span*k, limit*spec.rotary_dim, chunk*spec.heads*span, spec.vocab,
                chunk*h, chunk*(q+2*k), chunk*2*f) <= MAX_ELEMENTS,
            "layer matrix, KV, attention scores or RoPE table exceeds 1 GiB")
    require(count*4 < BUDGET, "FP32 input embedding alone exceeds one PD")
    col = parts(h,spec.vocab,64)
    rows = parts(spec.vocab,h,256)
    shared = spec.tied and n == 1 and not pack_head
    layer_bytes = sum(matrices)*(2 if pack else 4) + 4*widths
    table_bytes = 2*limit*spec.rotary_dim*4
    # Phi-3 LongRoPE needs a full long table plus the short prefix. Only
    # short tables are allocated when the context cannot cross the boundary.
    if spec.longrope_boundary is not None and limit > spec.longrope_boundary:
        table_bytes += 2*spec.longrope_boundary*spec.rotary_dim*4
    base_tmp = max(matrices)*4 if pack else 0
    def estimate(left):
        plans = []
        for i, pd in enumerate(devices):
            start, stop = (0,left) if i == 0 else (left,spec.layers)
            last = i == n-1
            layers = stop-start
            local = prefix[stop] - prefix[start]
            full = layers - local
            # Gemma 3 uses distinct local and global rotary frequencies.
            tables = 2 if local and full and spec.local_theta is not None else 1
            resident = tables*table_bytes + layers*layer_bytes
            kv = 2*k*4*(full*limit + local*history)
            # Allow old/new KV at concat, attention maps and projection temporaries.
            cols = limit if full else local_span
            attention = 4*chunk*spec.heads*cols
            workspace = 4*cols*k*4 + 8*attention + 4*chunk*(10*h+6*q+6*k+6*f) + 16*spec.vocab
            if local:
                workspace += 5*chunk*local_span*4  # second mask, transpose, add, mixed stages, cached mask
            if i == 0:
                resident += count*4
            if last:
                resident += 4*h*(2 if spec.layer_norm else 1)
                if spec.head_bias:
                    resident += 4*spec.vocab
                if not shared:
                    resident += count*(2 if pack_head else 4)
            # Include pack scales, allocator rounding and free-list reuse.
            # An aligned first-block slice can retain the original QK and,
            # for one row, QKV allocations. This also covers W-1 KV tail views.
            aliases = 4*layers*(chunk*(q+2*k) + q+k)
            reserve = resident//20 + (layers + 1)*32768 + 16*MIB + aliases
            setup_tmp = base_tmp
            if last and pack_head and not (spec.tied and n == 1 and len(col) == 1):
                setup_tmp = max(setup_tmp,(rows[0][1]-rows[0][0])*h*4)
            peak = resident + max(kv+workspace,setup_tmp) + reserve
            plans.append(dict(pd=pd,start_layer=start,end_layer=stop,weights_and_tables=resident,
                              kv=kv,sliding_layers=local,attention_columns=cols,
                              workspace=workspace,staging=setup_tmp,reserve=reserve,
                              estimated_peak=peak,budget=BUDGET))
        return plans
    if n == 1:
        profile = estimate(spec.layers)
    elif split is not None:
        profile = estimate(split)
    else:
        profile = min((estimate(i) for i in range(1,spec.layers)),
                      key=lambda a:max(s["estimated_peak"] for s in a))
    for s in profile:
        require(s["estimated_peak"] <= BUDGET,
                f"PD{s['pd']}: estimated {s['estimated_peak']/MIB:.0f} MiB exceeds {BUDGET//MIB} MiB, "
                "reduce context/chunk, enable packing or split across both PDs")
    return dict(stages=profile, limit=limit, chunk=chunk, packed_layers=pack, packed_head=pack_head,
                embedding_parts=col, head_parts=rows if not shared else (), shared_head=shared)
