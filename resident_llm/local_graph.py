"""Resident single-sequence dense decoder for local safetensors weights.

Torch is used only for reading/combining parameters and making constant tables.
All steps through the causal model use the supplied resident Device objects.
"""
from math import ceil, floor, log, pi, sqrt
from time import perf_counter
import torch

from .local_spec import EMBED, HEAD, require


def yarn(s, periods):
    """Blend scaled and unscaled inverse frequencies once at model setup."""
    r = s.rope
    dim, length = s.rotary_dim, r["original_max_position_embeddings"]

    def band(rotations):
        return dim * log(length / (2*pi*rotations)) / (2*log(s.theta))

    start, end = band(r["beta_fast"]), band(r["beta_slow"])
    if r["truncate"]:
        start, end = floor(start), ceil(end)
    start, end = max(0,start), min(dim-1,end)
    span = end-start if end!=start else 0.001
    ramp = ((torch.arange(dim//2,dtype=torch.float32)-start)/span).clamp_(0,1)
    # Keep both subtractions and both divisions in the HF FP32 order.
    unscaled = 1-ramp
    freq = (1/(periods*r["factor"]))*(1-unscaled) + (1/periods)*unscaled
    if "attention_factor" in r:
        return freq, r["attention_factor"]

    def magnitude(scale):
        return 1.0 + 0.1*scale*log(r["factor"])

    if r.get("mscale") and r.get("mscale_all_dim"):
        return freq, magnitude(r["mscale"])/magnitude(r["mscale_all_dim"])
    return freq, magnitude(1.0)


def rotary_tables(s, limit, local=False, *, longrope=False):
    dim = s.rotary_dim
    theta = s.local_theta if local else s.theta
    periods = theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    scale = 1.0
    kind = "default" if local else s.rope["rope_type"]
    if kind == "yarn":
        freq, scale = yarn(s, periods)
    elif kind == "longrope":
        factors = s.rope["long_factor" if longrope else "short_factor"]
        freq = 1 / (periods * torch.tensor(factors,dtype=torch.float32))
        original = s.longrope_boundary
        scale = sqrt(1 + log(s.max_positions/original)/log(original))
    else:
        freq = 1 / periods
    if kind == "linear":
        freq /= s.rope["factor"]
    if kind == "llama3":
        # Blend in wavelengths between the original low and high bands.
        length = s.rope["original_max_position_embeddings"]
        lo, hi = s.rope["low_freq_factor"], s.rope["high_freq_factor"]
        cycles = length / (2*pi / freq)
        blend = ((cycles-lo)/(hi-lo)).clamp(0,1)
        freq = (1-blend)*freq/s.rope["factor"] + blend*freq
    # Build final signed tables in place. For standard head widths the
    # FP32 angle and cosine scratch tensors together occupy at most 4 MiB.
    half = dim//2
    block = max(1, (1 << 19)//half)
    cos = torch.empty((limit,dim),dtype=torch.float32)
    sin = torch.empty_like(cos)
    for offset in range(0,limit,block):
        end = min(limit,offset+block)
        angles = torch.outer(torch.arange(offset,end,dtype=torch.float32),freq)
        values = angles.cos()
        if scale != 1:
            values.mul_(scale)
        cos[offset:end,:half].copy_(values)
        cos[offset:end,half:].copy_(values)
        del values
        angles.sin_()
        if scale != 1:
            angles.mul_(scale)
        sin[offset:end,half:].copy_(angles)
        torch.neg(angles,out=sin[offset:end,:half])
        del angles
    return cos.view(limit,1,dim), sin.view(limit,1,dim)


def attention_mask(d, rows, position, window):
    """Construct a band on the device using two triangular masks.

    Key index j is visible to row i when i+past-window < j <= i+past.
    The left edge matters only when the combined block exceeds the window.
    """
    if rows == 1:
        return None
    past = min(position, window-1) if window is not None else position
    width = past + rows
    mask = d.causal_mask(rows,width,past)
    if window is not None and width > window:
        lower = d.causal_mask(width,rows,window-1-past)
        mask = d.add(mask, d.transpose(lower,(1,0)))
    return mask


def load_norm(d, s, src, name):
    weight = d.tensor(src.get(name+".weight").float())
    if s.layer_norm:
        return weight, d.tensor(src.get(name+".bias").float()), s.epsilon
    # Gemma stores the deviation from unit scale. Fold it once on the device.
    if s.offset_norm:
        weight = d.scale(weight,1.0,1.0)
    return weight, s.epsilon


def softcap(d, x, cap):
    return d.scale(d.tanh(d.scale(x,1.0/cap)),cap)


def load_layer(d, s, src, layer, pack):
    prefix = f"model.layers.{layer}."

    def upload(*keys):
        parts = [src.get(prefix + name) for name in keys]
        data = parts[0] if len(parts) == 1 else torch.cat(parts)
        return d.tensor(data.float())

    result = {slot: load_norm(d,s,src,prefix+name) for slot,name,_ in s.norms()}
    for slot,_,bias,modules in s.projections():
        w = upload(*(name+".weight" for name,_ in modules))
        if pack:
            w = d.pack(w)
        b = upload(*(name+".bias" for name,_ in modules)) if bias else None
        result[slot] = (w,b)
    return result


class Stage:
    def __init__(self, d, spec, src, profile, tables, pack, chunk):
        self.d, self.s = d, spec
        tanh_gelu = spec.activation in ("gelu_pytorch_tanh", "gelu_new")
        self.activation = getattr(d,"gelu_tanh" if tanh_gelu else spec.activation)
        self.normalize = d.norm if spec.layer_norm else d.rms_norm
        numbers = range(profile["start_layer"], profile["end_layer"])
        sliding = set(spec.sliding_layers)
        self.windows = [spec.sliding_window if i in sliding else None for i in numbers]
        self.chunk = chunk
        self.decode_masks = dict.fromkeys(self.windows)
        self.steady_mask = None
        self.tables = {}
        for window in self.decode_masks:
            local = window is not None and spec.local_theta is not None
            if local not in self.tables:
                self.tables[local] = tuple(d.tensor(x) for x in tables[local])
        if "long" in tables:
            self.long_tables = {False: tuple(d.tensor(x) for x in tables["long"])}
        self.layers = [load_layer(d, spec, src, i, pack) for i in numbers]
        self.reset()

    def reset(self):
        self.cache = [None] * len(self.layers)

    def masks(self, count, position):
        if count == 1:
            return self.decode_masks
        window = self.s.sliding_window
        if window is None or window not in self.decode_masks or position+count <= window:
            # Mixed stages can share the upper triangle until the first eviction.
            return dict.fromkeys(self.decode_masks, attention_mask(self.d,count,position,None))
        result = {}
        if None in self.decode_masks:
            result[None] = attention_mask(self.d,count,position,None)
        if count == self.chunk and position >= window-1:
            # Once saturated, each complete chunk sees the same W-1 past keys.
            # This mask contains no prompt data and survives decoder resets.
            if self.steady_mask is None:
                self.steady_mask = attention_mask(self.d,count,position,window)
            result[window] = self.steady_mask
        else:
            result[window] = attention_mask(self.d,count,position,window)
        return result

    def attention(self, x, w, old, cos, sin, mask, window):
        d, s = self.d, self.s
        rows, h, k, dim = x.shape[0], s.heads, s.kv, s.dim
        qkv = d.linear(x,*w["qkv"]).reshape(rows, h+2*k, dim)
        if s.q_heads_norm:
            q = self.normalize(d.slice(qkv,1,0,h),*w["q_norm"])
            key = self.normalize(d.slice(qkv,1,h,h+k),*w["k_norm"])
            qk = d.concat((q,key),1)
        else:
            qk = d.slice(qkv,1,0,h+k)
        v = d.slice(qkv,1,h+k,h+2*k)
        # Signed sine table rotates the two halves of each head, including
        # Qwen3 with inner attention width different from the residual width.
        rot = s.rotary_dim
        tail = None
        if rot != dim:
            tail = d.slice(qk,2,rot,dim)
            qk = d.slice(qk,2,0,rot)
        rev = d.concat((d.slice(qk,2,rot//2,rot), d.slice(qk,2,0,rot//2)), 2)
        qk = d.add(d.mul(qk,cos), d.mul(rev,sin))
        if tail is not None:
            qk = d.concat((qk,tail),2)
        if rows == 1:
            qk, v = qk.reshape(h+k,1,dim), v.reshape(k,1,dim)
        else:
            qk, v = d.transpose(qk,(1,0,2)), d.transpose(v,(1,0,2))
        q = d.slice(qk,0,0,h).reshape(k, (h//k)*rows, dim)
        key = d.slice(qk,0,h,h+k)
        if old is not None:
            key, v = d.concat((old[0],key),1), d.concat((old[1],v),1)
        # Consecutive query heads share a KV matrix without copying it.
        scores = d.scale(d.bmm(q,key,trans_b=True), s.attention_scale)
        if s.attn_logit_softcapping is not None:
            scores = softcap(d,scores,s.attn_logit_softcapping)
        if mask is None:
            prob = d.softmax(scores)
        else:
            blocked = d.add(scores.reshape(h,rows,key.shape[1]), mask)
            prob = d.masked_softmax(blocked.reshape(k,(h//k)*rows,key.shape[1]))
        out = d.bmm(prob,v).reshape(h,rows,dim)
        if rows > 1:
            out = d.transpose(out,(1,0,2))
        out = d.linear(out.reshape(rows,s.query_width),*w["output"])
        # The current block needs all its keys until attention finishes. Retain
        # only W-1 keys for future blocks, independent of the absolute RoPE index.
        if window == 1:
            return out, None
        if window is not None and key.shape[1] >= window:
            end = key.shape[1]
            key, v = (d.slice(t,1,end-window+1,end) for t in (key,v))
        return out, (key,v)

    def forward(self, x, position, longrope=False):
        d, s, count = self.d, self.s, x.shape[0]
        active = self.long_tables if longrope else self.tables
        positions = {local: tuple(d.slice(t,0,position,position+count) for t in tables)
                     for local,tables in active.items()}
        masks = self.masks(count,position)
        for i,(w,window) in enumerate(zip(self.layers,self.windows,strict=True)):
            cos, sin = positions[window is not None and s.local_theta is not None]
            norm = self.normalize(x,*w["input_norm"])
            att, self.cache[i] = self.attention(norm,w,self.cache[i],cos,sin,masks[window],window)
            if not s.parallel:
                if s.post_norm:
                    att = self.normalize(att,*w["post_norm"])
                if s.residual_multiplier != 1:
                    att = d.scale(att,s.residual_multiplier)
                x = d.add(x,att)
                norm = self.normalize(x,*w["pre_ffn" if s.post_norm else "post_norm"])
            up = d.linear(norm,*w["up"])
            if s.gated:
                gate = self.activation(d.slice(up,1,0,s.ffn))
                up = d.mul(gate,d.slice(up,1,s.ffn,2*s.ffn))
            else:
                up = self.activation(up)
            down = d.linear(up,*w["down"])
            if s.parallel:
                # Phi uses one normalized input for both branches.
                down = d.add(att,down)
            if s.post_norm:
                down = self.normalize(down,*w["post_ffn"])
            if s.residual_multiplier != 1:
                down = d.scale(down,s.residual_multiplier)
            x = d.add(x,down)
        return x


class LocalDecoder:
    @torch.inference_mode()
    def __init__(self, devices, spec, src, layout):
        self.s, self.devices = spec, devices
        self.first, self.last = devices[0], devices[-1]
        self.limit, self.chunk = layout["limit"], layout["chunk"]
        self.columns, self.embeddings = layout["embedding_parts"], []
        self.shared = layout["shared_head"]
        self.heads, self.stages = [], []
        require(len(devices) == len(layout["stages"]), "device count changed after planning")
        # A redundant lm_head copy must agree with tie_word_embeddings.
        if spec.tied and HEAD in src.sources:
            for j in range(0, spec.vocab, 256):
                end = min(j+256,spec.vocab)
                require(torch.equal(src.rows(HEAD,j,end), src.rows(EMBED,j,end)),
                        "tie_word_embeddings conflicts with lm_head.weight")
        for lo,hi in self.columns:
            self.embeddings.append(self.first.tensor(src.columns(EMBED,lo,hi).float()))
        if not self.shared:
            key = EMBED if spec.tied else HEAD
            for lo,hi in layout["head_parts"]:
                if spec.tied and len(devices) == 1 and len(self.columns) == 1:
                    w = self.embeddings[0]
                else:
                    w = self.last.tensor(src.rows(key,lo,hi).float())
                self.heads.append(self.last.pack(w) if layout["packed_head"] else w)
                del w
        self.norm = load_norm(self.last,spec,src,spec.final_norm)
        self.head_bias = self.last.tensor(src.get("lm_head.bias").float()) if spec.head_bias else None
        tables = {}
        self.boundary = spec.longrope_boundary
        if self.boundary is not None and self.limit > self.boundary:
            tables[False] = rotary_tables(spec,self.boundary)
            tables["long"] = rotary_tables(spec,self.limit,longrope=True)
        elif spec.local_theta is None or len(spec.sliding_layers) < spec.layers:
            tables[False] = rotary_tables(spec,self.limit)
        if spec.local_theta is not None and spec.sliding_layers:
            tables[True] = rotary_tables(spec,self.limit,local=True)
        for d,profile in zip(devices, layout["stages"], strict=True):
            stage = Stage(d,spec,src,profile,tables,layout["packed_layers"],self.chunk)
            self.stages.append(stage)
            d.sync()
        self.reset()

    def project(self, x):
        d = self.last
        x = self.stages[-1].normalize(x,*self.norm)
        if self.shared:
            if len(self.columns) == 1:
                return d.linear(x,self.embeddings[0])
            # An unquantized tied head can reuse the column-sharded embedding.
            y = None
            for (lo,hi), w in zip(self.columns,self.embeddings,strict=True):
                partial = d.linear(d.slice(x,1,lo,hi), w)
                y = d.add(y,partial) if y is not None else partial
            return y
        if len(self.heads) == 1:
            return d.linear(x,self.heads[0])
        return d.concat([d.linear(x,w) for w in self.heads],1)

    def reset(self, *, longrope=False):
        require(not longrope or (self.boundary is not None and self.limit > self.boundary),
                "long frequencies unavailable for this context")
        for stage in self.stages:
            stage.reset()
        self.position = 0
        self.longrope = longrope
        self.replayed = 0
        self.prefix = ([] if self.boundary is not None and
                       self.limit > self.boundary and not longrope else None)

    def step(self, ids, project="last"):
        count = len(ids)
        require(0 < count <= self.chunk and self.position + count <= self.limit,
                "token batch or context limit exceeded")
        require(project in ("last","all","none"), "invalid projection request")
        require(all(type(i) is int and 0 <= i < self.s.vocab for i in ids), "invalid token ID")
        if self.prefix is not None:
            if self.position + count <= self.boundary:
                self.prefix.extend(ids)
            else:
                # Changing the rotation of earlier keys also changes their
                # hidden states. Replay the prefix once on the same device(s).
                prefix = self.prefix
                self.reset(longrope=True)
                for offset in range(0,len(prefix),self.chunk):
                    self._forward(prefix[offset:offset+self.chunk],"none")
                self.replayed = len(prefix)
        return self._forward(ids,project)

    def _forward(self, ids, project):
        count = len(ids)
        tokens = self.first.token_ids(ids)
        rows = [self.first.lookup(table,tokens) for table in self.embeddings]
        x = rows[0] if len(rows) == 1 else self.first.concat(rows,1)
        if self.s.embedding_scale != 1:
            x = self.first.scale(x,self.s.embedding_scale)
        for i, stage in enumerate(self.stages):
            if i:
                x = stage.d.peer(x)
            x = stage.forward(x,self.position,self.longrope)
        self.position += count
        if project == "none":
            return None
        if project == "last" and count > 1:
            x = self.last.slice(x,0,count-1,count)
        logits = self.project(x)
        if self.head_bias is not None:
            logits = self.last.add(logits,self.head_bias)
        if self.s.logits_scaling != 1:
            logits = self.last.scale(logits,1.0/self.s.logits_scaling)
        cap = self.s.final_logit_softcapping
        return softcap(self.last,logits,cap) if cap is not None else logits

    def generate(self, ids, budget, on_token=None):
        require(ids and budget > 0 and len(ids) + budget - 1 <= self.limit,
                "empty input or context overflow")
        # A long prompt must use long frequencies from the first chunk.
        # The reserved capacity alone does not determine which table to use.
        self.reset(longrope=self.boundary is not None and len(ids)>self.boundary)
        start = perf_counter()
        for offset in range(0,len(ids),self.chunk):
            last = offset + self.chunk >= len(ids)
            logits = self.step(ids[offset:offset+self.chunk],"last" if last else "none")
        answer, stop = [], "length"
        for i in range(budget):
            if i:
                logits = self.step([answer[-1]])
            token = int(self.last.argmax(logits))
            require(0 <= token < self.s.vocab, "invalid argmax token from K200")
            stamp = perf_counter()
            if not i:
                first = last = stamp
            if token in self.s.eos:
                stop = "eos"
                break
            answer.append(token)
            last = stamp
            if on_token is not None:
                on_token(token)
        for d in self.devices:
            d.sync()
        end = perf_counter()
        result = dict(token_ids=answer, prompt_tokens=len(ids), answer_tokens=len(answer),
                      selected_tokens=i+1, stop=stop, eos_id=token if stop=="eos" else None,
                      first_token_s=first-start, total_s=end-start, post_first_s=last-first,
                      post_first_tps=(len(answer)-1)/(last-first) if len(answer)>1 else None)
        if self.boundary is not None:
            result["replayed_tokens"] = self.replayed
        return result
