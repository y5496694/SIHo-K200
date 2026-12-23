"""Device arithmetic for SD 1.5, CLIP and AnimateDiff.

All arguments other than model descriptions and constants are resident tensors.
A graph is bound to one model stage, prompt and generation.
"""
from math import prod

from .parallel import VideoBranches


class Graph:
    def __init__(self, device, score_elements=8*1024**2, pack=False, head_tiles=False, updates=None):
        self.d = device
        self.score_elements = score_elements
        self.weights = {}
        self.kv = {}
        self.pack = pack
        self.head_tiles = head_tiles
        self.head_blocks = 0
        self.updates = updates or {}

    def clear(self):
        self.d.sync()
        self.weights.clear()
        self.kv.clear()

    def preload(self, *models):
        """Transfer constants before forward, with no CPU calls for activations."""
        from torch import nn
        for model in models:
            for layer in model.modules():
                for name, p in layer.named_parameters(recurse=False):
                    self.weight(p, name == "weight" and isinstance(layer, (nn.Linear, nn.Conv2d)))
                for name, p in layer.named_buffers(recurse=False):
                    if name == "pe":
                        self.weight(p)
        self.d.sync()

    def weight(self, parameter, matrix=False):
        if parameter is None:
            return None
        if parameter not in self.weights:
            w = self.d.tensor(parameter.detach())
            for update in self.updates.get(parameter, ()):
                w = update.merge(self.d, w)
            self.weights[parameter] = self.d.pack(w) if matrix and self.pack else w
        return self.weights[parameter]

    def linear(self, layer, x):
        # Keep the native GEMM interface strictly rank two.
        batch = x.shape[:-1]
        y = self.d.linear(x.reshape(prod(batch), x.shape[-1]),
                          self.weight(layer.weight, True), self.weight(layer.bias))
        return y.reshape(*batch, y.shape[-1])

    def conv(self, layer, x):
        if (layer.groups != 1 or layer.dilation != (1, 1)
                or layer.stride[0] != layer.stride[1] or layer.padding[0] != layer.padding[1]):
            raise ValueError("Expected a standard symmetric SD convolution")
        return self.d.conv(x, self.weight(layer.weight, True), self.weight(layer.bias),
                           stride=layer.stride[0], padding=layer.padding[0])

    def norm(self, layer, x):
        return self.d.norm(x, self.weight(layer.weight), self.weight(layer.bias), layer.eps)

    def group(self, layer, x):
        return self.d.group_norm(x, layer.num_groups, self.weight(layer.weight),
                                 self.weight(layer.bias), layer.eps)

    def heads(self, x, heads):
        if heads == 1:
            return x
        n, length, dim = x.shape
        x = x.reshape(n, length, heads, dim // heads)
        return self.d.transpose(x, (0, 2, 1, 3)).reshape(n*heads, length, dim//heads)

    def _attend_rows(self, q, k, v, mask):
        d = self.d
        n, length, depth = q.shape
        chunk = max(1, self.score_elements // (n*k.shape[1]))
        pieces = []
        for start in range(0, length, chunk):
            end = min(length, start+chunk)
            a = q if chunk >= length else d.slice(q, 1, start, end)
            score = d.scale(d.bmm(a, k, trans_b=True), depth ** -0.5)
            if mask is not None:
                score = d.add(score, mask if chunk >= length else d.slice(mask, 1, start, end))
            pieces.append(d.bmm(d.softmax(score), v))
            del score
        return pieces[0] if len(pieces) == 1 else d.concat(pieces, 1)

    def attend(self, q, k, v, heads, mask=None):
        """Scaled dot product attention with a bounded score buffer.

        For large self attention, tile the outer batch of independent heads
        before splitting query rows. A contiguous aligned slice is a device
        view. Every head still attends to all of its keys. BMM quantization
        can change with tile geometry, so this remains selectable.
        """
        d = self.d
        n, length, depth = q.shape
        block = max(1, self.score_elements // (length*k.shape[1]))
        if (self.head_tiles and block < n and mask is None and length == k.shape[1]
                and length*depth % 64 == 0):
            parts = []
            for start in range(0, n, block):
                end = min(n, start+block)
                a, b, c = (d.slice(t, 0, start, end) for t in (q, k, v))
                parts.append(self._attend_rows(a, b, c, None))
            self.head_blocks += len(parts)
            out = d.concat(parts, 0)
        else:
            out = self._attend_rows(q, k, v, mask)
        if heads == 1:
            return out
        out = out.reshape(n//heads, heads, length, depth)
        return d.transpose(out, (0, 2, 1, 3)).reshape(n//heads, length, heads*depth)

    def attention(self, mod, x, context=None):
        h = mod.heads
        # A video can use one prompt for all local frames. Fold the frame
        # dimension into query rows *before* splitting heads, preserving
        # token order and the same number of transposes. Each row still
        # has exactly the original set of text keys and its own softmax.
        if context is not None and context.shape[0] not in (1, x.shape[0]):
            raise ValueError("Expected one prompt or one prompt per example")
        shared = context is not None and context.shape[0] == 1 and x.shape[0] > 1
        query = self.linear(mod.to_q, x)
        if shared:
            query = query.reshape(1, x.shape[0]*x.shape[1], query.shape[2])
        q = self.heads(query, h)
        del query
        if context is None:
            k = self.heads(self.linear(mod.to_k, x), h)
            v = self.heads(self.linear(mod.to_v, x), h)
        else:
            # These projected text tokens are immutable across denoising steps.
            if mod not in self.kv:
                self.kv[mod] = (self.heads(self.linear(mod.to_k, context), h),
                                self.heads(self.linear(mod.to_v, context), h))
            k, v = self.kv[mod]
        out = self.attend(q, k, v, h)
        if shared:
            out = out.reshape(x.shape[0], x.shape[1], out.shape[2])
        return self.linear(mod.to_out[0], out)

    def text(self, mod, ids, mask):
        """CLIP last hidden states, including causal masking and QuickGELU."""
        d = self.d
        n, length = ids.shape
        emb = mod.embeddings
        token = d.embedding(self.weight(emb.token_embedding.weight), ids.reshape(-1))
        pos = self.weight(emb.position_embedding.weight)
        if pos.shape[0] != length:
            pos = d.slice(pos, 0, 0, length)
        x = d.add(token.reshape(n, length, pos.shape[-1]), pos.reshape(1, *pos.shape))
        for block in mod.encoder.layers:
            a = block.self_attn
            h = a.num_heads
            z = self.norm(block.layer_norm1, x)
            q, k, v = (self.heads(self.linear(proj, z), h)
                       for proj in (a.q_proj, a.k_proj, a.v_proj))
            x = d.add(x, self.linear(a.out_proj, self.attend(q, k, v, h, mask)))
            z = self.linear(block.mlp.fc1, self.norm(block.layer_norm2, x))
            z = d.mul(z, d.sigmoid(d.scale(z, 1.702)))
            x = d.add(x, self.linear(block.mlp.fc2, z))
        return self.norm(mod.final_layer_norm, x)

    def transformer(self, block, x, context):
        d = self.d
        pos = None
        if block.pos_embed is not None:
            pos = d.slice(self.weight(block.pos_embed.pe), 1, 0, x.shape[1])
        for attn, norm, source in ((block.attn1, block.norm1, None),
                                   (block.attn2, block.norm2, context)):
            if attn is None:
                continue
            z = self.norm(norm, x)
            if pos is not None:
                z = d.add(z, pos)
            x = d.add(x, self.attention(attn, z, source))
        ff = block.ff.net
        z = self.linear(ff[0].proj, self.norm(block.norm3, x))
        width = z.shape[-1]//2
        a = d.slice(z, 2, 0, width)
        b = d.slice(z, 2, width, width*2)
        del z
        return d.add(x, self.linear(ff[2], d.mul(a, d.gelu(b))))

    def spatial(self, mod, x, text):
        d = self.d
        batch, channels, h, w = x.shape
        a = self.conv(mod.proj_in, self.group(mod.norm, x))
        a = d.transpose(a.reshape(batch, channels, h*w), (0, 2, 1))
        for block in mod.transformer_blocks:
            a = self.transformer(block, a, text)
        a = d.transpose(a, (0, 2, 1)).reshape(batch, channels, h, w)
        return d.add(x, self.conv(mod.proj_out, a))

    def temporal(self, mod, x, frames):
        d = self.d
        nf, channels, h, w = x.shape
        if isinstance(d, VideoBranches):
            norm = mod.norm
            a = d.to_sequences(x, frames, norm.num_groups, self.weight(norm.weight),
                               self.weight(norm.bias), norm.eps)
        else:
            batch = nf // frames
            a = d.transpose(x.reshape(batch, frames, channels, h*w), (0, 2, 1, 3))
            # GroupNorm spans time as well as both spatial dimensions.
            a = self.group(mod.norm, a)
            a = d.transpose(a, (0, 3, 2, 1)).reshape(batch*h*w, frames, channels)
        a = self.linear(mod.proj_in, a)
        for block in mod.transformer_blocks:
            a = self.transformer(block, a, None)
        a = self.linear(mod.proj_out, a)
        if isinstance(d, VideoBranches):
            return d.to_frames(a, x)
        a = a.reshape(batch, h*w, frames, channels)
        return d.add(x, d.transpose(a, (0, 2, 3, 1)).reshape(*x.shape))

    def resnet(self, block, x, time=None):
        d = self.d
        a = self.conv(block.conv1, d.silu(self.group(block.norm1, x)))
        if block.time_emb_proj is not None:
            t = self.linear(block.time_emb_proj, time)
            a = d.add(a, t.reshape(*t.shape, 1, 1))
        a = self.conv(block.conv2, d.silu(self.group(block.norm2, a)))
        if block.conv_shortcut is not None:
            x = self.conv(block.conv_shortcut, x)
        a = d.add(a, x)
        return a if block.output_scale_factor == 1 else d.scale(a, 1/block.output_scale_factor)

    def unet(self, net, x, time_projection, text, frames=1):
        d = self.d
        te = net.time_embedding
        # All images/frames in one forward share a single timestep.
        t = d.silu(self.linear(te.linear_2, d.silu(self.linear(te.linear_1, time_projection))))

        def attention(block, i, a):
            if hasattr(block, "attentions"):
                a = self.spatial(block.attentions[i], a, text)
            if hasattr(block, "motion_modules"):
                a = self.temporal(block.motion_modules[i], a, frames)
            return a

        x = self.conv(net.conv_in, x)
        skips = [x]
        for block in net.down_blocks:
            for i, res in enumerate(block.resnets):
                x = attention(block, i, self.resnet(res, x, t))
                skips.append(x)
            for down in block.downsamplers or ():
                x = self.conv(down.conv, x)
                skips.append(x)
        block = net.mid_block
        x = self.resnet(block.resnets[0], x, t)
        for i, res in enumerate(block.resnets[1:]):
            x = self.resnet(res, attention(block, i, x), t)
        for block in net.up_blocks:
            for i, res in enumerate(block.resnets):
                x = self.resnet(res, d.concat([x, skips.pop()], 1), t)
                x = attention(block, i, x)
            for up in block.upsamplers or ():
                x = self.conv(up.conv, d.upsample(x))
        return self.conv(net.conv_out, d.silu(self.group(net.conv_norm_out, x)))

    def decode(self, vae, x):
        """VAE decoder for one frame. Weights are reused for successive frames."""
        d = self.d
        net = vae.decoder
        x = self.conv(net.conv_in, self.conv(vae.post_quant_conv, x))
        block = net.mid_block
        x = self.resnet(block.resnets[0], x)
        for attn, res in zip(block.attentions, block.resnets[1:], strict=True):
            n, c, h, w = x.shape
            a = self.group(attn.group_norm, x)
            a = d.transpose(a.reshape(n, c, h*w), (0, 2, 1))
            a = self.attention(attn, a)
            x = d.add(x, d.transpose(a, (0, 2, 1)).reshape(n, c, h, w))
            if attn.rescale_output_factor != 1:
                x = d.scale(x, 1 / attn.rescale_output_factor)
            x = self.resnet(res, x)
        for block in net.up_blocks:
            for res in block.resnets:
                x = self.resnet(res, x)
            for up in block.upsamplers or ():
                x = self.conv(up.conv, d.upsample(x))
        return self.conv(net.conv_out, d.silu(self.group(net.conv_norm_out, x)))
