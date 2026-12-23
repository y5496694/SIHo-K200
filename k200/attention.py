"""Lower evaluation-only PyTorch attention modules to resident K200 operations."""
from torch import nn
from torch.nn import functional as F
from .graph_ops import BooleanMask,require


def _float_tensor(t):
    # Only resident FP32 tensors provide reshape. Token IDs are opaque.
    # Also reject integral tensors on devices exposing a torch dtype.
    return hasattr(t,"reshape") and (not hasattr(t,"dtype") or t.dtype.is_floating_point)


def _mask(d,mask):
    # PyTorch MultiheadAttention uses True for a blocked position. SDPA
    # uses the opposite convention and is handled separately in graph_ops.
    if isinstance(mask,BooleanMask):
        return d.mask_bias(mask.data,False)
    require(mask is None or _float_tensor(mask),"Expected a boolean or floating-point attention mask")
    return mask


def _causal_hint(hint,mask):
    require(hint is None or type(hint) is bool,"Expected a boolean causal hint")
    require(not hint or mask is not None,"MultiheadAttention needs an explicit causal attention mask")


def _projection(layer,upload,d):
    require(type(layer) in (nn.Linear,nn.modules.linear.NonDynamicallyQuantizableLinear),
            "Expected a standard linear projection")
    w=upload(layer.weight,True)
    b=upload(layer.bias)
    return lambda x:d.linear(x,w,b)


def mha(m,upload,d,pack,*,self_only=False):
    require(type(m) is nn.MultiheadAttention and m.bias_k is None and m.bias_v is None
            and not m.add_zero_attn,"Only standard attention projections are supported")
    width,heads,dim=m.embed_dim,m.num_heads,m.head_dim
    fused=self_only and m.in_proj_weight is not None
    bias=upload(m.in_proj_bias)
    if fused:
        qkv=upload(m.in_proj_weight,True)
    else:
        if m.in_proj_weight is None:
            weights=[upload(w,True)for w in (m.q_proj_weight,m.k_proj_weight,m.v_proj_weight)]
        else:
            w=upload(m.in_proj_weight)
            weights=[d.slice(w,0,i*width,(i+1)*width)for i in range(3)]
            if pack:weights=[d.pack(t)for t in weights]
        offsets=([d.slice(bias,0,i*width,(i+1)*width)for i in range(3)]if bias is not None else [None]*3)
    output=_projection(m.out_proj,upload,d)

    def project(query,key,value):
        if fused:
            require(query is key and key is value,"Fused self attention needs the same input")
            combined=d.linear(query,qkv,bias)
            return [d.slice(combined,-1,i*width,(i+1)*width)for i in range(3)]
        return [d.linear(x,w,b)for x,w,b in zip((query,key,value),weights,offsets)]

    def run(query,key,value,key_padding_mask=None,need_weights=True,attn_mask=None,
            average_attn_weights=True,is_causal=False):
        _causal_hint(is_causal,attn_mask)
        require(all(_float_tensor(x) for x in (query,key,value)),"Expected floating-point attention inputs")
        rank=len(query.shape)
        require(rank in (2,3) and len(key.shape)==len(value.shape)==rank,"Expected 2D or 3D attention inputs")
        require(query.shape[-1]==width and key.shape[-1]==m.kdim and value.shape[-1]==m.vdim,
                "Incorrect query/key/value feature size")
        require(key.shape[:-1]==value.shape[:-1],"K/V sequence length mismatch")
        if rank==2:
            batch,t,s=1,query.shape[0],key.shape[0]
        else:
            bi=0 if m.batch_first else 1
            require(query.shape[bi]==key.shape[bi],"Attention batch mismatch")
            batch,t,s=query.shape[bi],query.shape[1-bi],key.shape[1-bi]
        mask,padding=_mask(d,attn_mask),_mask(d,key_padding_mask)
        if mask is not None:
            require(mask.shape in ((t,s),(batch*heads,t,s)),"Invalid attention mask dimensions")
            if len(mask.shape)==3:mask=mask.reshape(batch,heads,t,s)
        if padding is not None:
            require(padding.shape==((s,) if rank==2 else (batch,s)),"Invalid key padding mask")
        def layout(x,n):
            if rank==3 and not m.batch_first:
                x=d.transpose(x,(1,0,2))
            return d.transpose(x.reshape(batch,n,heads,dim),(0,2,1,3)).reshape(batch*heads,n,dim)
        q,k,v=project(query,key,value)
        scores=d.scale(d.bmm(layout(q,t),layout(k,s),True),dim**-.5).reshape(batch,heads,t,s)
        if mask is not None:
            scores=d.add(scores,mask)
        if padding is not None:
            scores=d.add(scores,padding.reshape(batch,1,1,s))
        prob=(d.softmax(scores) if mask is None and padding is None
              else d.masked_softmax(scores))
        context=d.bmm(prob.reshape(batch*heads,t,s),layout(v,s))
        context=d.transpose(context.reshape(batch,heads,t,dim),(0,2,1,3))
        result=output(context.reshape(batch,t,width))
        if rank==2:
            result=result.reshape(t,width)
        elif not m.batch_first:
            result=d.transpose(result,(1,0,2))
        if not need_weights:return result,None
        if average_attn_weights:prob=d.mean(prob,1,False)
        if rank==2:prob=prob.reshape(*prob.shape[1:])
        return result,prob
    return run


def _norm(layer,upload,funcs):
    require(type(layer) is nn.LayerNorm,"Expected LayerNorm in transformer")
    w,b=upload(layer.weight),upload(layer.bias)
    return lambda x:funcs[F.layer_norm](x,layer.normalized_shape,w,b,layer.eps)


def _feed_forward(m,upload,d,funcs):
    # Only the standard eval-mode dropout operations may be elided.
    dropouts=(m.dropout,m.dropout1,m.dropout2)
    if type(m) is nn.TransformerDecoderLayer:
        dropouts+= (m.dropout3,)
    require(all(type(layer) in (nn.Dropout,nn.Identity) for layer in dropouts),
            "Unsupported transformer dropout replacement")
    linear1,linear2=(_projection(t,upload,d)for t in (m.linear1,m.linear2))
    activation=m.activation
    if activation is F.relu or type(activation) is nn.ReLU:
        activate=d.relu
    elif activation is F.gelu or type(activation) is nn.GELU:
        approx=getattr(activation,'approximate','none')
        activate=lambda x:funcs[F.gelu](x,approximate=approx)
    else:
        raise ValueError("Expected GELU or ReLU in transformer feed-forward")
    return lambda x:linear2(activate(linear1(x)))


def encoder_layer(m,upload,d,pack,funcs):
    require(type(m) is nn.TransformerEncoderLayer,"Unsupported encoder layer")
    attention=mha(m.self_attn,upload,d,pack,self_only=True)
    ff=_feed_forward(m,upload,d,funcs)
    n1,n2=(_norm(t,upload,funcs) for t in (m.norm1,m.norm2))
    def run(src,src_mask=None,src_key_padding_mask=None,is_causal=False):
        x=n1(src) if m.norm_first else src
        y=attention(x,x,x,key_padding_mask=src_key_padding_mask,need_weights=False,
                    attn_mask=src_mask,is_causal=is_causal)[0]
        src=d.add(src,y)
        if not m.norm_first:src=n1(src)
        x=n2(src) if m.norm_first else src
        src=d.add(src,ff(x))
        return src if m.norm_first else n2(src)
    return run


def encoder(m,upload,d,pack,funcs):
    require(type(m) is nn.TransformerEncoder and len(m.layers)>0,"Expected a standard nonempty encoder")
    layers=[encoder_layer(layer,upload,d,pack,funcs)for layer in m.layers]
    norm=_norm(m.norm,upload,funcs) if m.norm is not None else None

    def run(src,mask=None,src_key_padding_mask=None,is_causal=None):
        require(src_key_padding_mask is None or not m.use_nested_tensor,
                "Set enable_nested_tensor=False for a padded encoder")
        _causal_hint(is_causal,mask)
        mask,padding=_mask(d,mask),_mask(d,src_key_padding_mask)
        for layer in layers:
            src=layer(src,mask,padding,is_causal)
        return norm(src) if norm is not None else src
    return run


def decoder_layer(m,upload,d,pack,funcs):
    require(type(m) is nn.TransformerDecoderLayer,"Unsupported decoder layer")
    self_attention=mha(m.self_attn,upload,d,pack,self_only=True)
    cross_attention=mha(m.multihead_attn,upload,d,pack)
    require(m.self_attn.batch_first==m.multihead_attn.batch_first,
            "Decoder attention modules must use the same batch layout")
    ff=_feed_forward(m,upload,d,funcs)
    n1,n2,n3=(_norm(t,upload,funcs) for t in (m.norm1,m.norm2,m.norm3))

    def run(tgt,memory,tgt_mask=None,memory_mask=None,tgt_key_padding_mask=None,
            memory_key_padding_mask=None,tgt_is_causal=False,memory_is_causal=False):
        _causal_hint(tgt_is_causal,tgt_mask)
        _causal_hint(memory_is_causal,memory_mask)
        _check_pair(tgt,memory,m.self_attn.batch_first)
        x=n1(tgt) if m.norm_first else tgt
        y=self_attention(x,x,x,key_padding_mask=tgt_key_padding_mask,need_weights=False,
                         attn_mask=tgt_mask,is_causal=tgt_is_causal)[0]
        tgt=d.add(tgt,y)
        if not m.norm_first:tgt=n1(tgt)
        x=n2(tgt) if m.norm_first else tgt
        y=cross_attention(x,memory,memory,key_padding_mask=memory_key_padding_mask,
                          need_weights=False,attn_mask=memory_mask,is_causal=memory_is_causal)[0]
        tgt=d.add(tgt,y)
        if not m.norm_first:tgt=n2(tgt)
        tgt=d.add(tgt,ff(n3(tgt) if m.norm_first else tgt))
        return tgt if m.norm_first else n3(tgt)
    return run


def _check_pair(a,b,batch_first):
    require(_float_tensor(a) and _float_tensor(b),"Expected floating-point transformer inputs")
    rank=len(a.shape)
    require(rank in (2,3) and len(b.shape)==rank,"Expected two 2D or two 3D transformer inputs")
    if rank==3:
        bi=0 if batch_first else 1
        require(a.shape[bi]==b.shape[bi],"Transformer batch mismatch")


def decoder(m,upload,d,pack,funcs):
    require(type(m) is nn.TransformerDecoder and len(m.layers)>0,"Expected a standard nonempty decoder")
    layers=[decoder_layer(layer,upload,d,pack,funcs) for layer in m.layers]
    norm=_norm(m.norm,upload,funcs) if m.norm is not None else None

    def run(tgt,memory,tgt_mask=None,memory_mask=None,tgt_key_padding_mask=None,
            memory_key_padding_mask=None,tgt_is_causal=None,memory_is_causal=False):
        # Convert boolean masks on the PD once and reuse them across layers.
        masks=tuple(_mask(d,mask) for mask in
                    (tgt_mask,memory_mask,tgt_key_padding_mask,memory_key_padding_mask))
        for layer in layers:
            tgt=layer(tgt,memory,*masks,tgt_is_causal,memory_is_causal)
        return norm(tgt) if norm is not None else tgt
    return run


def transformer(m,upload,d,pack,funcs):
    encode=encoder(m.encoder,upload,d,pack,funcs)
    decode=decoder(m.decoder,upload,d,pack,funcs)
    require(all(layer.self_attn.batch_first==m.batch_first
                for stack in (m.encoder,m.decoder) for layer in stack.layers),
            "Transformer layers must use the same batch layout")

    def run(src,tgt,src_mask=None,tgt_mask=None,memory_mask=None,src_key_padding_mask=None,
            tgt_key_padding_mask=None,memory_key_padding_mask=None,src_is_causal=None,
            tgt_is_causal=None,memory_is_causal=False):
        _check_pair(src,tgt,m.batch_first)
        require(src.shape[-1]==tgt.shape[-1]==m.d_model,"Transformer feature size must match d_model")
        memory=encode(src,src_mask,src_key_padding_mask,src_is_causal)
        return decode(tgt,memory,tgt_mask,memory_mask,tgt_key_padding_mask,
                      memory_key_padding_mask,tgt_is_causal,memory_is_causal)
    return run
