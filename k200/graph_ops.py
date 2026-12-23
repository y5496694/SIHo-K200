"""Tensor shape logic for K200 inference. Array data stays on the selected PD."""
from dataclasses import dataclass
from math import prod, isfinite
import operator
import torch
from torch import nn
from torch.nn import functional as F


_MISSING = object()
_MAX_RANK = 64
_MAX_ELEMENTS = 1 << 28  # native/resident.cpp permits at most 1 GiB of FP32


def require(condition, message):
    if not condition:
        raise ValueError(message)


def axis(dim, rank):
    require(type(dim) is int and -rank <= dim < rank, "Axis out of range")
    return dim % rank


def pair(v):
    if isinstance(v, int):
        return (v, v)
    require(isinstance(v, (tuple, list)) and len(v)==2 and all(isinstance(x,int) for x in v),
            "Expected one or two integer dimensions")
    return tuple(v)


def shape_tuple(dims):
    return tuple(dims[0]) if len(dims)==1 and isinstance(dims[0], (tuple, list)) else tuple(dims)


def broadcast(a, b):
    rank=max(len(a),len(b))
    a,b=(1,)*(rank-len(a))+tuple(a),(1,)*(rank-len(b))+tuple(b)
    require(all(x==y or x==1 or y==1 for x,y in zip(a,b)), "Invalid broadcast dimensions")
    return tuple(max(x,y) for x,y in zip(a,b))


@dataclass(frozen=True)
class BooleanMask:
    data: object

    @property
    def shape(self):
        return self.data.shape


def _shape(x):
    shape=tuple(getattr(x,"shape",()))
    require(0<len(shape)<=_MAX_RANK and all(type(n) is int and n>0 for n in shape),
            "Expected a nonempty tensor of rank 1 to 64")
    return shape


def _layout_shape(x):
    # Token IDs and BooleanMask are not FP32 activations, even when they
    # expose an ordinary shape. Never use them as raw floating-point data.
    require(callable(getattr(x, "reshape", None)) and getattr(x, "dtype", torch.float32)==torch.float32,
            "Layout operations require an FP32 tensor")
    return _shape(x)


def norm_rows(input, normalized_shape, weight, bias=None):
    """Flatten only the contiguous normalized suffix and preserve its order."""
    source = _layout_shape(input)
    shape = shape_tuple((normalized_shape,))
    require(shape and all(type(s) is int and s > 0 for s in shape)
            and shape == source[-len(shape):], "Expected trailing normalized dimensions")
    require(all(t is None or tuple(t.shape) == shape for t in (weight, bias)),
            "Normalization affine shape mismatch")
    if len(shape) == 1:
        return input, weight, bias
    width = prod(shape)
    return (input.reshape(-1, width), None if weight is None else weight.reshape(width),
            None if bias is None else bias.reshape(width))


def _dimensions(positional, keyword):
    if positional:
        require(keyword is _MISSING, "Repeated dimensions argument")
        return shape_tuple(positional)
    require(isinstance(keyword,(tuple,list)), "Expected a list of dimensions")
    return tuple(keyword)


def _repeat(d, x, counts, *, pad):
    shape=_layout_shape(x)
    require(isinstance(counts,(tuple,list)) and len(counts)<=_MAX_RANK and
            all(type(n) is int and 0<n<=_MAX_ELEMENTS for n in counts), "Expected positive integer repeat counts")
    require(pad or len(counts)>=len(shape), "repeat needs at least one count per input dimension")
    counts=(1,)*(len(shape)-len(counts))+tuple(counts)
    shape=(1,)*(len(counts)-len(shape))+shape
    target=tuple(n*k for n,k in zip(shape,counts))
    require(prod(target)<=_MAX_ELEMENTS, "Repeated tensor exceeds 1 GiB")
    # Insert the broadcast dimension before each tiled block. Contiguous
    # singleton dimensions (including prepended ones) share one broadcast.
    groups={}
    outer=1
    for n,k in zip(shape,counts):
        if k!=1:
            groups[outer]=groups.get(outer,1)*k
        outer*=n
    total=outer
    copies=1
    if 1 in groups and len(groups)>1:
        # Two count axes fit in one rank-four broadcast if the first
        # repeats the whole tensor. Avoid an expanded temporary in HBM.
        first=groups.pop(1)
        prefix=next(iter(groups))
        second=groups.pop(prefix)
        after=total//prefix
        x=d.expand(x.reshape(1,prefix,1,after),(first,prefix,second,after))
        copies=first*second
    for prefix,k in groups.items():
        before,after=prefix*copies,total//prefix
        x=d.expand(x.reshape(before,1,after),(before,k,after))
        copies*=k
    return x.reshape(*target)


@dataclass(frozen=True)
class Interleave:
    """Validated repeat_interleave. A private KV pair can skip both copies."""
    data: object
    shape: tuple
    dim: int
    copies: int

    @classmethod
    def plan(cls,input,repeats,dim=None,*,output_size=None):
        shape=_layout_shape(input)
        require(type(repeats) is int and repeats>0, "repeat_interleave needs a positive integer repeat count")
        if dim is None:
            shape=(prod(shape),)
            dim=0
        i=axis(dim,len(shape))
        require(output_size is None or (type(output_size) is int and output_size==shape[i]*repeats),
                "repeat_interleave output_size mismatch")
        require(prod(shape)*repeats<=_MAX_ELEMENTS, "Interleaved tensor exceeds 1 GiB")
        return cls(input,shape,i,repeats)

    def materialize(self,d):
        # Interleaving inserts a broadcast after the selected axis.
        x,s,i,k=self.data,self.shape,self.dim,self.copies
        if k!=1:
            before,after=prod(s[:i+1]),prod(s[i+1:])
            x=d.expand(x.reshape(before,1,after),(before,k,after))
        return x.reshape(*s[:i],s[i]*k,*s[i+1:])


def _expanded_shape(input, *args, size=_MISSING, implicit=False):
    src = _layout_shape(input)
    shape = _dimensions(args, size)
    diff = len(shape) - len(src)
    require(type(implicit) is bool and diff >= 0 and len(shape) <= _MAX_RANK and
            all(type(n) is int and (n == -1 or 0 < n <= _MAX_ELEMENTS) for n in shape)
            and -1 not in shape[:diff], "Invalid expand dimensions")
    src = (1,)*diff + src
    shape = tuple(n if s == -1 else s for n,s in zip(src, shape))
    require(all(n == 1 or n == s for n,s in zip(src, shape)) and prod(shape) <= _MAX_ELEMENTS,
            "Invalid or oversized expand")
    return shape


def _expand_to(d, input, shape):
    if len(shape) > 4:
        src = (1,)*(len(shape)-len(input.shape)) + tuple(input.shape)
        return _repeat(d, input, tuple(s//n for n,s in zip(src, shape)), pad=False)
    return d.expand(input, shape)


def binary_expand_as(d, input, other):
    # The other operand supplies the requested shape in the very next binary
    # operation. Validate expand_as even when the kernel can do it directly.
    shape = _expanded_shape(input, _layout_shape(other))
    return input if len(shape) <= 4 else _expand_to(d, input, shape)


@dataclass(frozen=True)
class _ExpandedKV:
    """Private expand followed by a single reshape into the SDPA K or V slot."""
    device: object
    data: object
    shape: tuple

    def reshape(self, *target):
        # The only valid collapse joins heads and their adjacent repeat axis.
        # Any other layout must retain the original broadcast and reshape.
        s = self.shape
        if len(s) >= 4:
            dest = (*s[:-4], s[-4]*s[-3], *s[-2:])
            if (tuple(self.data.shape) == (*s[:-3], 1, *s[-2:]) and len(target)==len(dest)
                    and target.count(-1)<=1 and all(type(n) is int and n in (-1,t)
                                                 for n,t in zip(target,dest))):
                view = self.data.reshape(*s[:-3], *s[-2:])
                return Interleave.plan(view, s[-3], dim=-3)
        return _expand_to(self.device, self.data, s).reshape(*target)


def private_expand(d, collapse):
    def plan(input, *args, **kwargs):
        shape = _expanded_shape(input, *args, **kwargs)
        if collapse:
            return _ExpandedKV(d, input, shape)
        if len(shape) >= 3 and tuple(input.shape) == (*shape[:-3], 1, *shape[-2:]):
            return Interleave.plan(input, shape[-3], dim=-3)
        return _expand_to(d, input, shape)
    return plan


def _can_group(query,key,value):
    q,k,v=tuple(query.shape),key.shape,value.shape
    return (len(q)==len(k)==len(v)>=3 and key.dim==value.dim==len(q)-3 and
            key.copies==value.copies and k[:-2]==v[:-2] and q[:-3]==k[:-3] and
            q[-3]==k[-3]*key.copies)


def _nearest(d,input,size=None,scale_factor=None,mode='nearest',align_corners=None,
             recompute_scale_factor=None,antialias=False):
    shape=_layout_shape(input)
    require(3<=len(shape)<=5 and mode in ('nearest','nearest-exact') and
            align_corners is None and antialias is False, "Expected nearest interpolation in 1D, 2D or 3D")
    require((size is None)!=(scale_factor is None) and
            (recompute_scale_factor is None or type(recompute_scale_factor) is bool)
            and not (size is not None and recompute_scale_factor), "Choose size or scale_factor")
    spatial=shape[2:]
    spec=scale_factor if size is None else size
    spec=tuple(spec) if isinstance(spec,(tuple,list)) else (spec,)*len(spatial)
    require(len(spec)==len(spatial), "Interpolation rank mismatch")
    if size is not None:
        require(all(type(s) is int and s>0 and s%n==0 for n,s in zip(spatial,spec)),
                "Interpolation needs an exact integer enlargement")
        spec=tuple(s//n for n,s in zip(spatial,spec))
    # Larger ratios can round a nearest-neighbor source coordinate down
    # in PyTorch (e.g. scale 41). Only accept the exact repetition range.
    require(all(type(k) in (float,int) and 1<=k<=16 and int(k)==k for k in spec),
            "Nearest interpolation requires integer factors 1 to 16")
    scales=tuple(map(int,spec))
    require(all(n*k<=1<<20 for n,k in zip(spatial,scales)) and prod(shape)*prod(scales)<=_MAX_ELEMENTS,
            "Interpolation exceeds the spatial or 1 GiB tensor limit")
    if len(spatial)==1:
        return Interleave.plan(input,scales[0],2).materialize(d)
    if len(spatial)==3 and scales[0]!=1:
        input=Interleave.plan(input,scales[0],2).materialize(d)
    # Expand both row and column repetitions together, with no temporary
    # full-width image. Collapse all batch, channel and frame dimensions.
    h,w=input.shape[-2:]
    fh,fw=scales[-2:]
    if fh==fw==1:
        return input
    rows=prod(input.shape[:-1])
    out=d.expand(input.reshape(rows,1,w,1),(rows,fh,w,fw))
    return out.reshape(*input.shape[:-2],h*fh,w*fw)


def _permute(d, x, dims):
    shape=_layout_shape(x)
    rank=len(shape)
    require(isinstance(dims,(tuple,list)) and len(dims)==rank, "Permutation rank mismatch")
    order=tuple(axis(i,rank) for i in dims)
    require(len(set(order))==rank, "Repeated permutation axis")
    if rank<=4:
        return d.transpose(x,order)
    # Collapse singleton axes and axes which stay next to each other in
    # both layouts. A five-axis video permutation often fits one transpose.
    target=tuple(shape[i] for i in order)
    axes=[i for i,n in enumerate(shape) if n!=1]
    order=tuple(axes.index(i) for i in order if shape[i]!=1)
    shape=tuple(shape[i] for i in axes)
    rank=len(shape)
    starts=[t for i,t in enumerate(order) if i==0 or order[i-1]+1!=t]
    if len(starts)<=1:
        return x.reshape(*target)
    if len(starts)<=4:
        cuts=sorted(starts)+[rank]
        flat=tuple(prod(shape[i:j]) for i,j in zip(cuts,cuts[1:]))
        x=d.transpose(x.reshape(*flat),tuple(cuts.index(i) for i in starts))
        return x.reshape(*target)
    # Irregular orders need several moves. Swap entire adjacent runs
    # using rank-four device transposes, never one call per frame.
    current=list(range(rank))
    for i,dim in enumerate(order):
        j=current.index(dim)
        if i==j:
            continue
        end=j+1
        while end<rank and current[end]==order[i+end-j]:
            end+=1
        a,b,c,e=(prod(shape[t] for t in block) for block in
                 (current[:i],current[i:j],current[j:end],current[end:]))
        x=d.transpose(x.reshape(a,b,c,e),(0,2,1,3))
        current[i:end]=current[j:end]+current[i:j]
    return x.reshape(*target)


def _pixels(d, x, factor, *, inverse):
    shape=_layout_shape(x)
    require(len(shape)>=3 and type(factor) is int and 0<factor<=_MAX_ELEMENTS, "Invalid pixel shuffle rank or factor")
    leading=shape[:-3]
    c,h,w=shape[-3:]
    r=factor
    if r==1:
        return x
    # Split the channel index into (channel, row offset, column
    # offset). The inverse performs the same two swaps in reverse order.
    if inverse:
        require(h%r==w%r==0, "PixelUnshuffle needs both spatial sizes divisible by the factor")
        b=prod(leading)*c
        x=d.transpose(x.reshape(b*h,w//r,r),(0,2,1))
        x=d.transpose(x.reshape(b,h//r,r*r,w//r),(0,2,1,3))
        return x.reshape(*leading,c*r*r,h//r,w//r)
    require(c%(r*r)==0, "PixelShuffle needs channels divisible by the squared factor")
    b=prod(leading)*(c//(r*r))
    x=d.transpose(x.reshape(b,r*r,h,w),(0,2,1,3))
    x=d.transpose(x.reshape(b*h*r,r,w),(0,2,1))
    return x.reshape(*leading,c//(r*r),h*r,w*r)


def sdpa(d, query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, *,
         scale=None, enable_gqa=False, causal_mask=None):
    require(dropout_p==0 and (not is_causal or attn_mask is None),
            "Inference attention requires no dropout and at most one mask")
    a,b,c=map(lambda t:t.shape,(query,key,value))
    require(min(len(a),len(b),len(c))>=2 and a[-1]==b[-1] and b[-2]==c[-2],
            "Invalid attention layouts")
    m,k,n,v=a[-2],a[-1],b[-2],c[-1]
    scale=k**-.5 if scale is None else float(scale)
    require(isfinite(scale), "Nonfinite attention scale")
    if enable_gqa:
        require(len(a)>=3 and len(b)>=3 and len(c)>=3 and a[:-3]==b[:-3]==c[:-3]
                and b[-3]==c[-3] and a[-3]%b[-3]==0, "GQA requires one KV head per query group")
        batch=a[:-2]
        groups=a[-3]//b[-3]
    else:
        batch=broadcast(broadcast(a[:-2], b[:-2]),c[:-2])
        groups=1
        def align(t):
            return t if t.shape[:-2]==batch else d.expand(t,(*batch,*t.shape[-2:]))
        query,key,value=map(align,(query,key,value))
    # Combine adjacent query heads into the row dimension. This avoids
    # replicating the entire K/V history for each query head in a group.
    outer=prod(batch)//groups
    scores=d.bmm(query.reshape(outer,groups*m,k),key.reshape(outer,n,k),True)
    scores=d.scale(scores,scale).reshape(*batch,m,n)
    if is_causal:
        scores=d.add(scores,(causal_mask or d.causal_mask)(m,n))
    elif attn_mask is not None:
        if isinstance(attn_mask,BooleanMask):
            attn_mask=d.mask_bias(attn_mask.data,True)
        require(broadcast(scores.shape,attn_mask.shape)==scores.shape,"Invalid attention mask broadcast")
        scores=d.add(scores,attn_mask)
    probabilities=d.masked_softmax(scores) if is_causal or attn_mask is not None else d.softmax(scores)
    out=d.bmm(probabilities.reshape(outer,groups*m,n),value.reshape(outer,n,v))
    return out.reshape(*batch,m,v)


def extend(d, funcs, methods, causal_mask=None):
    def guard(condition,message):
        require(isinstance(condition,bool) and condition, str(message))

    def equal(a,b):
        require(isinstance(a,(int,tuple)) and isinstance(b,(int,tuple)),
                "Equality is restricted to shape checks")
        return a==b

    def matmul(input, other):
        a,b=input.shape,other.shape
        require(a and b and a[-1]==b[-2 if len(b)>1 else -1], "MatMul dimensions")
        vec_a,vec_b=len(a)==1,len(b)==1
        m,k,n=1 if vec_a else a[-2],a[-1],1 if vec_b else b[-1]
        batch=broadcast(a[:-2],b[:-2])
        dest=(*batch,*(() if vec_a else (m,)),*(() if vec_b else (n,)))
        require(dest, "Scalar dot product unsupported")
        if vec_b:
            out=d.linear(input,other.reshape(1,k))
        elif len(b)==2:
            out=d.linear(input,d.transpose(other,(1,0)))
        else:
            def flat(x,rows,cols):
                shape=(*batch,rows,cols)
                if x.shape!=shape:x=d.expand(x,shape)
                return x.reshape(prod(batch),rows,cols)
            out=d.bmm(flat(input,m,k),flat(other,k,n))
        return out.reshape(*dest)

    def add(input, other, *, alpha=1):
        if isinstance(input,(float,int,tuple)) and isinstance(other,(float,int,tuple)):
            return input+other*alpha
        if isinstance(other,(float,int)):return d.scale(input,1.,alpha*other)
        if isinstance(input,(float,int)):return d.scale(other,alpha,input)
        return d.add(input,other if alpha==1 else d.scale(other,alpha))

    def sub(input, other, *, alpha=1):
        if isinstance(input,(int,float)):
            if isinstance(other,(int,float)):return input-other*alpha
            return d.scale(other,-alpha,input)
        if isinstance(other,(int,float)):return d.scale(input,1.,-alpha*other)
        return d.sub(input,other if alpha==1 else d.scale(other,alpha))

    def mul(input, other):
        if isinstance(input,(int,float,tuple)) and isinstance(other,(int,float,tuple)):
            return input*other
        if isinstance(input,(int,float)):input,other=other,input
        if isinstance(other,(int,float)):return d.scale(input,other)
        return d.mul(input,other)

    def div(input, other, *, rounding_mode=None):
        require(rounding_mode is None,"Rounded division unsupported")
        if isinstance(other,(int,float)):
            require(other!=0,"Division by zero")
            return input/other if isinstance(input,(int,float)) else d.scale(input,1./other)
        if isinstance(input,(int,float)):input=d.full(other.shape,input)
        return d.div(input,other)

    def integer_div(a,b):
        require(type(a) is int and type(b) is int,"Floor division only supports dimensions")
        return a//b

    def power(input, exponent):
        if isinstance(input,(int,float)) and isinstance(exponent,(int,float)):
            return input**exponent
        if exponent==2:return d.square(input)
        if exponent==.5:return d.sqrt(input)
        if exponent==-.5:return d.rsqrt(input)
        if exponent==-1:return div(1.,input)
        raise ValueError("Only square, square root, reciprocal and rsqrt supported")

    def expand(input,*args,size=_MISSING,implicit=False):
        return _expand_to(d,input,_expanded_shape(input,*args,size=size,implicit=implicit))

    def reshape_as(input,other):
        shape=_shape(other)
        require(prod(shape)==prod(_layout_shape(input)), "reshape_as size mismatch")
        return input.reshape(*shape)

    def repeat(input,*args,repeats=_MISSING):
        return _repeat(d,input,_dimensions(args,repeats),pad=False)

    def tile(input,*args,dims=_MISSING):
        return _repeat(d,input,_dimensions(args,dims),pad=True)

    def repeat_interleave(input,repeats,dim=None,*,output_size=None):
        return Interleave.plan(input,repeats,dim,output_size=output_size).materialize(d)

    def movedim(input,source,destination):
        rank=len(_layout_shape(input))
        if type(source) is int and type(destination) is int:
            source,destination=(source,),(destination,)
        require(isinstance(source,(tuple,list)) and isinstance(destination,(tuple,list))
                and len(source)==len(destination)<=rank,"Expected equal-length axis lists")
        src=tuple(axis(i,rank) for i in source)
        dst=tuple(axis(i,rank) for i in destination)
        require(len(set(src))==len(set(dst))==len(src), "Repeated movedim axis")
        order=[i for i in range(rank) if i not in src]
        for target,origin in sorted(zip(dst,src)):
            order.insert(target,origin)
        return _permute(d,input,order)

    def unflatten(input,dim,sizes):
        shape=_layout_shape(input)
        i=axis(dim,len(shape))
        require(isinstance(sizes,(tuple,list)) and 0<len(sizes)<=_MAX_RANK+1-len(shape) and
                all(type(s) is int and (s==-1 or 0<s<=shape[i]) for s in sizes) and sizes.count(-1)<=1,
                "Expected positive unflatten sizes with at most one inferred dimension")
        known=prod(s for s in sizes if s!=-1)
        require(shape[i]%known==0 and (-1 in sizes or known==shape[i]), "Unflatten sizes do not match the axis")
        target=tuple(shape[i]//known if s==-1 else s for s in sizes)
        return input.reshape(*shape[:i],*target,*shape[i+1:])

    def squeeze(input, dim=None):
        rank=len(input.shape)
        axes=range(rank) if dim is None else [axis(i,rank)for i in shape_tuple((dim,))]
        require(len(axes)==len(set(axes)),"Duplicate squeeze axis")
        target=tuple(x for i,x in enumerate(input.shape) if i not in axes or x!=1)
        require(target,"Scalar squeeze unsupported")
        return input.reshape(*target)

    def getitem(x, index):
        if isinstance(x,(tuple,list,dict)):return x[index]
        if isinstance(x,BooleanMask):return BooleanMask(getitem(x.data,index))
        idx=list(index if isinstance(index,tuple) else (index,))
        require(all(i is None or i is Ellipsis or type(i) is int or isinstance(i,slice) for i in idx),
                "Advanced tensor indices unsupported")
        used=sum(i is not None and i is not Ellipsis for i in idx)
        rank=len(x.shape)
        require(idx.count(Ellipsis)<=1 and used<=rank,"Too many indices")
        if Ellipsis in idx:
            j=idx.index(Ellipsis)
            idx[j:j+1]=[slice(None)]*(rank-used)
        else:idx.extend([slice(None)]*(rank-used))
        dim=0
        out=[]
        for item in idx:
            if item is None:
                out.append(1)
                continue
            n=x.shape[dim]
            if type(item) is int:
                require(-n<=item<n,"Index out of range")
                x=d.slice(x,dim,item%n,item%n+1)
            else:
                start,end,step=item.indices(n)
                require(step>0 and start<end,"Only positive nonempty slices supported")
                if step==1:
                    if start or end<n:x=d.slice(x,dim,start,end)
                else:
                    require(n%step==0 and start<step and end==n,"Expected a regular strided slice")
                    shape=tuple(x.shape)
                    t=x.reshape(*shape[:dim],n//step,step,*shape[dim+1:])
                    x=d.slice(t,dim+1,start,start+1).reshape(*shape[:dim],n//step,*shape[dim+1:])
                out.append(x.shape[dim])
            dim+=1
        require(out,"Scalar indexing unsupported")
        return x.reshape(*out)

    def split(tensor,split_size_or_sections,dim=0):
        shape=_layout_shape(tensor)
        dim=axis(dim,len(shape))
        n=shape[dim]
        sizes=split_size_or_sections
        if type(sizes) is int:
            require(sizes>0,"Expected a positive split size")
            sizes=[min(n-i,sizes)for i in range(0,n,sizes)]
        require(isinstance(sizes,(tuple,list)) and all(type(i) is int and i>0 for i in sizes)
                and sum(sizes)==n,"Split sizes must cover the dimension")
        start=0
        parts=[]
        for s in sizes:
            parts.append(d.slice(tensor,dim,start,start+s))
            start+=s
        return tuple(parts)

    def split_with_sizes(input,split_sizes,dim=0):
        require(isinstance(split_sizes,(tuple,list)), "Expected split size list")
        return split(input,split_sizes,dim)

    def tensor_split(input,*args,dim=_MISSING,sections=_MISSING,indices=_MISSING):
        shape=_layout_shape(input)
        require(len(args)<=2 and (len(args)<2 or dim is _MISSING), "Invalid tensor_split arguments")
        if len(args)==2:
            dim=args[1]
        dim=axis(0 if dim is _MISSING else dim,len(shape))
        n=shape[dim]
        spec=args[0] if args else _MISSING
        require(sum(v is not _MISSING for v in (spec,sections,indices))==1, "Expected one split specification")
        if sections is not _MISSING:
            require(type(sections) is int, "Expected integer sections")
            spec=sections
        if indices is not _MISSING:
            require(isinstance(indices,(tuple,list)), "Expected split indices")
            spec=indices
        if type(spec) is int:
            require(0<spec<=min(n,4096), "Expected up to 4096 nonempty tensor_split sections")
            width,extra=divmod(n,spec)
            sizes=[width+1]*extra+[width]*(spec-extra)
        else:
            require(isinstance(spec,(tuple,list)) and len(spec)<4096 and all(type(i) is int for i in spec),
                    "Expected fewer than 4096 integer split indices")
            ends=[0,*(i+n if i<0 else i for i in spec),n]
            sizes=[b-a for a,b in zip(ends,ends[1:])]
        return split(input,sizes,dim)

    def chunk(input,chunks,dim=0):
        require(type(chunks) is int and chunks>0,"Invalid chunk count")
        return split(input,(input.shape[dim]+chunks-1)//chunks,dim)

    def unbind(input,dim=0):
        return tuple(squeeze(t,dim) for t in split(input,1,dim))

    def stack(tensors,dim=0):
        require(tensors and all(x.shape==tensors[0].shape for x in tensors),"Stack shape mismatch")
        dim=axis(dim,len(tensors[0].shape)+1)
        return d.concat([funcs[torch.unsqueeze](x,dim)for x in tensors],dim)

    def reduction(name):
        def reduce(input,dim=None,keepdim=False,*,dtype=None):
            require(dtype in (None,torch.float32),"Only FP32 reductions")
            rank=len(input.shape)
            dims=shape_tuple((dim,)) if dim is not None else tuple(range(rank))
            dims=tuple(axis(i,rank) for i in dims) or tuple(range(rank))
            require(len(set(dims))==len(dims),"Repeated reduction axis")
            if len(dims)==rank and not keepdim:
                return getattr(d,name)(input.reshape(-1),0,False)
            for i in sorted(dims,reverse=True):
                input=getattr(d,name)(input,i,keepdim)
            return input
        return reduce

    def rms(input,normalized_shape,weight=None,eps=None):
        x,w,_ = norm_rows(input,normalized_shape,weight)
        if w is None:
            w=d.full(x.shape[-1:],1.)
        y=d.rms_norm(x,w,torch.finfo(torch.float32).eps if eps is None else eps)
        return y if x is input else y.reshape(*input.shape)

    def vector_norm(input,ord=2,dim=None,keepdim=False,*,dtype=None,out=None):
        require(out is None and type(ord) in (int,float) and ord in (1,2,float("inf"),-float("inf"))
                and type(keepdim) is bool, "Expected a vector norm of order 1, 2 or ±infinity")
        if ord == 2:
            return d.sqrt(reduction("sum")(d.square(input),dim,keepdim,dtype=dtype))
        name = "sum" if ord==1 else ("amax" if ord>0 else "amin")
        return reduction(name)(d.abs(input),dim,keepdim,dtype=dtype)

    def norm(input,p="fro",dim=None,keepdim=False,out=None,dtype=None):
        if p == "fro":
            require(dim is None or len(shape_tuple((dim,)))<=2, "Frobenius norm needs at most two axes")
            p = 2
        return vector_norm(input,p,dim,keepdim,dtype=dtype,out=out)

    def normalize(input,p=2.,dim=1,eps=1e-12,out=None):
        require(out is None and type(eps) in (int,float) and isfinite(eps) and eps > 0,
                "Expected normalization with positive epsilon and no out buffer")
        denom = clamp(vector_norm(input,p,dim,True),min=eps)
        if len(input.shape)>4:
            denom = _expand_to(d,denom,input.shape)
        return d.div(input,denom)

    def glu(input,dim=-1):
        i = axis(dim,len(_layout_shape(input)))
        n = input.shape[i]
        require(n%2 == 0, "GLU needs an even split")
        return d.mul(d.slice(input,i,0,n//2),d.sigmoid(d.slice(input,i,n//2,n)))

    def embedding(input,weight,padding_idx=None,max_norm=None,norm_type=2.,scale_grad_by_freq=False,sparse=False):
        require(max_norm is None,"Embedding max_norm changes the weights")
        if padding_idx is not None:
            require(-weight.shape[0]<=padding_idx<weight.shape[0],"Invalid embedding padding")
        return d.lookup(weight,input)

    def attention(query,key,value,attn_mask=None,dropout_p=0.,is_causal=False,*,scale=None,enable_gqa=False):
        if (isinstance(key,Interleave) and isinstance(value,Interleave)
                and not enable_gqa and _can_group(query,key,value)):
            key,value,enable_gqa=key.data,value.data,True
        else:
            if isinstance(key,Interleave):
                key=key.materialize(d)
            if isinstance(value,Interleave):
                value=value.materialize(d)
        return sdpa(d,query,key,value,attn_mask,dropout_p,is_causal,scale=scale,
                    enable_gqa=enable_gqa,causal_mask=causal_mask)

    def interpolate(*args,**kwargs):
        return _nearest(d,*args,**kwargs)

    def batchnorm(input,running_mean,running_var,weight=None,bias=None,
                  training=False,momentum=.1,eps=1e-5):
        require(not training and running_mean is not None and running_var is not None,
                "BatchNorm requires frozen running statistics")
        require(len(input.shape)>=2 and running_mean.shape==running_var.shape==input.shape[1:2],
                "BatchNorm channels")
        gain=d.rsqrt(d.scale(running_var,1.,eps))
        if weight is not None:gain=d.mul(gain,weight)
        shift=d.scale(d.mul(running_mean,gain),-1.)
        if bias is not None:shift=d.add(shift,bias)
        shape=(1,input.shape[1])+(1,)*(len(input.shape)-2)
        return d.add(d.mul(input,gain.reshape(*shape)),shift.reshape(*shape))

    def maxpool(input,kernel_size,stride=None,padding=0,dilation=1,ceil_mode=False,return_indices=False):
        require(pair(dilation)==(1,1) and not ceil_mode and not return_indices,"Unsupported MaxPool2d options")
        return d.pool2d(input,pair(kernel_size),pair(kernel_size if stride is None else stride),pair(padding),True)

    def avgpool(input,kernel_size,stride=None,padding=0,ceil_mode=False,count_include_pad=True,divisor_override=None):
        require(not ceil_mode and divisor_override is None,"Unsupported AvgPool2d options")
        return d.pool2d(input,pair(kernel_size),pair(kernel_size if stride is None else stride),pair(padding),False,count_include_pad)

    def adaptive(input,output_size):
        return d.adaptive_avg(input,*pair(output_size))

    def clamp(input,min=None,max=None):
        require(min is not None or max is not None,"Expected clipping limit")
        return d.clip(input,-torch.finfo(torch.float32).max if min is None else min,
                      torch.finfo(torch.float32).max if max is None else max)

    def inplace_guard(input,inplace=False):
        require(not inplace,"In-place activation unsupported")
        return input

    def gelu(input,*,approximate='none'):
        require(approximate in ('none','tanh'),"Invalid GELU mode")
        return d.gelu(input) if approximate=='none' else d.gelu_tanh(input)

    def softmax(input,dim=None,_stacklevel=3,dtype=None):
        rank=len(input.shape)
        require(dtype in (None,torch.float32) and dim is not None,"Expected FP32 softmax and explicit dim")
        i=axis(dim,rank)
        if i==rank-1:return d.masked_softmax(input)
        perm=list(range(rank))
        perm[i],perm[-1]=perm[-1],perm[i]
        return d.transpose(d.masked_softmax(d.transpose(input,perm)),perm)

    def softmax_public(input,dim,dtype=None):
        return softmax(input,dim,dtype=dtype)

    def transpose(input,dim0,dim1):
        rank=len(_layout_shape(input))
        i,j=axis(dim0,rank),axis(dim1,rank)
        order=list(range(rank))
        order[i],order[j]=order[j],order[i]
        return _permute(d,input,order)

    def attr(x,name):
        if name=='shape':return x.shape
        if name=='ndim':return len(x.shape)
        if name=='T':return _permute(d,x,tuple(reversed(range(len(x.shape)))))
        if name=='mT':return transpose(x,-1,-2)
        raise ValueError(f"Unsupported tensor attribute {name}")

    def unary(name):
        def call(input):
            return getattr(d,name)(input)
        return call
    for name in ('sqrt','rsqrt','sin','cos','square','log','exp','abs','erf','tanh'):
        funcs[getattr(torch,name)]=methods[name]=unary(name)
    for name in ('mean','sum','amax','amin'):
        funcs[getattr(torch,name)]=methods[name]=reduction(name)
    funcs.update({
        torch._assert:guard,operator.eq:equal,
        operator.getitem:getitem,getattr:attr,operator.matmul:matmul,torch.matmul:matmul,
        torch.sub:sub,operator.sub:sub,torch.add:add,operator.add:add,torch.mul:mul,operator.mul:mul,
        operator.truediv:div,torch.div:div,torch.true_divide:div,operator.floordiv:integer_div,
        operator.neg:lambda x:mul(x,-1),torch.neg:lambda input:mul(input,-1),
        operator.pow:power,torch.pow:power,torch.stack:stack,torch.squeeze:squeeze,
        torch.tile:lambda input,dims:_repeat(d,input,dims,pad=True),torch.repeat_interleave:repeat_interleave,
        torch.permute:lambda input,dims:_permute(d,input,dims),torch.transpose:transpose,
        torch.movedim:movedim,torch.moveaxis:movedim,torch.swapdims:transpose,
        torch.swapaxes:lambda input,axis0,axis1:transpose(input,axis0,axis1),
        torch.unflatten:unflatten,torch.tensor_split:tensor_split,torch.split_with_sizes:split_with_sizes,
        F.pixel_shuffle:lambda input,upscale_factor:_pixels(d,input,upscale_factor,inverse=False),
        F.pixel_unshuffle:lambda input,downscale_factor:_pixels(d,input,downscale_factor,inverse=True),
        F.interpolate:interpolate,
        torch.split:split,torch.chunk:chunk,torch.unbind:unbind,torch.clamp:clamp,torch.clip:clamp,
        F.batch_norm:batchnorm,F.max_pool2d:maxpool,F.avg_pool2d:avgpool,F.adaptive_avg_pool2d:adaptive,
        F.embedding:embedding,F.rms_norm:rms,torch.rms_norm:rms,F.scaled_dot_product_attention:attention,
        F.glu:glu, F.normalize:normalize, torch.linalg.vector_norm:vector_norm, torch.norm:norm,
        torch.clamp_min:lambda input,min:clamp(input,min=min),
        torch.clamp_max:lambda input,max:clamp(input,max=max),
        F.gelu:gelu,F.softmax:softmax,torch.softmax:softmax_public,
        F.relu6:lambda input,inplace=False:d.clip(inplace_guard(input,inplace),0.,6.),
        F.leaky_relu:lambda input,negative_slope=.01,inplace=False:d.leaky_relu(inplace_guard(input,inplace),negative_slope),
        F.hardsigmoid:lambda input,inplace=False:d.clip(d.scale(inplace_guard(input,inplace),1/6,.5),0.,1.),
        F.hardswish:lambda input,inplace=False:d.mul(input,funcs[F.hardsigmoid](input,inplace)),
    })
    methods.update({'sub':sub,'add':add,'mul':mul,'div':div,'matmul':matmul,'neg':funcs[torch.neg],
                    'pow':power,'expand':expand,'expand_as':lambda x,other:expand(x,_shape(other)),
                    'tile':tile,'repeat':repeat,'repeat_interleave':repeat_interleave,
                    'permute':lambda x,*args,dims=_MISSING:_permute(d,x,_dimensions(args,dims)),
                    'transpose':transpose,'swapdims':transpose,'swapaxes':funcs[torch.swapaxes],
                    'movedim':movedim,'moveaxis':movedim,'unflatten':unflatten,
                    'split':lambda x,split_size,dim=0:split(x,split_size,dim),
                    'split_with_sizes':split_with_sizes,'tensor_split':tensor_split,
                    'chunk':chunk,'unbind':unbind,'squeeze':squeeze,
                    'dim':lambda x:len(x.shape),'numel':lambda x:prod(x.shape),
                    'reshape_as':reshape_as,'view_as':reshape_as,
                    'norm':norm,'clamp_min':funcs[torch.clamp_min],'clamp_max':funcs[torch.clamp_max],
                    'clamp':clamp,'clip':clamp,'softmax':softmax_public})
