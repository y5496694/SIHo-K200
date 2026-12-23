#!/usr/bin/env python3
"""Calculate per-PD HBM demand offline for the 64-layer dense KL1 runner."""
import argparse
import json
from pathlib import Path

if __package__:
    from .index import MODEL,read_index
else:
    from index import MODEL,read_index

MIB=1<<20


def compressed_limit(mtp,cache_prefix,q8=False):
    if q8:
        return 12288 if mtp and cache_prefix else 16384
    if mtp:
        return 8192 if cache_prefix else 9216
    return 12288 if cache_prefix else 14336


def aligned(x):
    return (x+255)&~255


def estimate(tensors,context,split,tp,batch=None,tp_query=False,mtp=0,cache_prefix=False,tp_attention=False,
             prefill_batch=None,parallel_kv=False,tp_gdn=False,kv_bf16=False,kv_q8=False):
    if batch is None:
        batch=8 if tp else 1
    limit=4096 if tp_query else 2048
    if kv_bf16 and kv_q8:
        raise ValueError('select one KV format')
    compact=kv_bf16 or kv_q8
    if compact:
        if not (tp_query and tp_attention and tp_gdn and parallel_kv):
            raise ValueError('compact KV requires split query, attention, GDN and parallel KV')
        limit=compressed_limit(mtp,cache_prefix,kv_q8)
        if 0<mtp<=3 and cache_prefix and (prefill_batch or batch)>64:
            limit=11264 if kv_q8 else 7168
    if not 32<=context<=limit or not 1<=split<64 or not 1<=batch<=16:
        raise ValueError('context, split or batch outside supported range')
    draft_bf16=kv_q8 and bool(mtp) and context>14336
    if len(tensors)!=755:
        raise ValueError('expected 755 tensors')
    if tp_query and not (tp and split==32 and batch<=8 and tensors['output.weight']['type']=='Q4_0'):
        raise ValueError('unsupported query split')
    if tp_attention and not tp_query:
        raise ValueError('split attention requires TP query')
    if tp_gdn and not tp_query:
        raise ValueError('split GDN requires TP query')
    if parallel_kv and not tp_attention:
        raise ValueError('parallel KV requires split attention')
    if prefill_batch is not None and prefill_batch!=batch:
        if not (batch==8 and tp_attention and prefill_batch in (64,128) and prefill_batch<=context):
            raise ValueError('invalid prefill block')
        batch=prefill_batch
    result=[]
    for i in range(2):
        result.append(dict(pd=i,weights=0,kv=0,recurrent=0,
                           workspace=4*batch*(5120*3+16384+1024*2+6144+17408*2)+
                           (248320*4+2048 if i else 0)))
    for name,t in tensors.items():
        # HBM matrix storage follows the station's q4-common-pack.h and q6-k.inc.
        if name.startswith('blk.'):
            layer=int(name.split('.')[1])
            device=int(layer>=split)
        else:
            device=int(name.startswith('output'))
        if name=='token_embd.weight':
            size=t['bytes']
        elif t['type']=='Q4_0':
            k,n=t['shape']
            if name=='output.weight':
                size=(k*n if tp_query else 8*k*aligned(n//8))*9//16
            else:
                size=k*aligned(n)*9//16
        elif t['type']=='Q6_K' and name=='output.weight':
            k,n=t['shape']
            size=k*n*5//4
        elif t['type']=='F32':
            size=t['bytes']
        else:
            raise ValueError('unsupported tensor '+name)
        if tp_query and name.endswith('.ssm_beta_alpha.weight'):
            # Padded from 96 (standalone 256) to 512 as part of QKV.
            size=5120*512*9//16
        split_q=tp_query and name.endswith(('.attn_q.weight','.attn_qkv_gate.weight'))
        if (tp and '.ffn_' in name) or split_q or (tp_query and name in ('token_embd.weight','output.weight')):
            for pd in result:
                pd['weights']+=aligned(size//2)
        else:
            result[device]['weights']+=aligned(size)
    if tp_query:
        if tp_gdn:
            for pd in result:
                pd['weights']+=24*(128*4+2*256)  # Extra norm, bias and decay
        if tp_attention:
            # Each PD keeps 16 half caches in place of 8 full ones.
            # Only 8 extra pairs of 256-element norm weights are needed.
            for pd in result:
                pd['weights']+=8*2*256*4
                # The last time-pair is padded for odd KV capacities.
                pd['kv']+=(context%2)*16*1024*4
        result[0]['workspace']+=aligned(2880*batch)+aligned(124160*4)+2048
        result[1]['workspace']+=2048-aligned(124160*4)
        if mtp and context>2048:
            # Offset the ninth attention cache, packed draft K/V, and
            # the different layouts of split and local recurrent layers.
            shift=17408 if tp_gdn else 15872
            if compact and context>4096:
                shift+=((context-4096)*64//45//32)*32
                if draft_bf16:
                    shift-=((context-128)*32//45//32)*32
            result[0]['weights']+=shift*2880
            result[1]['weights']-=shift*2880
    for layer in range(64):
        pd=result[int(layer>=split)]
        if layer%4==3:
            pd['kv']+=context*2048*4
        else:
            pd['recurrent']+=(48*128*128+30720)*4
    if compact:
        # All 16 target layers store BF16 or block Q8 pairs. A single expanded
        # FP32 buffer is reused across target layers.
        for pd in result:
            pd['kv']=16*((context+1)//2)*(2304 if kv_q8 else 4096)
            expanded=((context+1)//2)*8192
            if batch>=64:
                expanded=max(0,expanded-27136*batch*4)
                pd['workspace']-=batch*(4096+8704*2)*4
            pd['workspace']+=expanded
    if mtp:
        if not tp_query or mtp not in range(1,8) or (mtp>3 and not tp_gdn) or batch<max(3,mtp+1):
            raise ValueError('MTP requires split Q4, batch >= max(3, depth + 1)')
        # Shared embedding and vocabulary. The MTP layer uses the second
        # device for attention, and splits query and FFN over both devices.
        for i,pd in enumerate(result):
            # Reserve the second score row for paired MTP verification.
            pd['workspace']+=aligned(124160*4)
            if mtp>3:
                journals=49 if compact else 96
                extra_rows=mtp if compact else mtp+3
                pd['recurrent']+=(journals*7168*mtp+48*extra_rows*5120)*4
            else:
                pd['recurrent']+=24*(48*8*3*160+mtp*30720)*4
            pd['weights']+=3*5120*8704*9//16
            pd['weights']+=(8192 if i else 6144)*5120*9//16
        result[1]['weights']+=(10240*5120+6144*5120)*9//16+(5*5120+512)*4
        # Include the optional packed draft K/V pair in the upper bound.
        result[1]['weights']+=2048*5120*9//16
        # Long Q8 MTP only. The serial attention window keeps 128 FP32
        # rows. Each subsequent draft row holds 2048 bfloat16 values.
        result[1]['kv']+=(context+128)*4096 if draft_bf16 else context*2048*4
        result[1]['workspace']+=(3*batch+2)*5120*4
    if cache_prefix:
        if not tp_query:
            raise ValueError('prefix cache requires split Q4_0')
        for pd in result:
            pd['workspace']+=24*(48*128*128+30720)*4
        if mtp:
            result[1]['workspace']+=5120*4
    if parallel_kv:
        for pd in result:
            pd['workspace']+=192*272*4
    if batch>=64:
        # Extra matrix partials allocated by the wide GEMM routines.
        parts,n=(4,8704) if batch==128 else (2,5120)
        for pd in result:
            pd['workspace']+=parts*batch*n*4
    for pd in result:
        pd['total']=sum(pd[k] for k in ('weights','kv','recurrent','workspace'))
        pd['remaining_before_runtime']=8064*MIB-pd['total']
    return result


def plan(path,context=512,split=None,tp=False,batch=None,tp_query=False,mtp=0,cache_prefix=False,
         tp_attention=False,prefill_batch=None,parallel_kv=False,tp_gdn=False,kv_bf16=False,kv_q8=False):
    metadata,header,tensors=read_index(path)
    if metadata['general.architecture']!='qwen35' or metadata['qwen35.block_count']!=64:
        raise ValueError('expected 64-layer qwen35')
    head=tensors['output.weight']['type']
    if split is None:
        split=(39 if tp else 34) if head=='Q6_K' else 32
    if batch is None:
        batch=8 if tp else 1
    return dict(model=path.name,header_bytes=header,file_bytes=path.stat().st_size,
                tensor_count=len(tensors),output_type=head,context=context,split=split,tp_ffn=tp,
                batch=batch,tp_query=tp_query,mtp=mtp,cache_prefix=cache_prefix,
                tp_attention=tp_attention,prefill_batch=prefill_batch or batch,parallel_kv=parallel_kv,tp_gdn=tp_gdn,kv_bf16=kv_bf16,kv_q8=kv_q8,
                pd_bytes=estimate(tensors,context,split,tp,batch,tp_query,mtp,cache_prefix,tp_attention,prefill_batch,parallel_kv,tp_gdn,kv_bf16,kv_q8),
                notes='Excludes native code, quant helper workspaces, driver and allocator overhead.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument('--model',type=Path,default=MODEL)
    cli.add_argument('--context',type=int,default=512)
    cli.add_argument('--batch',type=int)
    cli.add_argument('--split',type=int)
    cli.add_argument('--tp-ffn',action='store_true')
    cli.add_argument('--mtp',type=int,default=0,choices=range(8))
    cli.add_argument('--tp-query',action='store_true')
    cli.add_argument('--cache-prefix',action='store_true')
    cli.add_argument('--tp-attention',action='store_true')
    cli.add_argument('--prefill-batch',type=int,choices=(8,64,128))
    cli.add_argument('--parallel-kv',action='store_true')
    cli.add_argument('--tp-gdn',action='store_true')
    kv=cli.add_mutually_exclusive_group()
    kv.add_argument('--kv-bf16',action='store_true')
    kv.add_argument('--kv-q8',action='store_true')
    args=cli.parse_args()
    print(json.dumps(plan(args.model,args.context,args.split,args.tp_ffn,args.batch,args.tp_query,
                          args.mtp,args.cache_prefix,args.tp_attention,args.prefill_batch,args.parallel_kv,args.tp_gdn,args.kv_bf16,args.kv_q8),indent=2))
