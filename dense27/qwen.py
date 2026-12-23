#!/usr/bin/env python3
"""Qwen3.8-27B local GGUF with resident KL1 weights and optional multi-token prediction."""
from argparse import ArgumentParser,BooleanOptionalAction
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from dense27.index import MODEL,read_index,K200
from dense27 import document
from dense27.snapshot import Snapshot
from dense27.residency import estimate,compressed_limit
from qwen4_runner.qwen import TokenStream,NativeOutput,questions

Q4_MODEL=HERE.parent/'dense_quantize/models/Qwen3.8-27B-K200-Q4_0.gguf'
XRE=Path(os.getenv('XRE',K200/'sdk/xpu-4.33.0'))
MTP_MODEL=MODEL.parent/'mtp-Qwen3.8-27B-Q4_0.gguf'
TP_QUERY_DEFAULT=True
MTP_OPTIONS=tuple(str(i) for i in range(8))+('auto',)
USER_START='<|im_start|>user\n'


def text_prompt(text):
    return (USER_START+text+'<|im_end|>\n'
            '<|im_start|>assistant\n<think>\n\n</think>\n\n')


def arguments(argv=None):
    p=ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('prompt',nargs='?')
    p.add_argument('--document',type=Path,help='Read a UTF-8 text file once and ask questions about it')
    p.add_argument('--document-cache',type=Path,metavar='FILE',
                   help='Save or reopen a private, unencrypted --document checkpoint on the first accepted question. Requires split queries, attention and GDN, --batch 8 and no --chat.')
    p.add_argument('--fast-prefill',action='store_true',
                   help='Use two FP32 partitions on selected 128-row projections. Can change generated text.')
    p.add_argument('--prefill-batch',type=int,choices=(8,64,128),
                   help='Maximum prompt block. Usually 128 with split Q4_0, 64 for large compressed prefix caches with MTP 1-3. Can change text.')
    p.add_argument('--tp-gdn',action=BooleanOptionalAction,default=None,
                   help='Split recurrent heads across the chips (default for split Q4_0)')
    p.add_argument('--parallel-kv',action=BooleanOptionalAction,default=None,
                   help='Split long attention histories across workers. Changes FP32 summation order.')
    model=p.add_mutually_exclusive_group()
    model.add_argument('--model',type=Path,help='Select a local Qwen3.8-27B Q4_0 GGUF')
    model.add_argument('--q6',action='store_true',help='Use the original checkpoint with Q6_K output')
    p.add_argument('--tokens',type=int,help='Reply budget. Defaults to 128 in chat or 32 elsewhere, capped at half the context by default.')
    p.add_argument('--context',type=int,help='Total token budget, up to 4096 with split Q4_0, 14336 with --kv-bf16 --mtp 0 or 16384 with --kv-q8. Prefix and MTP settings may lower these limits.')
    kv=p.add_mutually_exclusive_group()
    kv.add_argument('--kv-q8',action='store_true',help='Quantize the target KV cache in groups of 32. Allows 16384 tokens without prefix caching or with --mtp 0. With MTP above 14336, draft KV after the first 128 tokens uses BF16. Can change text.')
    kv.add_argument('--kv-bf16',action='store_true',help='Store target attention KV in BF16 on the card. Text can change. With MTP and prefix caching, the maximum is 8192.')
    p.add_argument('--local-output',action='store_true',help='Keep attention and GDN output projections on their owner')
    p.add_argument('--tp-attention',action=BooleanOptionalAction,default=None,
                   help='Split attention heads and KV across chips (default for split Q4_0)')
    p.add_argument('--no-compact',action='store_true',help='Exchange FP32 inputs and quantize separately on each chip')
    p.add_argument('--batch',type=int,help='Prompt block size, 1..16. Default 8 with split FFN, otherwise 1. Split queries allow 1..8.')
    p.add_argument('--lookup',action='store_true',help='Verify matching token sequences directly or extend MTP proposals. Requires MTP depth 2 or higher. Can change text.')
    p.add_argument('--mtp',choices=MTP_OPTIONS,
                   help='0 disables drafts. Fixed limits are 1..7. Auto selects up to 5 drafts, or 7 with --lookup and --batch 8. Auto and depths 4+ require split GDN.')
    query=p.add_mutually_exclusive_group()
    query.add_argument('--tp-query',action='store_true',default=None,
                   help='Split query projections, requires Q4_0 head, TP FFN, split 32 and batch up to 8')
    query.add_argument('--no-tp-query',dest='tp_query',action='store_false',default=None)
    p.add_argument('--split',type=int,help='index of first PD1 attention layer')
    p.add_argument('--raw',action='store_true')
    p.add_argument('--interactive',action='store_true',help='Answer independent questions, /quit to stop')
    p.add_argument('--cache-prefix',action='store_true',
                   help='Reuse an exact long token prefix in independent Q4_0 requests. Uses about 75 MiB extra per chip.')
    p.add_argument('--chat',action='store_true',
                   help='Retain conversation state on the card between questions, /reset to clear, /quit to stop')
    p.add_argument('--verbose',action='store_true')
    p.add_argument('--cpu-test',action='store_true',help='Offline CL source replay and FP32 reference dot products')
    ff=p.add_mutually_exclusive_group()
    ff.add_argument('--tp-ffn',action='store_true',default=None,help='Split FFN across both PDs (hardware default)')
    ff.add_argument('--no-tp-ffn',dest='tp_ffn',action='store_false',default=None,help='Run each layer on one PD')
    ff.add_argument('--pair',action='store_true',help='Reuse gate/up activation on each layer')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--json',action='store_true')
    mode.add_argument('--stream',action='store_true')
    a=p.parse_args(argv)
    if a.chat:
        if a.raw or a.cpu_test:
            p.error('--chat cannot be combined with --raw or --cpu-test')
        a.interactive=True
    if a.interactive and not a.json and not a.cpu_test:
        a.stream=True
    if a.prompt is None and not a.interactive:
        p.error('supply a question, --interactive or --chat')
    if a.prompt is not None and not a.prompt.strip():
        p.error('empty question')
    if a.cpu_test and (a.tp_ffn or a.pair):
        p.error('paired and TP transport require hardware')
    if a.tp_ffn is None:
        a.tp_ffn=not (a.pair or a.cpu_test)
    if a.batch is None:
        a.batch=8 if a.tp_ffn else 1
    if not 1<=a.batch<=16 or (a.batch>1 and not (a.tp_ffn or a.cpu_test)):
        p.error('batch must be 1..16, batched hardware prefill requires --tp-ffn')
    if a.model is None:
        a.model=MODEL if a.q6 or not Q4_MODEL.is_file() else Q4_MODEL
    a.model=a.model.expanduser().resolve(strict=True)
    meta,_,tensors=read_index(a.model)
    head=tensors['output.weight']['type']
    if (meta.get('general.architecture')!='qwen35' or meta.get('qwen35.block_count')!=64 or
            meta.get('qwen35.embedding_length')!=5120 or meta.get('qwen35.feed_forward_length')!=17408 or
            meta.get('qwen35.attention.recurrent_layers')!=[True,True,True,False]*16 or
            (a.q6 and head!='Q6_K') or
            len(tensors)!=755 or head not in ('Q6_K','Q4_0')):
        p.error('expected Qwen3.8-27B Q4_0 with Q6_K or Q4_0 vocabulary head')
    default_context=a.context is None
    if default_context:
        a.context=2048 if head=='Q4_0' and a.tp_ffn else 512
        if a.document is not None and a.context==2048 and a.split in (None,32) and a.batch<=8 and a.tp_query is not False:
            a.context=4096
    if a.tokens is None:
        a.tokens=min(128 if a.chat else 32, a.context//2)
    if not 32<=a.context<=(16384 if a.kv_q8 else 14336 if a.kv_bf16 else 4096) or not 0<a.tokens<a.context:
        p.error('invalid context or token budget')
    if a.split is None:
        a.split=(39 if a.tp_ffn else 34) if head=='Q6_K' else 32
    if not 1<=a.split<64:
        p.error('split out of range')
    compatible=a.tp_ffn and not a.cpu_test and a.split==32 and head=='Q4_0' and a.batch<=8
    if a.tp_query is None:
        a.tp_query=TP_QUERY_DEFAULT and compatible
    if a.tp_query and not compatible:
        p.error('--tp-query requires hardware, TP FFN, Q4_0 output, split 32 and batch up to 8')
    if a.tp_attention is None:
        a.tp_attention=a.tp_query
    if a.tp_attention and not a.tp_query:
        p.error('--tp-attention requires split Q4_0')
    if a.tp_gdn is None:
        a.tp_gdn=a.tp_query
    if a.tp_gdn and not a.tp_query:
        p.error('--tp-gdn requires split Q4_0')
    if a.parallel_kv is None:
        a.parallel_kv=a.tp_attention
    if a.parallel_kv and not a.tp_attention:
        p.error('--parallel-kv requires split attention')
    document.configure(p,a)
    if a.document_cache is not None:
        if not (a.document and a.tp_query and a.tp_attention and a.tp_gdn and a.batch==8 and not a.chat):
            p.error('--document-cache requires --document and split attention/GDN with --batch 8, without --chat')
        a.cache_prefix=True
    auto_prefill=a.prefill_batch is None
    if auto_prefill:
        a.prefill_batch=(128 if a.context>=128 and a.batch==8 and a.tp_attention and
                         not a.local_output else a.batch)
    elif (a.batch!=8 or not a.tp_attention or a.local_output or a.prefill_batch>a.context):
        p.error('--prefill-batch requires split attention, --batch 8, split output and enough context')
    if a.fast_prefill and a.prefill_batch!=128:
        p.error('--fast-prefill requires 128-row prefill')
    if a.cache_prefix and (a.chat or (not a.interactive and a.document_cache is None) or not a.tp_query):
        p.error('--cache-prefix requires --interactive and split Q4_0, without --chat')
    if a.mtp is None:
        local_chat=(a.chat and a.tp_query and a.batch>=3 and a.model==Q4_MODEL.resolve()
                    and MTP_MODEL.is_file())
        a.mtp=('auto' if a.tp_gdn and a.batch>=6 else '2') if local_chat or a.lookup else '0'
    a.adaptive=a.mtp=='auto'
    a.mtp=(7 if a.lookup and a.batch==8 else 5) if a.adaptive else int(a.mtp)
    if a.lookup and a.mtp<2:
        p.error('--lookup requires MTP depth 2 or greater')
    if a.mtp>3 and not a.tp_gdn:
        p.error('draft depth above 3 requires --tp-gdn')
    if a.mtp:
        if not a.tp_query or a.batch<max(3,a.mtp+1):
            p.error('--mtp requires a Q4_0 head, --tp-query and batch max(3,depth+1)..8')
        if not MTP_MODEL.is_file():
            p.error(f'--mtp weights missing: {MTP_MODEL}')
    if a.kv_bf16 or a.kv_q8:
        if not (a.tp_attention and a.tp_gdn and a.parallel_kv) or a.no_compact or a.cpu_test:
            p.error('compressed KV requires the K200 split attention, GDN, compact and parallel KV paths')
        limit=compressed_limit(a.mtp,a.cache_prefix,a.kv_q8)
        if a.context>limit:
            p.error(f'--context exceeds {limit} with the selected MTP and cache settings')
        if a.cache_prefix and 0<a.mtp<=3 and a.context>(11264 if a.kv_q8 else 7168):
            if auto_prefill and not a.fast_prefill and a.prefill_batch>64:
                a.prefill_batch=64
            if a.prefill_batch>64:
                p.error('At this length with MTP depths 1-3 and --cache-prefix, use --prefill-batch 64 without --fast-prefill, or --mtp 0.')
    if a.context>2048 and not a.tp_query:
        p.error('context above 2048 requires --tp-query')
    if not a.cpu_test:
        for pd in estimate(tensors,a.context,a.split,a.tp_ffn,a.batch,a.tp_query,a.mtp,a.cache_prefix,
                           a.tp_attention,a.prefill_batch,a.parallel_kv,a.tp_gdn,a.kv_bf16,a.kv_q8):
            if pd['remaining_before_runtime']<(176 if a.kv_bf16 or a.kv_q8 else 144)*(1<<20):
                p.error(f"model and context exceed PD{pd['pd']} capacity, omit --split or reduce --context")
    return a


def main():
    args=arguments()
    env={'PATH':'/usr/bin:/bin','LC_ALL':'C.UTF-8','OMP_NUM_THREADS':'1'}
    if args.cpu_test:
        print('dense27-cpu-source-test (offline)',file=sys.stderr)
        program=HERE/'build/offline'
    else:
        if os.getenv('K200_GUARDED')!='1':
            raise RuntimeError('실기 실행은 ./run -- python3 dense27/qwen.py 를 사용하세요.')
        env['K200_GUARDED']='1'
        env['K200_D27_VOCAB']=os.getenv('K200_D27_VOCAB','2')
        if os.getenv('K200_D27_FFN_ADD','1')=='1':
            env['K200_D27_FFN_ADD']='1'
            if os.getenv('K200_D27_RESNORM','1')=='1':
                env['K200_D27_RESNORM']='1'
        if args.kv_q8:
            env['K200_D27_KV_Q8']='1'
        if args.kv_bf16:
            env['K200_D27_KV_BF16']='1'
        if args.tp_attention:
            env['K200_D27_ATTENTION']='1'
        if args.tp_gdn:
            env['K200_D27_GDN']='1'
            env['K200_D27_GDN_CHAIN']='1'
        if args.tp_ffn and os.getenv('K200_D27_FFN_PANEL','1')=='1':
            env['K200_D27_FFN_PANEL']='1'
        if args.fast_prefill:
            env['D27_SHORT_SUM']='1'
        if args.parallel_kv:
            env['K200_D27_SEGMENTS']='1'
        if args.prefill_batch>args.batch:
            env['K200_D27_PREFILL']=str(args.prefill_batch)
            if args.prefill_batch==128:
                env['KUNLUN_Q4_GEMM_OWNERS']='1'
            if not args.no_compact:
                env['K200_D27_WIDE_COMPACT']='1'
                env['K200_D27_WIDE_PACKET']='1'
        if args.cache_prefix:
            env['K200_DENSE_PREFIX']='1'
            stable=document.stable_header(args)
            if stable is not None:
                env['K200_D27_HEADER_BYTES']=str(len((USER_START+stable).encode('utf-8')))
        if args.tp_query and not args.no_compact:
            env['K200_D27_COMPACT']='1'
        if args.local_output:
            env['K200_DENSE_LOCAL_OUTPUT']='1'
        if args.chat:
            env['K200_DENSE_CHAT']='1'
        if args.lookup:
            env['K200_D27_LOOKUP']='1'
        if args.mtp:
            if args.adaptive:
                env['K200_D27_ADAPTIVE']='1'
            if os.getenv('K200_D27_MTP_CACHE','1')=='1':
                env['K200_D27_MTP_CACHE']='1'
                if os.getenv('K200_D27_KV_ONLY','1')=='1':
                    env['K200_D27_KV_ONLY']='1'
            env['K200_DENSE_MTP']=str(MTP_MODEL.resolve(strict=True))
            env['K200_DENSE_DRAFT']=str(args.mtp)
        program=HERE/'build/strict'
    if args.interactive and not args.json:
        print(f'{args.model.name} 로딩 중... (문맥 {args.context}, MTP {"auto" if args.adaptive else args.mtp})',file=sys.stderr,flush=True)
    deps=subprocess.check_output(['/lib64/ld-linux-x86-64.so.2','--list',program],env=env,text=True)
    if args.cpu_test:
        if 'libxpurt' in deps or 'libkunlun' in deps:
            raise RuntimeError('unexpected offline dependencies')
    else:
        if str(XRE/'lib64/libxpurt.so.1') not in deps:
            raise RuntimeError('vendor XRE not resolved')
    with tempfile.TemporaryDirectory(dir=HERE/'build') as td, Snapshot(args,program,env) as snapshot:
        answer=Path(td)/'answer'
        stats=Path(td)/'stats'
        command=[program,args.model,str(args.tokens),str(args.context),str(args.split),answer,stats,
                 str(int(args.tp_ffn)),str(int(args.pair)),str(int(args.stream))]
        if args.batch!=1 or args.tp_ffn:
            command.append(str(args.batch))
        if args.tp_query:
            command.append('1')
        before=time.monotonic()
        with subprocess.Popen(command,stdin=subprocess.PIPE,env=env,stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,pass_fds=snapshot.fds) as proc:
            logs=NativeOutput(args.verbose)
            logs.read(proc,until='K200_INTERACTIVE_READY')
            startup=time.monotonic()-before+snapshot.open_s
            if args.interactive and not args.json:
                mode='대화를 이어갑니다. 새 대화는 /reset' if args.chat else '질문마다 새로 시작합니다.'
                print(f'준비 완료 ({startup:.1f}초). {mode} 종료하려면 /quit',file=sys.stderr,flush=True)
            first=True
            overflow_hint=('대화는 유지됩니다. 질문을 줄이거나 /reset을 입력하세요.' if args.chat
                           else '저장한 앞부분은 유지됩니다. 질문을 줄여 다시 입력하세요.')
            for question in questions(args.prompt):
                if args.chat and question.strip()=='/reset':
                    first=True
                    proc.stdin.write(b'/reset\n')
                    proc.stdin.flush()
                    if not args.json:
                        print('다음 질문부터 새 대화를 시작합니다.',file=sys.stderr,flush=True)
                    continue
                question=document.question_text(args,question,first)
                prompt=(question if args.raw else text_prompt(question)).encode('utf-8')
                if (args.chat or args.cache_prefix) and len(prompt)>1<<24:
                    if not args.interactive:raise ValueError('question too large')
                    print('질문이 너무 깁니다. '+overflow_hint,
                          file=sys.stderr,flush=True)
                    continue
                stream=TokenStream() if args.stream else None
                begin=time.monotonic()
                proc.stdin.write(str(len(prompt)).encode('ascii')+b'\n'+prompt)
                proc.stdin.flush()
                logs.read(proc,stream,until='K200_INTERACTIVE_DONE')
                elapsed=time.monotonic()-begin+startup
                record=json.loads(stats.read_text())
                if (args.chat or args.cache_prefix) and record.get('error')=='context_overflow':
                    if not args.interactive:
                        raise ValueError('context overflow')
                    print(f"문맥 한도 {args.context}토큰을 초과합니다. 기존 {record['retained_tokens']} + "
                          f"입력 {record['requested_tokens']} + 답변 예산 {args.tokens}. "
                          f"{overflow_hint}",file=sys.stderr,flush=True)
                    continue
                snapshot.finish(record)
                elapsed+=record.get('document_commit_s',0.)
                first=False
                startup=0
                raw=answer.read_bytes()
                ids=record['token_ids']
                seconds=record['post_first_s']
                record.update(answer=raw.decode('utf-8',errors='replace'),elapsed_s=elapsed,
                    output_tokens=len(ids),post_first_tps=(len(ids)-1)/seconds if seconds>0 else None,
                    model=args.model.name,split=args.split,context=args.context,
                    backend='dense27-cpu-source-test' if args.cpu_test else 'dense27-kl1-2pd',
                    tp_ffn=args.tp_ffn,tp_query=args.tp_query,paired=args.pair,greedy=True)
                if stream is not None:
                    stream.finish(raw)
                elif args.json or args.cpu_test:
                    print(json.dumps(record,ensure_ascii=False,indent=None if args.interactive else 2),flush=True)
                else:
                    print(record['answer'],flush=True)
                if not args.interactive:
                    break
            proc.stdin.close()
            logs.read(proc,quiet=True)


if __name__=='__main__':
    try:
        main()
    except (OSError,RuntimeError,ValueError,KeyError,subprocess.SubprocessError) as exc:
        sys.exit(f'dense27: {exc}')
