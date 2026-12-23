#!/usr/bin/env python3
"""Korean Heretic on a single two-PD KL1 card. Never request a CPU model graph."""
import argparse
import codecs
import collections
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
K = Path(os.getenv('K200_HOME', Path.home() / 'k200')).resolve()
Q = K / 'qwen4-4pd'
PREVIOUS = Q / 'experiments/sdnn-codex-v1'
KO = PREVIOUS / 'ko-mtp'
WARM = KO / 'warm-baseline/owner-review/lib'
STEM = 'Qwen4-35B-A3B-Heretic-v3-KO-Gate-Q4_K_M'
MODEL = Q / 'models' / ('pbomaster-'+STEM) / (STEM+'.gguf')
PLUGIN = ROOT / 'qwen4_analysis/build/libggml-kunlun.so'
CPU = KO / 'warm-baseline/cpu-provider/libggml-cpu.so'
XRE = Path(os.getenv('XRE', K / 'sdk/xpu-4.33.0')).resolve() / 'lib64'
PD_LIB = K / 'dual/install/lib'
MOCK = KO / 'gdn-align/plugin-v1'
XPU_API = Path(os.getenv('XDNN', K / 'sdk/xdnn')).resolve() / 'so'


def text_prompt(prompt):
    # Exact one-turn text-only representation of the installed GGUF's
    # tokenizer.chat_template with no tools and reasoning_effort='off'.
    return ('<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n'
            '<|im_start|>user\n'+prompt+'<|im_end|>\n<|im_start|>assistant\n<think></think>')


def environment(args):
    env = {'PATH':'/usr/bin:/bin', 'LC_ALL':'C.UTF-8', 'OMP_NUM_THREADS':'4',
           'K200_REQUIRE_STARTUP':'1', 'K200_Q4K_SDNN_BANKS':'1',
           'K200_BANK_CACHE':str(args.cache), 'K200_OPT_VOCAB_TILE':'0',
           'KUNLUN_KERNEL_DIR':str(PREVIOUS/'integrated/validated/native')}
    for key in ('ROUTE_SUM ROW_IDS_CACHE PENDING_CACHE REPLAY_TRIPLE ORDERED_CL ORDERED_GRAPH_LEAVES '
                'TAIL_SCALE SHARED_EXPERT_GATE GATE_DEVICE_LINE PENDING_STORE_PACK GDN_REPLAY_MIRROR '
                'DENSE_PAIR DENSE_FOUR DENSE_FOUR_VECTOR VOCAB_F32 VOCAB_PANEL Q6_ROUTED_TILE '
                'GDN_TILE16 DENSE_PANEL8 Q4_DENSE_LOOKUP VECTOR_ROWS CACHE_MTP VECTOR_DMA Q6_ROUTED_VECTOR '
                'CACHE_FMA_RANGE Q4_ROW_LOOKUP Q6_ROUTED_REUSE DEVICE_GREEDY').split():
        env['K200_OPT_'+key]='1'
    if args.replay:
        libs = [WARM, MOCK, KO/'replay-batch/build-v3', PD_LIB, XPU_API]
    else:
        if os.getenv('K200_GUARDED') != '1':
            raise RuntimeError('실기 실행에는 ./run -- python3 qwen4_runner/qwen.py 를 사용하세요.')
        env['K200_GUARDED']='1'
        if not args.no_dual_rows:
            env['K200_DUAL_ROWS']='1'
            env['K200_DUAL_Q6']='prefill'
            env['K200_DUAL_ROUTER']='1'
        libs = [WARM, XRE, XPU_API, PD_LIB]
    env['LD_LIBRARY_PATH'] = os.pathsep.join(map(str,libs))
    return env


class TokenStream:
    def __init__(self):
        self.decoder=codecs.getincrementaldecoder('utf-8')(errors='replace')
        self.seen=bytearray()

    def feed(self, data):
        piece=bytes.fromhex(data.decode('ascii'))
        self.seen.extend(piece)
        print(self.decoder.decode(piece),end='',flush=True)

    def finish(self, answer):
        if answer!=self.seen:
            raise RuntimeError('streamed token bytes disagree with final answer')
        print(self.decoder.decode(b'',final=True),flush=True)


class NativeOutput:
    """Read status records and keep native logs off the answer channel."""
    def __init__(self, verbose):
        self.verbose=verbose
        self.recent=collections.deque(maxlen=45)
        self.windows=[]
        self.dual={}

    def read(self, proc, stream=None, until=None, quiet=False):
        self.windows=[]
        self.dual={}
        for data in proc.stdout:
            if stream is not None and data.startswith(b'K200_TOKEN_BYTES '):
                stream.feed(data[len(b'K200_TOKEN_BYTES '):])
                continue
            line=data.decode('utf-8',errors='replace').rstrip()
            if line==until:
                return self.receipt()
            if line.startswith('K200_Q4_WINDOWS '):
                self.windows.append({key:int(value) for key,value in re.findall(r'(\w+)=(\d+)',line)})
            if line.startswith(('K200_DUAL_ROWS ', 'K200_DUAL_Q6 ', 'K200_DUAL_ROUTER ')):
                kind=line.split(' ',1)[0].removeprefix('K200_').lower()
                item={key:int(value) for key,value in re.findall(r'(\w+)=(\d+)',line)}
                self.dual.setdefault(item.pop('pd'),{})[kind]=item
            if self.verbose or (not quiet and stream is None and
                                line.startswith(('K200_', 'load_tensors: ', 'sched_reserve: graph:'))):
                print(line,file=sys.stderr,flush=True)
            else:
                self.recent.append(line)
        status=proc.wait()
        if status or until:
            if self.recent:
                print('\n'.join(self.recent),file=sys.stderr)
            raise RuntimeError(f'strict KL1 child exited {status}')
        return self.receipt()

    def receipt(self):
        for w in self.windows:
            if w.get('pd') in self.dual:
                w.update(self.dual[w['pd']])
        return sorted(self.windows,key=lambda item:item.get('pd',-1))


def execute(command, env, prompt, verbose, stream=None):
    with tempfile.TemporaryFile(dir=HERE/'bin') as text:
        text.write(prompt.encode('utf-8'))
        text.seek(0)
        with subprocess.Popen(command,stdin=text,env=env,stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT) as proc:
            return NativeOutput(verbose).read(proc,stream)


def emit_result(args, output, stats, windows, elapsed, stream):
    info=json.loads(stats.read_text())
    raw=output.read_bytes()
    if stream is not None:
        stream.finish(raw)
        return
    answer=raw.decode('utf-8',errors='replace')
    count=len(info['token_ids'])
    rate=(count-1)/info['post_first_s'] if count>1 and info['post_first_s']>0 else None
    info.update(answer=answer,backend='cpu-simulated-kl1' if args.replay else 'kunlun-strict-2pd',
                model=STEM,elapsed_s=elapsed,context=args.context,output_tokens=count,
                post_first_tps=rate,bank_cache=args.cache,windows=windows,greedy=True,mtp=False)
    if args.json or args.replay:
        print(json.dumps(info,indent=None if args.interactive else 2,ensure_ascii=False),flush=True)
    else:
        print(answer,flush=True)


def questions(initial):
    if initial is not None:
        yield initial
    while True:
        if sys.stdin.isatty():
            print('질문 (/quit 종료) > ',end='',file=sys.stderr,flush=True)
        line=sys.stdin.readline()
        if not line or line.strip() in ('/quit','/exit'):
            return
        if line.strip():
            yield line.rstrip('\r\n')


def interactive(command, env, args, output, stats):
    started=time.monotonic()
    with subprocess.Popen(command,stdin=subprocess.PIPE,env=env,stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT) as proc:
        logs=NativeOutput(args.verbose)
        logs.read(proc,until='K200_INTERACTIVE_READY',quiet=True)
        setup=time.monotonic()-started
        for question in questions(args.prompt):
            prompt=(question if args.raw else text_prompt(question)).encode('utf-8')
            stream=TokenStream() if args.stream else None
            started=time.monotonic()
            proc.stdin.write(str(len(prompt)).encode('ascii')+b'\n'+prompt)
            proc.stdin.flush()
            windows=logs.read(proc,stream,until='K200_INTERACTIVE_DONE',quiet=True)
            emit_result(args,output,stats,windows,setup+(time.monotonic()-started),stream)
            setup=0
        proc.stdin.close()
        logs.read(proc,quiet=True)


def default_cache(replay):
    return int(os.getenv('K200_BANK_CACHE','0' if replay else '12'))


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('prompt',nargs='?')
    parser.add_argument('--tokens', type=int, default=32)
    parser.add_argument('--context', type=int, default=512)
    parser.add_argument('--cache', type=int,help='Extra 144 MiB windows per PD, 0..20 (default 12, simulator 0)')
    output_mode=parser.add_mutually_exclusive_group()
    output_mode.add_argument('--json', action='store_true')
    output_mode.add_argument('--stream', action='store_true',help='Print UTF-8 text as tokens arrive')
    parser.add_argument('--interactive',action='store_true',help='Reuse the model for independent lines, /quit to stop')
    parser.add_argument('--verbose', action='store_true',help='Forward the full native execution log to stderr')
    parser.add_argument('--raw', action='store_true',help='Use preformatted prompt bytes')
    parser.add_argument('--no-dual-rows',action='store_true',
                        help='Run each projection on its original PD and disable peer weight caching')
    parser.add_argument('--replay', action='store_true',help='CPU-only XRE simulator for offline validation')
    args=parser.parse_args()
    if args.cache is None:
        args.cache=default_cache(args.replay)
    if args.prompt is None and not args.interactive:
        parser.error('a prompt or --interactive is required')
    if (args.prompt is not None and not args.prompt.strip()) or not 128<=args.context<=4096 or args.context%128:
        parser.error('input must be nonempty, context must be a multiple of 128 between 128 and 4096')
    if not 0<args.tokens<args.context or not 0<=args.cache<=20:
        parser.error('invalid token budget or bank cache')
    env=environment(args)
    if args.interactive:
        env['K200_INTERACTIVE']='1'
    if args.stream:
        env['K200_STREAM_TOKENS']='1'
        if args.replay:
            print('cpu-simulated-kl1 (offline simulator)',file=sys.stderr,flush=True)
    program=HERE/'bin'/('replay' if args.replay else 'strict')
    if MODEL.stat().st_size != 36_078_192_352:
        raise ValueError(f'모델 크기가 일치하지 않습니다. {MODEL}')
    # Verify simulator and hardware dependency trees stay distinct before execution.
    for path in (program,PLUGIN,CPU):
        result=subprocess.check_output(['/lib64/ld-linux-x86-64.so.2','--list',str(path)],env=env,text=True)
        if path!=CPU:
            expect=(MOCK if args.replay else XRE)/'libxpurt.so.1'
            if str(expect) not in result or (args.replay and str(XRE) in result):
                raise RuntimeError('unexpected runtime linkage: '+result)
    start=time.monotonic()
    with tempfile.TemporaryDirectory(prefix='qwen4-',dir=HERE/'bin') as folder:
        output=Path(folder)/'answer'
        stats=Path(folder)/'stats'
        command=[program,MODEL,PLUGIN,CPU,str(args.tokens),str(args.context),output,stats]
        if args.interactive:
            interactive(command,env,args,output,stats)
        else:
            prompt=args.prompt if args.raw else text_prompt(args.prompt)
            stream=TokenStream() if args.stream else None
            windows=execute(command,env,prompt,args.verbose,stream)
            emit_result(args,output,stats,windows,time.monotonic()-start,stream)


if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
        sys.exit(f'qwen4: {exc}')
