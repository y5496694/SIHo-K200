#!/usr/bin/env python3
"""Local, single-worker text API with OpenAI and limited Ollama-compatible routes."""
import argparse
import codecs
from contextlib import contextmanager
from datetime import datetime,timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from uuid import uuid4

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from dense27 import qwen

HOST='127.0.0.1'
MODEL='Qwen3.8-27B'
ADAPTER_VERSION='0.1.0-k200'
MAX_BODY=1<<20


class RequestError(Exception):
    def __init__(self,message,status=400,code='invalid_request_error'):
        super().__init__(message)
        self.status=status
        self.code=code


def options(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--port',type=int,default=18463,help='Loopback port (default 18463)')
    parser.add_argument('--context',type=int,default=2048,help='Token capacity, default 2048. Maximum 4096, or up to 14336 with --kv-bf16 --mtp 0, 16384 with --kv-q8. Prefix caching can lower these limits.')
    kv=parser.add_mutually_exclusive_group()
    kv.add_argument('--kv-q8',action='store_true',help='Quantize the target KV cache in groups of 32. Allows 16384 tokens without prefix caching or with --mtp 0. With MTP above 14336, draft KV after the first 128 tokens uses BF16. Can change text.')
    kv.add_argument('--kv-bf16',action='store_true',help='Store target KV in BF16. Changes rounding. Above 7168 with MTP depths 1-3 and --cache-prefix, use 64-row prefill.')
    parser.add_argument('--lookup',action='store_true',help='Verify matching tokens in this request directly or extend MTP drafts. Requires depth 2 or higher.')
    parser.add_argument('--mtp',choices=qwen.MTP_OPTIONS,help='0 disables drafts. Auto (default) uses up to 5 drafts or 7 with --lookup. With --no-tp-gdn, default 2 and range 0..3.')
    parser.add_argument('--fast-prefill',action='store_true',
                   help='Use two FP32 partitions on selected 128-row projections. Can change generated text.')
    parser.add_argument('--prefill-batch',type=int,choices=(8,64,128),
                        help='Prompt rows per full block. Defaults to 128, 8 for context under 128, or 64 for large compressed prefix caches with MTP 1-3.')
    parser.add_argument('--tp-gdn',action=argparse.BooleanOptionalAction,default=True,
                        help='Split recurrent heads across both chips (default enabled)')
    parser.add_argument('--parallel-kv',action=argparse.BooleanOptionalAction,default=True,
                        help='Split long KV histories across attention workers (default enabled)')
    parser.add_argument('--cache-prefix',action='store_true',
                        help='Share one exact document prefix across requests. For a single trusted user only.')
    parser.add_argument('--reuse-chat',action='store_true',
                        help='Reuse the last complete conversation on exact token match. For a single trusted user only.')
    opts=parser.parse_args(argv)
    if opts.mtp is None:
        opts.mtp='auto' if opts.tp_gdn else '2'
    opts.adaptive=opts.mtp=='auto'
    opts.mtp=(7 if opts.lookup else 5) if opts.adaptive else int(opts.mtp)
    if opts.lookup and opts.mtp<2:
        parser.error('--lookup requires MTP depth 2 or greater')
    if opts.mtp>3 and not opts.tp_gdn:
        parser.error('draft depth above 3 requires --tp-gdn')
    if not 1<=opts.port<=65535:
        parser.error('port must be in 1..65535')
    limit=4096
    if opts.kv_bf16 or opts.kv_q8:
        if not (opts.tp_gdn and opts.parallel_kv):
            parser.error('compressed KV needs split GDN and parallel KV')
        limit=qwen.compressed_limit(opts.mtp,opts.cache_prefix,opts.kv_q8)
    if not 32<=opts.context<=limit:
        parser.error(f'context must be in 32..{limit}')
    compact_batch=(opts.kv_bf16 or opts.kv_q8) and 0<opts.mtp<=3 and opts.cache_prefix and opts.context>(11264 if opts.kv_q8 else 7168)
    if opts.prefill_batch is None:
        opts.prefill_batch=64 if compact_batch else (128 if opts.context>=128 else 8)
    if compact_batch and opts.prefill_batch>64:
        parser.error('At this length with MTP depths 1-3 and --cache-prefix, use --prefill-batch 64 or --mtp 0.')
    if opts.fast_prefill and opts.prefill_batch!=128:
        parser.error('--fast-prefill requires 128-row prefill')
    if opts.prefill_batch>opts.context:
        parser.error('--prefill-batch cannot exceed --context')
    return opts


def chatml(messages):
    if not isinstance(messages,list) or not messages:
        raise RequestError('messages must be a nonempty list')
    parts=[]
    for i,msg in enumerate(messages):
        if not isinstance(msg,dict) or msg.get('tool_calls') or msg.get('function_call'):
            raise RequestError('Only text messages are supported')
        role=msg.get('role')
        if role not in ('user','assistant','system') or (role=='system' and i):
            raise RequestError('Expected an optional initial system message and user/assistant messages')
        text=msg.get('content')
        if isinstance(text,list) and all(isinstance(t,dict) and t.get('type')=='text' and
                                         isinstance(t.get('text'),str) for t in text):
            text=''.join(t['text'] for t in text)
        if not isinstance(text,str) or (role=='user' and not text.strip()):
            raise RequestError('Expected text content with a nonempty user question')
        text=text.strip()
        if '<|im_start|>' in text or '<|im_end|>' in text:
            raise RequestError('ChatML message delimiters are reserved')
        if role=='system' and not text:
            continue
        if role=='assistant':
            text='<think>\n\n</think>\n\n'+text
        parts.append(f'<|im_start|>{role}\n{text}<|im_end|>\n')
    if role!='user':
        raise RequestError('The last message must be a user question')
    parts.append('<|im_start|>assistant\n<think>\n\n</think>\n\n')
    try:
        return ''.join(parts).encode('utf-8')
    except UnicodeEncodeError:
        raise RequestError('Invalid Unicode in message') from None


def parse_request(data,context):
    if not isinstance(data,dict):
        raise RequestError('Expected a JSON object')
    if data.get('model')!=MODEL:
        raise RequestError(f'Expected model {MODEL}',404,'model_not_found')
    allowed={'model','messages','stream','stream_options','max_tokens','max_completion_tokens',
             'temperature','top_p','n','user','metadata'}
    if set(data)-allowed:
        raise RequestError('Unsupported option. Only single greedy text completions are available')
    for key,value in [('n',1),('temperature',0),('top_p',1)]:
        if data.get(key) is not None and (type(data[key]) not in (float,int) or data[key]!=value):
            raise RequestError(f'Greedy decoding requires {key}={value}')
    if data.get('max_tokens') is not None and data.get('max_completion_tokens') is not None:
        raise RequestError('Choose max_tokens or max_completion_tokens')
    budget=data.get('max_tokens')
    if budget is None:
        budget=data.get('max_completion_tokens')
    if budget is None:
        budget=min(128,context//2)
    if type(budget) is not int or not 1<=budget<context:
        raise RequestError(f'Token budget must be an integer in 1..{context-1}')
    stream=data.get('stream',False)
    settings=data.get('stream_options')
    if settings is None:
        settings={}
    if (type(stream) is not bool or not isinstance(settings,dict) or
            set(settings)-{'include_usage'} or type(settings.get('include_usage',False)) is not bool):
        raise RequestError('Invalid stream or stream_options')
    return chatml(data.get('messages')),budget,stream,settings.get('include_usage',False)


def unique_keys(pairs):
    result={}
    for key,value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key')
        result[key]=value
    return result


def parse_ollama(data,context,chat):
    """Validate before reusing the exact /v1 prompt builder and token budget."""
    if not isinstance(data,dict) or not isinstance(data.get('model'),str) or not data['model']:
        raise RequestError('Expected a nonempty model name')
    if data['model']!=MODEL:
        raise RequestError(f'Expected model {MODEL}',404,'model_not_found')
    allowed={'model','options','stream','think'}|({'messages','tools'} if chat else {'prompt','system','raw'})
    if set(data)-allowed:
        raise RequestError('Unsupported option. Only greedy text generation is available')
    if data.get('think',False) is not False or data.get('raw',False) is not False:
        raise RequestError('Only non-thinking ChatML is available')
    opts=data.get('options',{})
    if not isinstance(opts,dict) or set(opts)-{'num_predict','num_ctx','temperature','top_p','top_k'}:
        raise RequestError('Unsupported generation options')
    for key,value in (('temperature',0),('top_p',1),('top_k',1),('num_ctx',context)):
        types=(int,float) if key in ('temperature','top_p') else (int,)
        if key in opts and (type(opts[key]) not in types or opts[key]!=value):
            raise RequestError(f'This resident model requires {key}={value}')
    if 'num_predict' in opts and (type(opts['num_predict']) is not int or not 1<=opts['num_predict']<context):
        raise RequestError(f'num_predict must be an integer in 1..{context-1}')
    if chat:
        # The Python client emits tools=[] for ordinary text requests.
        if 'tools' in data and data['tools']!=[]:
            raise RequestError('Tool calls are unavailable')
        messages=data.get('messages')
        if not isinstance(messages,list) or not messages:
            raise RequestError('messages must be a nonempty list')
        expected='user'
        for i,msg in enumerate(messages):
            if (not isinstance(msg,dict) or set(msg)!={'role','content'}
                    or not isinstance(msg['content'],str)):
                raise RequestError('Only text role/content messages are available')
            if i==0 and msg['role']=='system':
                continue
            if msg['role']!=expected:
                raise RequestError('Expected optional system then alternating user/assistant messages')
            expected='assistant' if expected=='user' else 'user'
    else:
        if not isinstance(data.get('prompt'),str) or not isinstance(data.get('system',''),str):
            raise RequestError('Expected text prompt and optional text system message')
        messages=[dict(role='user',content=data['prompt'])]
        if 'system' in data:
            messages.insert(0,dict(role='system',content=data['system']))
    return parse_request(dict(model=MODEL,messages=messages,stream=data.get('stream',True),
                              max_tokens=opts.get('num_predict')),context)[:3]


def utc_time(timestamp=None):
    dt=datetime.now(timezone.utc) if timestamp is None else datetime.fromtimestamp(timestamp,timezone.utc)
    return dt.isoformat(timespec='microseconds').replace('+00:00','Z')


def ollama_models(worker):
    item=dict(model=MODEL,name=MODEL,context_length=worker.context,
              details=dict(format='gguf',family='qwen35',families=['qwen35'],
                           parameter_size='27B',quantization_level='Q4_0'))
    path=getattr(getattr(worker,'args',None),'model',None)
    if path is not None:
        try:
            stat=Path(path).stat()
            item.update(size=stat.st_size,modified_at=utc_time(stat.st_mtime))
        except OSError:
            pass  # A loaded model can outlive its on-disk file.
    return dict(models=[item])


def ollama_result(chat,text,record=None):
    body=dict(model=MODEL,created_at=utc_time(),done=record is not None)
    if chat:
        body['message']=dict(role='assistant',content=text)
    else:
        body['response']=text
    if record is not None:
        def ns(field):
            return round(record.get(field,0)*1_000_000_000)
        body.update(done_reason='stop' if record['eog'] else 'length',
                    prompt_eval_count=record['prompt_tokens'],eval_count=record['output_tokens'],
                    prompt_eval_cached_count=record.get('cached_tokens',0),
                    total_duration=ns('elapsed_s'),load_duration=0,
                    prompt_eval_duration=ns('prefill_s'),eval_duration=ns('post_first_s'),
                    token_ids=record['token_ids'],k200=record)
    return body


class Pieces:
    """Turn token bytes into complete UTF-8 fragments while retaining the raw reply."""
    def __init__(self,callback):
        self.decoder=codecs.getincrementaldecoder('utf-8')(errors='replace')
        self.raw=bytearray()
        self.callback=callback

    def feed(self,hexdata):
        piece=bytes.fromhex(hexdata.decode('ascii'))
        self.raw.extend(piece)
        text=self.decoder.decode(piece)
        if text:
            self.callback(text)

    def finish(self,answer):
        if self.raw!=answer:
            raise RuntimeError('Native stream and final reply disagree')
        end=self.decoder.decode(b'',final=True)
        if end:
            self.callback(end)


class Resident:
    def __init__(self,args,proc,answer,stats):
        self.args,self.proc,self.answer,self.stats=args,proc,answer,stats
        self.context=args.context
        self.logs=qwen.NativeOutput(False)
        self.logs.read(proc,until='K200_INTERACTIVE_READY',quiet=True)

    def complete(self,prompt,budget,callback):
        started=time.monotonic()
        stream=Pieces(callback)
        proc=self.proc
        proc.stdin.write(f'{len(prompt)} {budget}\n'.encode('ascii')+prompt)
        proc.stdin.flush()
        self.logs.read(proc,stream,until='K200_INTERACTIVE_DONE',quiet=True)
        record=json.loads(self.stats.read_bytes())
        self.stats.unlink()
        if record.get('error')=='context_overflow':
            raise RequestError(f'Input ({record["requested_tokens"]}) plus response budget ({budget}) '
                               f'exceeds context ({self.context})',400,'context_length_exceeded')
        answer=self.answer.read_bytes()
        self.answer.unlink()
        stream.finish(answer)
        count=len(record['token_ids'])
        seconds=record['post_first_s']
        args=self.args
        record.update(backend='dense27-kl1-2pd',model=args.model.name,context=self.context,
                      split=args.split,tp_ffn=args.tp_ffn,tp_query=args.tp_query,paired=args.pair,
                      greedy=True,output_tokens=count,elapsed_s=time.monotonic()-started,
                      post_first_tps=(count-1)/seconds if count>1 and seconds>0 else None)
        return answer.decode('utf-8',errors='replace'),record


@contextmanager
def resident(opts):
    if os.getenv('K200_GUARDED')!='1':
        raise RuntimeError('Use ./k200ctl solo serve27')
    # Use the same memory preflight as the terminal worker, including the
    # full prefill buffers and any KV or prefix scratch space.
    args=qwen.arguments(['--interactive','--stream','--model',str(qwen.Q4_MODEL),'--tp-query','--tp-attention',
                         '--tokens',str(opts.context-1),'--context',str(opts.context),'--mtp','auto' if opts.adaptive else str(opts.mtp),
                         '--prefill-batch',str(opts.prefill_batch),
                         '--tp-gdn' if opts.tp_gdn else '--no-tp-gdn',
                         '--parallel-kv' if opts.parallel_kv else '--no-parallel-kv']
                        +(['--kv-bf16'] if opts.kv_bf16 else [])
                        +(['--kv-q8'] if opts.kv_q8 else [])
                        +(['--lookup'] if opts.lookup else [])
                        +(['--fast-prefill'] if opts.fast_prefill else [])
                        +(['--cache-prefix'] if opts.cache_prefix else []))
    env={'PATH':'/usr/bin:/bin','LC_ALL':'C.UTF-8','OMP_NUM_THREADS':'1',
         'K200_GUARDED':'1','K200_DENSE_SERVER':'1'}
    env['K200_D27_VOCAB']=os.getenv('K200_D27_VOCAB','2')
    for option in ('K200_D27_FFN_ADD','K200_D27_FFN_PANEL','K200_D27_RESNORM'):
        if os.getenv(option,'1')=='1':
            env[option]='1'
    if args.kv_q8:
        env['K200_D27_KV_Q8']='1'
    if args.kv_bf16:
        env['K200_D27_KV_BF16']='1'
    if args.tp_attention:
        env['K200_D27_ATTENTION']='1'
        if args.parallel_kv:
            env['K200_D27_SEGMENTS']='1'
    if args.tp_query and not args.no_compact:
        env['K200_D27_COMPACT']='1'
    if args.tp_gdn:
        env['K200_D27_GDN']='1'
        env['K200_D27_GDN_CHAIN']='1'
    if args.fast_prefill:
        env['D27_SHORT_SUM']='1'
    if args.prefill_batch==128:
        env['KUNLUN_Q4_GEMM_OWNERS']='1'
    if args.prefill_batch>args.batch:
        env['K200_D27_PREFILL']=str(args.prefill_batch)
        if not args.no_compact:
            env['K200_D27_WIDE_COMPACT']='1'
            env['K200_D27_WIDE_PACKET']='1'
    if args.cache_prefix:
        env['K200_DENSE_PREFIX']='1'
        if os.getenv('K200_D27_SYSTEM_PREFIX')=='0':
            env['K200_D27_SYSTEM_PREFIX']='0'
    if opts.reuse_chat:
        env['K200_D27_REUSE_CHAT']='1'
    if args.lookup:
        env['K200_D27_LOOKUP']='1'
    if args.mtp:
        if args.adaptive:
            env['K200_D27_ADAPTIVE']='1'
        if os.getenv('K200_D27_MTP_CACHE','1')=='1':
            env['K200_D27_MTP_CACHE']='1'
            if os.getenv('K200_D27_KV_ONLY','1')=='1':
                env['K200_D27_KV_ONLY']='1'
        env.update(K200_DENSE_DRAFT=str(args.mtp),K200_DENSE_MTP=str(qwen.MTP_MODEL.resolve(strict=True)))
    program=HERE/'build/strict'
    deps=subprocess.check_output(['/lib64/ld-linux-x86-64.so.2','--list',program],env=env,text=True)
    if str(qwen.XRE/'lib64/libxpurt.so.1') not in deps:
        raise RuntimeError('vendor XRE not resolved')
    with tempfile.TemporaryDirectory(dir=HERE/'build') as td:
        answer,stats=Path(td)/'answer',Path(td)/'stats'
        cmd=[program,args.model,str(args.tokens),str(args.context),str(args.split),answer,stats,
             str(int(args.tp_ffn)),str(int(args.pair)),str(int(args.stream)),str(args.batch),str(int(args.tp_query))]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              env=env) as proc:
            try:
                yield Resident(args,proc,answer,stats)
            finally:
                # EOF lets the native destructor release both PDs. Drain pending
                # token output even if the operator interrupts an active reply.
                proc.communicate()


def encode(obj):
    return json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')


class LocalServer(HTTPServer):
    def __init__(self,port):
        super().__init__((HOST,port),Handler)
        self.timeout=.25
        self.failed=False

    def get_request(self):
        sock,address=super().get_request()
        sock.settimeout(5)
        return sock,address


class Handler(BaseHTTPRequestHandler):
    server_version='K200'
    sys_version=''
    streaming=False
    disconnected=False
    ollama=False

    def log_message(self,*args):
        pass  # Do not log user input, URLs or authentication headers.

    def headers_for(self,status,kind,length=None):
        self.send_response(status)
        self.send_header('Content-Type',kind)
        self.send_header('Cache-Control','no-store')
        self.send_header('Connection','close')
        if status==405:
            self.send_header('Allow','GET' if self.path in ('/api/tags','/api/version') else 'POST')
        if length is not None:
            self.send_header('Content-Length',str(length))
        self.end_headers()
        self.close_connection=True

    def reply(self,status,body):
        payload=encode(body)
        self.headers_for(status,'application/json; charset=utf-8',len(payload))
        if self.command!='HEAD':
            self.wfile.write(payload)

    def event(self,body):
        if self.disconnected:
            return
        try:
            if not self.streaming:
                self.headers_for(200,'application/x-ndjson' if self.ollama else 'text/event-stream; charset=utf-8')
                self.streaming=True
            if self.ollama:
                self.wfile.write(encode(body)+b'\n')
            else:
                payload=encode(body) if body is not None else b'[DONE]'
                self.wfile.write(b'data: '+payload+b'\n\n')
            self.wfile.flush()
        except OSError:
            # Keep consuming the child's current answer before the next request.
            self.disconnected=True

    def error(self,status,code,message):
        if self.ollama:
            if self.streaming:
                self.event({'error':message})
            elif not self.disconnected:
                self.reply(status,{'error':message})
            return
        body={'error':dict(message=message,type='server_error' if status>=500 else 'invalid_request_error',
                           param=None,code=code)}
        if self.streaming:
            self.event(body)
            self.event(None)
        elif not self.disconnected:
            self.reply(status,body)

    def local_only(self):
        hosts=self.headers.get_all('Host',[])
        port=self.server.server_port
        valid={f'{name}:{port}' for name in (HOST,'localhost')}
        if port==80:
            valid.update([HOST,'localhost'])
        blocked=('forwarded','x-forwarded-','proxy-','via','origin','x-real-ip')
        if (self.client_address[0]!=HOST or len(hosts)!=1 or hosts[0].lower() not in valid or
                any(k.lower().startswith(blocked) for k in self.headers)):
            raise RequestError('Direct local access only',403,'forbidden')

    def body(self):
        lengths=self.headers.get_all('Content-Length',[])
        if ('Transfer-Encoding' in self.headers or len(lengths)!=1 or
                not lengths[0].isascii() or not lengths[0].isdigit()):
            raise RequestError('One Content-Length is required',411)
        if len(lengths[0])>8 or int(lengths[0])>MAX_BODY:
            raise RequestError('Body exceeds 1 MiB',413)
        if (self.headers.get_content_type()!='application/json' or
                (self.ollama and len(self.headers.get_all('Content-Type',[]))!=1)):
            raise RequestError('Expected application/json',415)
        n=int(lengths[0])
        try:
            raw=self.rfile.read(n)
        except TimeoutError:
            if self.ollama:
                raise RequestError('Request timed out',408) from None
            raise
        if len(raw)!=n:
            raise RequestError('Incomplete body')
        try:
            return json.loads(raw.decode('utf-8'),object_pairs_hook=unique_keys if self.ollama else None)
        except (ValueError,RecursionError):
            raise RequestError('Invalid UTF-8 JSON') from None

    def complete(self):
        worker=self.server.worker
        prompt,budget,stream,include_usage=parse_request(self.body(),worker.context)
        meta=dict(id='chatcmpl-'+uuid4().hex,created=int(time.time()),model=MODEL,
                  object='chat.completion.chunk' if stream else 'chat.completion')

        def chunk(delta,reason=None,**extra):
            self.event(dict(meta,choices=[dict(index=0,delta=delta,finish_reason=reason)],**extra))

        def token(text):
            if stream:
                if not self.streaming:
                    chunk({'role':'assistant'})
                chunk({'content':text})

        # Start SSE lazily, allowing HTTP 400 when tokenization exceeds context.
        try:
            answer,record=worker.complete(prompt,budget,token)
            n=record['prompt_tokens']
            count=record['output_tokens']
            usage=dict(prompt_tokens=n,completion_tokens=count,total_tokens=n+count)
            if record.get('saved_prefix_tokens') or record.get('cached_tokens'):
                usage['prompt_tokens_details']={'cached_tokens':record['cached_tokens']}
            details=dict(token_ids=record['token_ids'],k200=record)
            reason='stop' if record['eog'] else 'length'
        except RequestError:
            raise
        except Exception:
            self.server.failed=True
            self.error(500,'inference_error','Resident inference failed')
            return
        if stream:
            if not self.streaming:
                chunk({'role':'assistant'})
            chunk({},reason,**details)
            if include_usage:
                self.event(dict(meta,choices=[],usage=usage))
            self.event(None)
        else:
            choice=dict(index=0,message=dict(role='assistant',content=answer),finish_reason=reason)
            self.reply(200,dict(meta,choices=[choice],usage=usage,**details))

    def ollama_complete(self):
        worker=self.server.worker
        chat=self.path=='/api/chat'
        prompt,budget,stream=parse_ollama(self.body(),worker.context,chat)

        def token(text):
            if stream:
                self.event(ollama_result(chat,text))

        # Delay the HTTP 200 until the first fragment, or the final empty reply.
        try:
            answer,record=worker.complete(prompt,budget,token)
            result=ollama_result(chat,'' if stream else answer,record)
        except RequestError:
            raise
        except Exception:
            self.server.failed=True
            self.error(500,'inference_error','Resident inference failed')
            return
        if stream:
            self.event(result)
        else:
            self.reply(200,result)

    def dispatch(self):
        self.ollama=self.path.startswith('/api/')
        try:
            self.local_only()
            if self.path in ('/api/tags','/api/version'):
                if self.command!='GET':
                    raise RequestError('Use GET for this endpoint',405)
                body=ollama_models(self.server.worker) if self.path=='/api/tags' else dict(version=ADAPTER_VERSION)
                self.reply(200,body)
            elif self.path in ('/api/chat','/api/generate'):
                if self.command!='POST':
                    raise RequestError('Use POST for this endpoint',405)
                self.ollama_complete()
            elif self.command=='GET' and self.path=='/v1/models':
                model=dict(id=MODEL,object='model',created=0,owned_by='local',
                           context_length=self.server.worker.context)
                self.reply(200,dict(object='list',data=[model]))
            elif self.command=='POST' and self.path=='/v1/chat/completions':
                self.complete()
            else:
                raise RequestError('Unknown endpoint',404,'not_found')
        except RequestError as exc:
            self.error(exc.status,exc.code,str(exc))

    def do_GET(self):
        try:
            self.dispatch()
        except OSError:
            pass  # Socket timeout or client disconnect.

    do_POST=do_GET

    def other_method(self):
        if self.path.startswith('/api/'):
            self.do_GET()
        else:
            self.send_error(501,f"Unsupported method ({self.command!r})")

    do_HEAD=do_OPTIONS=do_PUT=do_DELETE=do_PATCH=other_method


def main():
    opts=options()
    for sig in (signal.SIGTERM,signal.SIGHUP,signal.SIGINT):
        signal.signal(sig,signal.default_int_handler)
    with LocalServer(opts.port) as server, resident(opts) as worker:
        server.worker=worker
        print(f'{MODEL} ready at http://{HOST}:{server.server_port}/v1 '
              f'(context {opts.context}, MTP {"auto" if opts.adaptive else opts.mtp}, prefill {opts.prefill_batch}, '
              f'parallel KV {"on" if opts.parallel_kv else "off"})',file=sys.stderr,flush=True)
        while worker.proc.poll() is None and not server.failed:
            server.handle_request()
        raise RuntimeError('Resident worker stopped')


if __name__=='__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError,RuntimeError,ValueError,subprocess.SubprocessError) as exc:
        sys.exit(f'serve27: {exc}')
