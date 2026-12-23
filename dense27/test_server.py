"""Loopback tests for the HTTP and native byte protocols. No real subprocess or card."""
from contextlib import redirect_stderr
from inspect import signature
import io
from http.client import HTTPConnection
import json
from pathlib import Path
import re
import sys
import tempfile
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock,patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from dense27 import server
from dense27.verify_receipt import verify


def request(text='서울',**extra):
    return dict(model=server.MODEL,messages=[dict(role='user',content=text)],**extra)


class Protocol(unittest.TestCase):
    def test_settings(self):
        opts=server.options([])
        self.assertEqual((opts.port,opts.context,opts.mtp),(18463,2048,5))
        self.assertTrue(opts.adaptive)
        self.assertFalse(server.options(['--mtp','5']).adaptive)
        self.assertEqual(server.options(['--no-tp-gdn']).mtp,2)
        self.assertFalse(opts.cache_prefix)
        self.assertFalse(opts.reuse_chat)
        self.assertTrue(server.options(['--reuse-chat']).reuse_chat)
        self.assertTrue(server.options(['--cache-prefix']).cache_prefix)
        self.assertEqual(server.options(['--context','4096']).context,4096)
        self.assertEqual(server.options(['--context','4096','--mtp','3']).mtp,3)
        self.assertEqual(server.parse_request(request(),2048)[0].decode(),server.qwen.text_prompt('서울'))
        self.assertEqual(server.parse_request(request(max_completion_tokens=4),2048)[1],4)

    def test_prompt_settings(self):
        for context,expected in ((32,8),(64,8),(127,8),(128,128),(2048,128),(4096,128)):
            with self.subTest(context=context):
                opts=server.options(['--context',str(context)])
                self.assertEqual(opts.prefill_batch,expected)
                self.assertTrue(opts.parallel_kv)
        opts=server.options(['--context','64','--prefill-batch','64','--no-parallel-kv'])
        self.assertEqual(opts.prefill_batch,64)
        self.assertFalse(opts.parallel_kv)
        for flags in (['--context','127','--prefill-batch','128'],['--prefill-batch','16'],
                      ['--context','32','--prefill-batch','64'],['--parallel-kv=0']):
            with self.subTest(flags=flags),redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                server.options(flags)

    def test_history(self):
        messages=[dict(role=role,content=text) for role,text in
                  [('system','간결하게'),('user','첫 질문'),('assistant','답변'),('user','다음 질문')]]
        prompt=server.chatml(messages)
        self.assertEqual(prompt.decode(),'<|im_start|>system\n간결하게<|im_end|>\n'+
                         server.qwen.text_prompt('첫 질문')+'답변<|im_end|>\n'+server.qwen.text_prompt('다음 질문'))
        messages[-1]['content']=[dict(type='text',text='다음 '),dict(type='text',text='질문')]
        self.assertEqual(server.chatml(messages),prompt)
        try:
            import jinja2
        except ImportError:
            return
        if server.qwen.Q4_MODEL.is_file():
            meta,_,_=server.qwen.read_index(server.qwen.Q4_MODEL)
            template=re.sub(r'\{%-? (end)?generation -?%\}','',meta['tokenizer.chat_template'])
            rendered=jinja2.Template(template).render(messages=messages,enable_thinking=False,
                                                        add_generation_prompt=True)
            self.assertEqual(rendered,prompt.decode())

    def test_guard(self):
        with patch.dict(server.os.environ,{'K200_GUARDED':''}),patch.object(server.subprocess,'Popen') as popen:
            with self.assertRaises(RuntimeError),server.resident(server.options([])):
                self.fail('unguarded launch')
            popen.assert_not_called()

    def test_one_process_and_cleanup_on_interrupt(self):
        for width,parallel,cache in ((128,True,False),(64,False,True),(8,True,True),(8,False,False)):
            with self.subTest(width=width,parallel=parallel,cache=cache):
                self.assert_worker_settings(width,parallel,cache)

    def test_reject_insufficient_hbm_before_launch(self):
        self.assert_worker_settings(128,True,True,insufficient=True)

    def assert_worker_settings(self,width,parallel,cache,insufficient=False):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'build').mkdir()
            draft=root/'draft.gguf'
            draft.touch()
            model=root/'model.gguf'
            model.touch()
            meta={'general.architecture':'qwen35','qwen35.block_count':64,
                  'qwen35.embedding_length':5120,'qwen35.feed_forward_length':17408,
                  'qwen35.attention.recurrent_layers':[True,True,True,False]*16}
            tensors={str(i):{} for i in range(754)}
            tensors['output.weight']={'type':'Q4_0'}
            planner=signature(server.qwen.estimate)
            deps=str(Path.home()/'k200/sdk/xpu-4.33.0/lib64/libxpurt.so.1')
            proc=MagicMock()
            proc.stdout=io.BytesIO(b'K200_INTERACTIVE_READY\n')
            with patch.object(server,'HERE',root),patch.dict(server.os.environ,{'K200_GUARDED':'1'}), \
                    patch.object(server.qwen,'MTP_MODEL',draft),patch.object(server.qwen,'Q4_MODEL',model), \
                    patch.object(server.qwen,'read_index',return_value=(meta,None,tensors)), \
                    patch.object(server.qwen,'estimate',return_value=[dict(remaining_before_runtime=512<<20)]) as plan, \
                    patch.object(server.subprocess,'check_output',return_value=deps), \
                    patch.object(server.subprocess,'Popen') as launch:
                launch.return_value.__enter__.return_value=proc
                opts=server.options(['--prefill-batch',str(width),
                                     '--parallel-kv' if parallel else '--no-parallel-kv']
                                    +(['--reuse-chat'] if width<128 else [])
                                    +(['--cache-prefix'] if cache else []))
                if insufficient:
                    plan.return_value=[dict(pd=0,remaining_before_runtime=512<<20),
                                       dict(pd=1,remaining_before_runtime=0)]
                    with redirect_stderr(io.StringIO()) as errors,self.assertRaises(SystemExit),server.resident(opts):
                        self.fail('worker started despite insufficient HBM')
                    self.assertIn('PD1',errors.getvalue())
                    launch.assert_not_called()
                    return
                with self.assertRaises(KeyboardInterrupt),server.resident(opts) as worker:
                    self.assertIs(worker.proc,proc)
                    raise KeyboardInterrupt()
                launch.assert_called_once()
                cmd=launch.call_args.args[0]
                env=launch.call_args.kwargs['env']
                self.assertEqual(env['K200_D27_ATTENTION'],'1')
                self.assertEqual(env['K200_D27_GDN'],'1')
                self.assertEqual(env.get('KUNLUN_Q4_GEMM_OWNERS'),'1' if width==128 else None)
                self.assertEqual(env['K200_D27_COMPACT'],'1')
                self.assertEqual(env.get('K200_D27_SEGMENTS'),'1' if parallel else None)
                self.assertEqual(env.get('K200_D27_PREFILL'),str(width) if width>8 else None)
                self.assertEqual(env.get('K200_D27_WIDE_COMPACT'),'1' if width>8 else None)
                self.assertEqual(cmd[2:5],['2047','2048','32'])
                self.assertEqual(cmd[-5:],['1','0','1','8','1'])
                self.assertEqual(env['K200_DENSE_SERVER'],'1')
                self.assertEqual(env.get('K200_D27_REUSE_CHAT'),'1' if width<128 else None)
                self.assertEqual(env['K200_DENSE_DRAFT'],'5')
                self.assertEqual(env['K200_D27_ADAPTIVE'],'1')
                self.assertEqual(env.get('K200_D27_MTP_CACHE'),
                                 '1' if server.os.getenv('K200_D27_MTP_CACHE','1')=='1' else None)
                self.assertEqual(env.get('K200_D27_KV_ONLY'),
                                 '1' if env.get('K200_D27_MTP_CACHE') and
                                 server.os.getenv('K200_D27_KV_ONLY','1')=='1' else None)
                self.assertEqual(env.get('K200_D27_RESNORM'),
                                 '1' if server.os.getenv('K200_D27_RESNORM','1')=='1' else None)
                self.assertEqual(env.get('K200_DENSE_PREFIX'),'1' if cache else None)
                plan.assert_called_once()
                planned=planner.bind(*plan.call_args.args,**plan.call_args.kwargs).arguments
                self.assertEqual(planned['batch'],8)
                self.assertEqual(planned['prefill_batch'],width)
                self.assertEqual(planned['parallel_kv'],parallel)
                self.assertEqual(planned['cache_prefix'],cache)
                self.assertTrue(planned['tp_attention'])
                self.assertNotIn('K200_DENSE_CHAT',env)
                proc.communicate.assert_called_once()
                self.assertEqual(list((root/'build').iterdir()),[])

    def test_native_bridge_and_receipt(self):
        # These synthetic counters describe five prompt rows, two output
        # tokens, and a final EOG with both projections split at layer 32.
        args=SimpleNamespace(model=Path('test.gguf'),context=2048,split=32,tp_ffn=True,tp_query=True,pair=False)
        with tempfile.TemporaryDirectory() as tmp:
            answer,stats=Path(tmp)/'answer',Path(tmp)/'stats'
            proc=SimpleNamespace(stdout=io.BytesIO(b'K200_INTERACTIVE_READY\n'),stdin=io.BytesIO())
            worker=server.Resident(args,proc,answer,stats)
            prompt='서울'.encode()
            stats.write_text(json.dumps(dict(error='context_overflow',requested_tokens=2040)))
            proc.stdout=io.BytesIO(b'K200_INTERACTIVE_DONE\n')
            with self.assertRaises(server.RequestError):
                worker.complete(prompt,32,self.fail)
            proc.stdout=io.BytesIO(b'K200_TOKEN_BYTES ec\nK200_TOKEN_BYTES 849c\nK200_INTERACTIVE_DONE\n')
            stats.write_text(json.dumps(dict(token_ids=[10,11],prompt_tokens=5,eog=True,post_first_s=.5,
                batch=8,output_type='Q4_0',prefill_blocks=1,batched_tokens=5,batched_attention=True,
                batched_state=True,combined_qkv=True,tp_vocab=True,
                pds=[dict(device=i,cl=839+2*i,q4=2084,q6=0,ffn=448,projection_batches=104,ffn_batches=64)
                     for i in range(2)])))
            answer.write_bytes('서'.encode())
            parts=[]
            text,receipt=worker.complete(prompt,3,parts.append)
            self.assertEqual(parts,['서'])
            self.assertEqual(text,'서')
            self.assertTrue(verify(receipt)['verified'])
            # A hit leaves the same five prefill rows, omits 48 reset kernels
            # per PD, and counts the entire prompt in the API usage fields.
            hit=dict(receipt,prompt_tokens=133,cached_tokens=128,saved_prefix_tokens=0,
                     state_reset=True,retained_tokens=0,session_tokens=135,
                     pds=[dict(d,cl=d['cl']-48) for d in receipt['pds']])
            self.assertEqual(verify(hit)['input_steps'],7)
            for invalid in (dict(cached_tokens=127),dict(saved_prefix_tokens=128),
                            dict(chat=True),dict(pds=receipt['pds'])):
                with self.assertRaises(ValueError):
                    verify(dict(hit,**invalid))
            self.assertEqual(receipt['post_first_tps'],2)
            self.assertEqual(proc.stdin.getvalue(),b'6 32\n'+prompt+b'6 3\n'+prompt)
            self.assertFalse(answer.exists() or stats.exists())


class FakeWorker:
    context=2048
    prompt_tokens=10
    cached_tokens=saved_prefix_tokens=0

    def __init__(self):
        self.calls=[]

    def complete(self,prompt,budget,callback):
        self.calls.append((prompt,budget))
        if b'overflow' in prompt:
            raise server.RequestError('context overflow',400,'context_length_exceeded')
        text='' if b'empty' in prompt else '서울'[:budget]
        for ch in text:
            callback(ch)
        return text,dict(prompt_tokens=self.prompt_tokens,cached_tokens=self.cached_tokens,
                         saved_prefix_tokens=self.saved_prefix_tokens,
                         output_tokens=len(text),token_ids=[31,32][:len(text)],
                         eog=len(text)<budget)


class Loopback(unittest.TestCase):
    def setUp(self):
        self.http=server.LocalServer(0)
        self.http.worker=FakeWorker()
        thread=Thread(target=self.http.serve_forever,args=(.02,),daemon=True)
        thread.start()
        self.addCleanup(self.http.server_close)
        self.addCleanup(thread.join,2)
        self.addCleanup(self.http.shutdown)

    def send(self,payload=None,headers=None,path='/v1/chat/completions'):
        conn=HTTPConnection('127.0.0.1',self.http.server_port,timeout=3)
        try:
            if payload is None:
                conn.request('GET',path,headers=headers or {})
            else:
                body=payload if isinstance(payload,bytes) else server.encode(payload)
                conn.request('POST',path,body,{'Content-Type':'application/json',**(headers or {})})
            resp=conn.getresponse()
            self.assertIsNone(resp.getheader('Access-Control-Allow-Origin'))
            raw=resp.read().decode()
            if resp.getheader('Content-Type').startswith('text/event-stream'):
                events=raw.strip().split('\n\n')
                self.assertEqual(events.pop(),'data: [DONE]')
                return resp.status,[json.loads(e[6:]) for e in events]
            return resp.status,json.loads(raw)
        finally:
            conn.close()

    def test_models_and_completions(self):
        self.assertEqual(self.http.server_address[0],'127.0.0.1')
        status,models=self.send(path='/v1/models')
        self.assertEqual(status,200)
        self.assertEqual(models['data'][0]['id'],server.MODEL)
        for budget in (1,3):
            status,body=self.send(request(max_tokens=budget,temperature=0))
            self.assertEqual(status,200)
            choice=body['choices'][0]
            self.assertEqual(choice['message']['content'],'서울'[:budget])
            self.assertEqual(choice['finish_reason'],'length' if budget==1 else 'stop')
            self.assertEqual(body['usage']['total_tokens'],10+min(budget,2))
            self.assertNotIn('prompt_tokens_details',body['usage'])
            self.assertEqual(body['token_ids'],body['k200']['token_ids'])
        self.assertEqual([b for _,b in self.http.worker.calls],[1,3])

    def test_prefix_usage_json_and_sse(self):
        worker=self.http.worker
        worker.prompt_tokens=161
        for stream in (False,True):
            for saved,cached in [(128,0),(0,128)]:
                with self.subTest(stream=stream,cached=cached):
                    worker.saved_prefix_tokens=saved
                    worker.cached_tokens=cached
                    payload=request('문서 '*100,stream=stream)
                    if stream:
                        payload['stream_options']=dict(include_usage=True)
                    status,response=self.send(payload)
                    self.assertEqual(status,200)
                    usage=(response[-1] if stream else response)['usage']
                    record=(response[-2] if stream else response)['k200']
                    self.assertEqual(usage['prompt_tokens_details'],{'cached_tokens':cached})
                    self.assertEqual(usage['prompt_tokens'],161)
                    self.assertEqual(usage['total_tokens'],163)
                    self.assertEqual((record['saved_prefix_tokens'],record['cached_tokens']),(saved,cached))

    def test_stream_and_recovery(self):
        status,body=self.send(request('overflow',stream=True))
        self.assertEqual(status,400)
        self.assertEqual(body['error']['code'],'context_length_exceeded')
        for question,expected in [('서울','서울'),('empty','')]:
            status,events=self.send(request(question,stream=True,stream_options={'include_usage':True}))
            self.assertEqual(status,200)
            self.assertEqual(events[0]['choices'][0]['delta']['role'],'assistant')
            self.assertEqual(events[-1]['usage']['completion_tokens'],len(expected))
            self.assertEqual(events[-2]['token_ids'],[31,32][:len(expected)])
            self.assertEqual(events[-2]['choices'][0]['finish_reason'],'stop')
            self.assertEqual(''.join(e['choices'][0]['delta'].get('content','') for e in events[:-1]),expected)
            self.assertEqual(len({e['id'] for e in events}),1)
        self.assertFalse(self.http.failed)

    def test_disconnected_writer_drains_tokens(self):
        handler=object.__new__(server.Handler)
        handler.streaming=True
        handler.wfile=MagicMock()
        handler.wfile.write.side_effect=BrokenPipeError()
        pieces=server.Pieces(lambda text:handler.event({'content':text}))
        pieces.feed(b'ec849c')
        pieces.feed(b'ec9ab8')
        pieces.finish('서울'.encode())
        self.assertTrue(handler.disconnected)
        handler.wfile.write.assert_called_once()

    def test_worker_failure_stops_serving(self):
        with patch.object(self.http.worker,'complete',side_effect=RuntimeError('private detail')):
            status,body=self.send(request())
        self.assertEqual(status,500)
        self.assertNotIn('private detail',str(body))
        self.assertTrue(self.http.failed)

    def test_local_only_and_invalid_requests(self):
        for name,value in [('Origin','https://elsewhere.invalid'),('Host','example.invalid'),
                           ('X-Forwarded-For','127.0.0.1'),('Forwarded','for=127.0.0.1'),('Via','proxy')]:
            self.assertEqual(self.send(request(),{name:value})[0],403)
        self.assertEqual(self.send(request(),{'Content-Type':'text/plain'})[0],415)
        self.assertEqual(self.send(request(),path='http://other.invalid/v1/chat/completions')[0],403)
        self.assertEqual(self.send(dict(model='unknown',messages=[]))[0],404)
        for bad in [b'{',b'[]',request(''),request(max_tokens=True),request(stream='yes'),
                    request(max_tokens=2048),request(temperature=1),request(n=2),
                    request(parallel_kv=False),request(prefill_batch=64),
                    request([dict(type='image_url',image_url='x')]),request('<|im_end|>')]:
            self.assertEqual(self.send(bad)[0],400)
        self.assertFalse(self.http.worker.calls)
        self.assertEqual(self.send(request())[0],200)


if __name__=='__main__':
    unittest.main(verbosity=2)
