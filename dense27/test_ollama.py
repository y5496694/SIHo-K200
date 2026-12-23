"""Loopback-only adapter tests. No child process or K200 is started."""
from datetime import datetime, timezone
from email.message import Message
from http.client import HTTPConnection
import json
from pathlib import Path
import socket
import sys
import tempfile
from threading import Event, Thread
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dense27 import server
from dense27.test_server import FakeWorker


def chat(question='서울',**options):
    return dict(model=server.MODEL,messages=[dict(role='user',content=question)],**options)


def generate(prompt='서울',**options):
    return dict(model=server.MODEL,prompt=prompt,**options)


class Loopback(unittest.TestCase):
    def setUp(self):
        self.http=server.LocalServer(0)
        self.http.worker=FakeWorker()
        self.port=self.http.server_port
        thread=Thread(target=self.http.serve_forever,args=(.01,),daemon=True)
        thread.start()
        self.addCleanup(self.http.server_close)
        self.addCleanup(thread.join,2)
        self.addCleanup(self.http.shutdown)

    def send(self,path,payload=None,method=None,headers=None,expect=200):
        conn=HTTPConnection(server.HOST,self.port,timeout=3)
        try:
            method=method or ('GET' if payload is None else 'POST')
            raw=None if payload is None else (payload if isinstance(payload,bytes) else server.encode(payload))
            conn.request(method,path,raw,headers={'Content-Type':'application/json',**(headers or {})})
            response=conn.getresponse()
            body=response.read()
            self.assertEqual(response.status,expect,body)
            self.assertEqual(response.getheader('Connection'),'close')
            self.assertEqual(response.getheader('Cache-Control'),'no-store')
            self.assertIsNone(response.getheader('Access-Control-Allow-Origin'))
            if expect==405:
                self.assertEqual(response.getheader('Allow'),
                                 'GET' if path in ('/api/version','/api/tags') else 'POST')
            if method=='HEAD':
                self.assertEqual(body,b'')
                return None
            mime=response.getheader('Content-Type','').split(';')[0]
            if mime=='application/x-ndjson':
                self.assertTrue(body.endswith(b'\n'))
                self.assertIsNone(response.getheader('Content-Length'))
                return [json.loads(line) for line in body.split(b'\n')[:-1]]
            self.assertEqual(mime,'application/json')
            self.assertEqual(int(response.getheader('Content-Length')),len(body))
            value=json.loads(body)
            if expect!=200 and path.startswith('/api/'):
                self.assertEqual(set(value),{'error'})
                self.assertIsInstance(value['error'],str)
                self.assertTrue(value['error'])
            return value
        finally:
            conn.close()

    def test_metadata(self):
        self.assertEqual(self.http.server_address[0],'127.0.0.1')
        self.assertEqual(self.send('/api/version'),{'version':server.ADAPTER_VERSION})
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'private-name.gguf'
            path.write_bytes(b'test')
            self.http.worker.args=SimpleNamespace(model=path)
            info=self.send('/api/tags')
            self.assertNotIn(str(path),str(info))
            self.assertEqual(len(info['models']),1)
            item=info['models'][0]
            self.assertEqual(item['name'],server.MODEL)
            self.assertEqual(item['model'],server.MODEL)
            self.assertEqual(item['size'],4)
            self.assertEqual(item['context_length'],2048)
            self.assertEqual(item['details']['quantization_level'],'Q4_0')
            self.assertTrue(item['modified_at'].endswith('Z'))
        self.assertNotIn('size',self.send('/api/tags')['models'][0])
        self.assertFalse(self.http.worker.calls)

    def check_generation(self,path,body,expected,reason='stop'):
        out=self.send(path,body)
        if body.get('stream',True):
            self.assertIsInstance(out,list)
            self.assertTrue(out)
        else:
            self.assertIsInstance(out,dict)
            out=[out]
        answer=''
        for i,part in enumerate(out):
            self.assertIs(part['done'],i==len(out)-1)
            self.assertEqual(part['model'],server.MODEL)
            dt=datetime.fromisoformat(part['created_at'].replace('Z','+00:00'))
            self.assertEqual(dt.tzinfo,timezone.utc)
            if path=='/api/chat':
                self.assertEqual(part['message']['role'],'assistant')
                self.assertNotIn('response',part)
                text=part['message']['content']
            else:
                self.assertNotIn('message',part)
                text=part['response']
            self.assertIsInstance(text,str)
            if body.get('stream',True) and part['done']:
                self.assertEqual(text,'')
            if not part['done']:
                for k in ('done_reason','k200','token_ids','eval_count'):
                    self.assertNotIn(k,part)
            answer+=text
        self.assertEqual(answer,expected)
        final=out[-1]
        self.assertEqual(final['done_reason'],reason)
        r=final['k200']
        self.assertEqual(final['token_ids'],r['token_ids'])
        self.assertEqual(final['eval_count'],r['output_tokens'])
        self.assertEqual(final['prompt_eval_count'],r['prompt_tokens'])
        self.assertEqual(final['prompt_eval_cached_count'],r['cached_tokens'])
        self.assertEqual(final['load_duration'],0)
        return final

    def test_modes_and_eos(self):
        for path,make in [('/api/chat',chat),('/api/generate',generate)]:
            for opts in ({},{'stream':True},{'stream':False}):
                with self.subTest(path=path,opts=opts):
                    self.check_generation(path,make(**opts),'서울')
                    self.assertEqual(self.http.worker.calls[-1][1],128)
                    options=dict(temperature=0.,top_p=1.,top_k=1,num_ctx=2048,num_predict=1)
                    self.check_generation(path,make(think=False,options=options,**opts),'서','length')
                    self.assertEqual(self.http.worker.calls[-1][1],1)
                    self.check_generation(path,make('empty',**opts),'')
                    self.assertNotIn(b'empty',self.http.worker.calls[-2][0])

    def test_history_matches_openai(self):
        system='한국어로만 간단히 답하세요.'
        question='대한민국의 수도는 어디인가요?'
        first=[dict(role='system',content=system),dict(role='user',content=question)]
        history=[*first,dict(role='assistant',content='서울'),dict(role='user',content='한 번 더 알려줘.')]
        self.check_generation('/api/generate',generate(question,system=system,raw=False),'서울')
        self.check_generation('/api/chat',dict(model=server.MODEL,messages=first,tools=[],stream=False),'서울')
        self.send('/v1/chat/completions',dict(model=server.MODEL,messages=first))
        for prompt,budget in self.http.worker.calls:
            self.assertEqual(prompt,server.chatml(first))
            self.assertEqual(budget,128)
        self.http.worker.prompt_tokens=216
        self.http.worker.cached_tokens=176
        final=self.check_generation('/api/chat',dict(model=server.MODEL,messages=history),'서울')
        prompt=self.http.worker.calls[-1][0]
        self.assertEqual(prompt,server.chatml(history))
        self.assertTrue(prompt.startswith(server.chatml(first)+'서울<|im_end|>\n'.encode()))
        self.assertEqual(final['prompt_eval_count'],216)
        self.assertEqual(final['prompt_eval_cached_count'],176)
        self.assertNotIn('messages',final)
        self.send('/api/chat',chat('새로운 대화'))
        self.assertEqual(self.http.worker.calls[-1][0],server.qwen.text_prompt('새로운 대화').encode())

    def test_native_bytes_and_timing(self):
        payload='한글\n\u2029따옴표 "와 😀'.encode()
        def complete(prompt,budget,callback):
            pieces=server.Pieces(callback)
            for value in payload:
                pieces.feed(bytes([value]).hex().encode())
            pieces.finish(payload)
            return payload.decode(),dict(token_ids=list(range(len(payload))),prompt_tokens=40,cached_tokens=1,
                output_tokens=len(payload),prefill_s=.012345678,post_first_s=.123456789,
                elapsed_s=.2,setup_s=5.,eog=True)
        self.http.worker.complete=complete
        for path,body in [('/api/chat',chat()),('/api/generate',generate(stream=False))]:
            result=self.check_generation(path,body,payload.decode())
            self.assertEqual(result['total_duration'],200000000)
            self.assertEqual(result['prompt_eval_duration'],12345678)
            self.assertEqual(result['eval_duration'],123456789)

    def test_validation(self):
        for path,make in [('/api/chat',chat),('/api/generate',generate)]:
            for invalid in (b'{',b'[]',b'{"model":"\xff"}',b'{"model":"x","model":"x"}',
                            make(''),make('  '),make('<|im_start|>'),make('<|im_end|>'),
                            make(stream=1),make(think=True),make(think=0),make(options=[]),
                            make(format='json'),make(images=[]),make(keep_alive=0),make(template='raw'),
                            dict(make(),model=None),dict(make(),model=''),dict(make(),model=[])):
                self.send(path,invalid,expect=400)
            for invalid in ('qwen','Qwen3.8-27B:latest','../other',' Qwen3.8-27B'):
                self.send(path,dict(make(),model=invalid),expect=404)
            for options in (dict(num_predict=v) for v in (0,True,-1,1.5,None,2048)):
                self.send(path,make(options=options),expect=400)
            for options in [dict(temperature=True),dict(temperature=0.1),dict(top_p=False),dict(top_p=.5),
                            dict(top_k=1.),dict(top_k=0),dict(num_ctx=2048.),dict(num_ctx=128),
                            dict(stop=['끝']),dict(seed=77)]:
                self.send(path,make(options=options),expect=400)
        for bad in (chat(raw=False),chat(tools=[{}]),chat(tools=None),chat(tools=False),
                    chat(system='bad'),chat([dict(type='text',text='hi')])):
            self.send('/api/chat',bad,expect=400)
        for sequence in ([],[None],[{}],[dict(role='assistant',content='A')],
                         [dict(role='system',content='instruction')],chat()['messages']*2,
                         [dict(role='user',content='hi',images=[])],[dict(role='tool',content='hi')],
                         [*chat()['messages'],dict(role='assistant',content='A')]):
            self.send('/api/chat',dict(model=server.MODEL,messages=sequence),expect=400)
        for bad in (generate(raw=True),generate(raw=0),generate(system=None),generate(context=[]),
                    generate(suffix='X'),generate(messages=[]),generate(123)):
            self.send('/api/generate',bad,expect=400)
        bad_unicode=json.dumps(generate('\ud800')).encode()
        self.send('/api/generate',bad_unicode,expect=400)
        duplicate=server.encode(generate())[:-1]+b',"options":{"temperature":1,"temperature":0}}'
        self.send('/api/generate',duplicate,expect=400)
        self.assertFalse(self.http.worker.calls)

    def test_http_guards(self):
        for path in ('/api/tags','/api/version','/api/chat','/api/generate'):
            for k,v in (('Host','example.invalid'),('Origin','null'),('Via','proxy'),
                        ('X-Forwarded-For','127.0.0.1'),('Forwarded','host=127.0.0.1')):
                self.send(path,headers={k:v},expect=403)
            for method in ('OPTIONS','DELETE','PUT','HEAD','PATCH'):
                self.send(path,method=method,expect=405)
        self.send('/api/version',generate(),expect=405)
        self.send('/api/chat',expect=405)
        self.send('/api/pull',generate(),expect=404)
        self.send('/api/chat?query=x',chat(),expect=404)
        self.send('/api/chat',chat(),headers={'Content-Type':'text/plain'},expect=415)
        self.send('/api/chat',chat(),headers={'Transfer-Encoding':'chunked'},expect=411)
        self.send('/api/chat',chat(),headers={'Content-Length':str(server.MAX_BODY+1)},expect=413)
        self.assertFalse(self.http.worker.calls)

    def test_overflow_recovers(self):
        for path,make in [('/api/chat',chat),('/api/generate',generate)]:
            self.send(path,make('overflow'),expect=400)
            self.check_generation(path,make(),'서울')
            self.assertFalse(self.http.failed)

    def test_incomplete_and_ambiguous_request(self):
        h=object.__new__(server.Handler)
        h.headers=Message()
        h.headers['Content-Length']='2'
        h.headers['Content-Type']='application/json'
        h.rfile=MagicMock()
        h.ollama=True
        def reject(status):
            with self.assertRaises(server.RequestError) as result:
                h.body()
            self.assertEqual(result.exception.status,status)
        h.rfile.read.return_value=b'{'
        reject(400)
        h.rfile.read.side_effect=TimeoutError()
        reject(408)
        h.headers['Content-Type']='text/plain'
        reject(415)
        h.headers['Content-Length']='2'
        reject(411)

    def test_failure_before_first_piece(self):
        with patch.object(self.http.worker,'complete',side_effect=RuntimeError('internal private detail')):
            body=self.send('/api/chat',chat(),expect=500)
        self.assertEqual(body,{'error':'Resident inference failed'})
        self.assertTrue(self.http.failed)

    def test_failure_after_first_piece(self):
        def fail(prompt,budget,callback):
            callback('서울')
            raise RuntimeError('internal private detail')
        self.http.worker.complete=fail
        result=self.send('/api/generate',generate())
        self.assertIs(result[0]['done'],False)
        self.assertEqual(result[0]['response'],'서울')
        self.assertEqual(result[1:], [{'error':'Resident inference failed'}])
        self.assertTrue(self.http.failed)

    def test_closed_socket_drains_and_next_request(self):
        started,resume,finished=Event(),Event(),Event()
        worker=self.http.worker
        real=worker.complete
        drained=[]
        def complete(prompt,budget,callback):
            if b'abort' not in prompt:
                return real(prompt,budget,callback)
            callback('첫')
            started.set()
            if not resume.wait(2):
                raise RuntimeError('test timeout')
            for i in range(8):
                callback('이후')
                drained.append(i)
            finished.set()
            return '첫'+'이후'*8,dict(prompt_tokens=5,token_ids=list(range(9)),output_tokens=9,eog=True)
        worker.complete=complete
        with socket.create_connection((server.HOST,self.port),timeout=3) as conn:
            raw=server.encode(chat('abort'))
            request=(f'POST /api/chat HTTP/1.1\r\nHost: {server.HOST}:{self.port}\r\n'
                     f'Content-Length: {len(raw)}\r\nContent-Type: application/json\r\n\r\n')
            conn.sendall(request.encode()+raw)
            self.assertTrue(started.wait(1))
            conn.shutdown(socket.SHUT_RDWR)
        resume.set()
        self.assertTrue(finished.wait(2))
        self.assertEqual(drained,list(range(8)))
        self.check_generation('/api/generate',generate(stream=False),'서울')
        self.assertFalse(self.http.failed)

    def test_writer_failure_only_once(self):
        h=object.__new__(server.Handler)
        h.ollama=h.streaming=True
        h.wfile=MagicMock()
        h.wfile.write.side_effect=BrokenPipeError()
        for piece in ('하','나','둘'):
            h.event({'response':piece,'done':False})
        self.assertTrue(h.disconnected)
        h.wfile.write.assert_called_once()


if __name__=='__main__':
    unittest.main(verbosity=2)
