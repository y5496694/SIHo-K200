"""Check model and prompt compatibility without an XPU, simulator or driver."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from qwen4_analysis import inspect_gguf
from qwen4_runner import qwen


class TestRunner(unittest.TestCase):
    @unittest.skipUnless(qwen.CPU.is_file() and qwen.WARM.is_dir(), "requires the reference GGML loader")
    def test_custom_loader_identity(self):
        expected={
            qwen.CPU:'a79d1a193f0e3e4b62a6960598b8263072e940ebca784036eb0d6407a19cb4e4',
            qwen.WARM/'libllama.so.1':'379087f199aa9a95d6df2f4c95eff43ff0256b4d9843ec70068a3dec3b57e9b6',
            qwen.WARM/'libggml-base.so.1':'2cf6f61b741badda93f8f251e042d4321d2939654c4d51cb9351f9a8a0d815de',
            qwen.WARM/'libggml.so.1':'65d3c6dc0f20fe97a2d15f54d288f3f52bd25be0397f60bf501f9adfb8916485',
        }
        for path,checksum in expected.items():
            with self.subTest(path=path):
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),checksum)

    @unittest.skipUnless(qwen.MODEL.is_file(), "requires the 35B GGUF")
    def test_weight_geometry(self):
        self.assertEqual(qwen.MODEL,inspect_gguf.MODEL)
        result,tensors=inspect_gguf.inspect(qwen.MODEL,context=512,cache=0)
        self.assertEqual(result['tensor_count'],912)
        self.assertEqual(result['file_bytes'],36_078_192_352)
        self.assertEqual(result['padding_bytes'],0)
        self.assertEqual(result['cold_q4_h2d_per_token'],471_859_200)
        self.assertEqual(result['placement_bytes']['host_q4'],15_099_494_400)
        for key,shape,dtype,offset in (
            ('token_embd.weight',[2048,248320],'Q4_K',14_510_892_000),
            ('per_layer_token_embd.weight',[128,160003584],'Q5_0',430_576_608),
        ):
            t=tensors[key]
            self.assertEqual((t['shape'],t['type'],t['offset'],t['pd']),(shape,dtype,offset,0))
        self.assertEqual([pd['host_q4']//(1<<20) for pd in result['pd_bytes']],[7632,6768])

    @unittest.skipUnless(qwen.MODEL.is_file(), "requires the 35B GGUF")
    def test_gguf_template(self):
        meta=inspect_gguf.read_index(qwen.MODEL)[0]
        template=meta['tokenizer.chat_template']
        self.assertEqual(hashlib.sha256(template.encode()).hexdigest(),
                         'fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f')
        try:
            import jinja2
        except ImportError:
            self.skipTest('Jinja2 is optional for the offline template comparison')
        # These two training loss-mask tags only wrap previous assistant
        # messages, absent in a single-turn user request.
        template=template.replace('{%- generation -%}','').replace('{%- endgeneration -%}','')
        compiled=jinja2.Environment(trim_blocks=True,lstrip_blocks=True).from_string(template)
        for prompt in ('대한민국의 수도는? 한글 두 글자로만 답하세요.', '  Hello!\n', '질문\n한국어로 답하세요.'):
            expected=compiled.render(messages=[dict(role='user',content=prompt)],
                                     reasoning_effort='off',add_generation_prompt=True)
            self.assertEqual(qwen.text_prompt(prompt),expected)

    def test_hardware_cannot_start_unguarded(self):
        with patch.dict(os.environ,{},clear=True), self.assertRaises(RuntimeError):
            qwen.environment(SimpleNamespace(replay=False,cache=0))

    def test_dual_rows(self):
        flags=SimpleNamespace(replay=False,cache=12,no_dual_rows=False)
        with patch.dict(os.environ,{'K200_GUARDED':'1','K200_DUAL_Q6_ORACLE':'1'},clear=True):
            env=qwen.environment(flags)
            self.assertEqual(env['K200_DUAL_ROWS'],'1')
            self.assertEqual(env['K200_DUAL_Q6'],'prefill')
            self.assertEqual(env['K200_DUAL_ROUTER'],'1')
            self.assertFalse(any(k.endswith('_ORACLE') for k in env))
            flags.no_dual_rows=True
            self.assertFalse(any(k.startswith('K200_DUAL_') for k in qwen.environment(flags)))
            flags.replay=True
            flags.no_dual_rows=False
            self.assertFalse(any(k.startswith('K200_DUAL_') for k in qwen.environment(flags)))

    @unittest.skipUnless(qwen.MODEL.is_file(), "requires the 35B GGUF")
    def test_dual_rows_memory(self):
        new,_=inspect_gguf.inspect(qwen.MODEL,cache=20)
        old,_=inspect_gguf.inspect(qwen.MODEL,cache=20,dual_rows=False)
        for a,b in zip(new['pd_bytes'],old['pd_bytes']):
            self.assertEqual(a['peer_weights_max'],512<<20)
            self.assertEqual(b['remaining_before_runtime_estimate']-a['remaining_before_runtime_estimate'],512<<20)
            self.assertGreater(a['remaining_before_runtime_estimate'],0)

    def test_cache_defaults_and_limits(self):
        with patch.dict(os.environ,{},clear=True):
            self.assertEqual(qwen.default_cache(False),12)
            self.assertEqual(qwen.default_cache(True),0)
        with patch.dict(os.environ,{'K200_BANK_CACHE':'20'},clear=True):
            self.assertEqual(qwen.default_cache(False),20)
        for flags in (['--cache','21'],['--cache','-1'],['--stream','--json']):
            with patch.object(sys,'argv',['qwen.py','test',*flags]), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                qwen.main()
            self.assertEqual(error.exception.code,2)

    @unittest.skipUnless(qwen.MODEL.is_file(), "requires the 35B GGUF")
    def test_window_max(self):
        result,_=inspect_gguf.inspect(qwen.MODEL,context=512,cache=20)
        self.assertEqual(result['pd_bytes'][0]['window_max'],23*144*(1<<20))

    def test_utf8_stream(self):
        text='서울\n☕'
        data=text.encode('utf-8')
        output=io.StringIO()
        with contextlib.redirect_stdout(output):
            stream=qwen.TokenStream()
            for byte in data:
                stream.feed(f'{byte:02x}'.encode('ascii'))
                self.assertIn(output.getvalue(),text)
            stream.finish(data)
            self.assertEqual(output.getvalue(),text+'\n')
            with self.assertRaises(RuntimeError):
                stream.finish(b'corrupt')

    def test_two_independent_questions(self):
        # A process that echoes the exact framed prompt into the answer file.
        # This checks the live line protocol without loading the XPU SDK.
        script="""
import json,sys
from pathlib import Path
print('K200_INTERACTIVE_READY',flush=True)
for length in iter(sys.stdin.buffer.readline,b''):
    prompt=sys.stdin.buffer.read(int(length))
    Path(sys.argv[1]).write_bytes(prompt)
    Path(sys.argv[2]).write_text(json.dumps(dict(token_ids=[1],post_first_s=0)))
    print('K200_Q4_WINDOWS pd=0 groups=1')
    print('K200_Q4_WINDOWS pd=1 groups=1')
    print('K200_INTERACTIVE_DONE',flush=True)
"""
        questions=['첫 질문','두 번째 질문']
        args=SimpleNamespace(prompt=questions[0],verbose=False,stream=False,raw=False,
                             replay=True,cache=0,context=512,json=True,interactive=True)
        output=io.StringIO()
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(output), \
                patch.object(sys,'stdin',io.StringIO('\n'+questions[1]+'\n/quit\nthird\n')):
            answer=Path(folder)/'answer'
            stats=Path(folder)/'stats'
            cmd=[sys.executable,'-B','-c',script,answer,stats]
            qwen.interactive(cmd,{},args,answer,stats)
        answers=[json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([a['answer'] for a in answers],[qwen.text_prompt(q) for q in questions])
        self.assertEqual([len(a['windows']) for a in answers],[2,2])

    def test_staging_stats_and_failure_path(self):
        script="""
import sys
assert sys.stdin.buffer.read()=='서울'.encode()
for pd in (1,0):
    print('K200_Q4_WINDOWS pd=%d groups=1 windows_used=2 uploads=8 hit_slices=0 h2d_bytes=4718592 copies=7'%pd,file=sys.stderr)
    print('K200_DUAL_ROWS pd=%d calls=20 retained=1234 reused=%d'%(pd,10+pd))
    print('K200_DUAL_ROUTER pd=%d calls=2 tokens=122'%pd)
    print('K200_DUAL_Q6 pd=%d prompt=4 decode=0'%pd)
"""
        with tempfile.TemporaryDirectory() as folder, patch.object(qwen,'HERE',Path(folder)), \
                contextlib.redirect_stderr(io.StringIO()):
            (Path(folder)/'bin').mkdir()
            windows=qwen.execute([sys.executable,'-B','-c',script],{},'서울',False)
            self.assertEqual([item['pd'] for item in windows],[0,1])
            for item in windows:
                self.assertEqual(item['h2d_bytes'],item['uploads']*589824)
                self.assertEqual(item['dual_rows']['reused'],10+item['pd'])
                self.assertEqual(item['dual_q6'],dict(prompt=4,decode=0))
                self.assertEqual(item['dual_router'],dict(calls=2,tokens=122))
            with self.assertRaisesRegex(RuntimeError,'exited 7'):
                qwen.execute([sys.executable,'-B','-c','raise SystemExit(7)'],{},'서울',False)


if __name__=='__main__':
    unittest.main(verbosity=2)
