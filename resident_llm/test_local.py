"""Offline resident_llm.local tests. No device imports or model downloads."""
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from .local import audit, choose, encode, main, parse, render
from .local_check import check, references
from .local_examples import checkpoint, greedy, write_tokenizer
from .local_graph import LocalDecoder, attention_mask, rotary_tables
from .local_spec import EMBED, HEAD, FINAL, Spec, Weights, placement
from . import rope_examples
from .verify import TorchReference


class TestDevice(TorchReference):
    """Tests wiring and floating point operations. No INT16 quantization simulation."""
    token_ids = staticmethod(lambda ids: torch.tensor(ids,dtype=torch.long))
    lookup = staticmethod(lambda w, ids: w[ids])
    pack = staticmethod(lambda x: x)
    masked_softmax = staticmethod(lambda x: torch.softmax(x,dim=-1))
    tanh = staticmethod(torch.tanh)
    gelu = staticmethod(torch.nn.functional.gelu)
    gelu_tanh = staticmethod(lambda x: torch.nn.functional.gelu(x,approximate="tanh"))
    norm = staticmethod(lambda x,w,b,eps: torch.nn.functional.layer_norm(x,(x.shape[-1],),w,b,eps))

    @staticmethod
    def causal_mask(q,k,past):
        if not (0 < q <= 1<<23 and 0 < k <= 1<<23 and 0 <= past <= k):
            raise AssertionError("invalid native mask dimensions")
        return torch.full((q,k),-torch.inf).triu_(past+1)


class LocalParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)

    @torch.inference_mode()
    def test_scaled_rope_logits(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"models"
            vectors = rope_examples.prepare(root)
            self.assertEqual(vectors,rope_examples.references())
            for family in rope_examples.SEEDS:
                model = rope_examples.model_for(family)
                path = root/family
                spec = Spec.load(path)
                for devices in ((0,),(1,0)):
                    graph_devices = [TestDevice() for _ in devices]
                    layout = placement(spec,128,8,devices)
                    with Weights(path,spec) as src:
                        graph = LocalDecoder(graph_devices,spec,src,layout)
                    for case,row in vectors.items():
                        if row["family"]!=family:
                            continue
                        with self.subTest(devices=devices,case=case):
                            ids = row["prompt_ids"]
                            for _ in range(2):
                                out = graph.generate(ids,8)
                                self.assertEqual(out["token_ids"],row["token_ids"])
                                self.assertEqual(out.get("replayed_tokens",0),row["replayed_tokens"])
                                self.assertEqual(graph.position,len(ids)+7)
                            # Compare every vocabulary entry. The entire first
                            # long input must be rotated in the same regime.
                            graph.reset(longrope=case=="long")
                            actual = torch.cat([graph.step(ids[i:i+8],"all") for i in range(0,len(ids),8)])
                            ref = model(torch.tensor([ids]),use_cache=False).logits[0]
                            torch.testing.assert_close(actual,ref,atol=2e-5,rtol=2e-5)
                            history = list(ids)
                            for token in row["token_ids"]:
                                history.append(token)
                                actual = graph.step([token])[0]
                                ref = model(torch.tensor([history]),use_cache=False).logits[0,-1]
                                torch.testing.assert_close(actual,ref,atol=2e-5,rtol=2e-5)

    @torch.inference_mode()
    def test_longrope_crossing_in_one_block(self):
        # Compare the tail of a split sequence immediately after the
        # cache switch. Earlier predictions must not be issued twice.
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            model = rope_examples.model_for("phi3")
            model.save_pretrained(folder)
            spec = Spec.load(folder)
            ids = rope_examples.references()["long"]["prompt_ids"][:22]
            expected = model(torch.tensor([ids]),use_cache=False).logits[0]
            with Weights(folder,spec) as src:
                graph = LocalDecoder([TestDevice()],spec,src,placement(spec,22,8))
                short = LocalDecoder([TestDevice()],spec,src,placement(spec,18,8))
            with self.assertRaises(ValueError):
                short.reset(longrope=True)
            self.assertEqual(short.generate(ids[:15],4)["token_ids"],greedy(model,ids[:15],4)[0])
            graph.step(ids[:8],"none")
            graph.step(ids[8:16],"none")
            actual = graph.step(ids[16:],"all")
            torch.testing.assert_close(actual,expected[16:],atol=2e-5,rtol=2e-5)
            self.assertEqual((graph.position,graph.replayed),(22,16))
            for length,budget,replay in ((18,1,0),(17,2,0),(18,2,18),(19,2,0),(9,8,0)):
                result = graph.generate(ids[:length],budget)
                self.assertEqual(result["replayed_tokens"],replay)
                self.assertEqual(result["token_ids"],greedy(model,ids[:length],budget)[0])

    @torch.inference_mode()
    def compare(self, family):
        ids = [1,55,46,21,11,80,133,12,44,9,3,8,128,2,67]
        batches = (ids[:2],ids[2:8],ids[8:9],ids[9:-1],ids[-1:])
        with TemporaryDirectory() as tmp, patch("resident_llm.local_spec.TABLE_ELEMENTS", 16384):
            path = Path(tmp)
            model = checkpoint(path,family)
            s = Spec.load(path)
            vector = references()[family]
            tok, prompt = encode(parse(["--model",str(path),vector["prompt"]]),s)
            self.assertEqual(prompt,vector["prompt_ids"])
            self.assertEqual(greedy(model,prompt,vector["tokens"]),(vector["token_ids"],vector["eos_id"]))
            self.assertEqual(tok.decode(vector["token_ids"]),vector["answer"])
            full = model(torch.tensor([ids]),use_cache=False).logits[0]
            cache, pieces = None, []
            for batch in batches:
                r = model(torch.tensor([batch]),use_cache=True,past_key_values=cache)
                cache = r.past_key_values
                pieces.append(r.logits[0])
            cached = torch.cat(pieces)
            expected, stop = greedy(model,ids,4)
            torch.testing.assert_close(cached,full,atol=2e-5,rtol=2e-5)
            for devices, packed, packed_head in (((0,),False,False), ((1,0),True,True),
                                                 ((1,),True,True), ((0,1),True,False)):
                layout = placement(s,limit=24,chunk=24,devices=devices,pack=packed,
                                   pack_head=packed_head,split=1 if len(devices)==2 else None)
                self.assertGreater(len(layout["embedding_parts"]),1)
                self.assertEqual(layout["shared_head"],s.tied and len(devices)==1 and not packed_head)
                if not layout["shared_head"]:
                    self.assertGreater(len(layout["head_parts"]),1)
                with Weights(path,s) as src:
                    self.assertEqual(src.file_count==1,family=="qwen2")
                    graph = LocalDecoder([TestDevice() for _ in devices],s,src,layout)
                torch.testing.assert_close(graph.step(ids,"all"),full,atol=2e-5,rtol=2e-5)
                graph.reset()
                logits = torch.cat([graph.step(batch,"all") for batch in batches])
                torch.testing.assert_close(logits,cached,atol=2e-5,rtol=2e-5)
                graph.chunk = 6
                received = []
                answer = graph.generate(ids,4,on_token=received.append)
                self.assertEqual((answer["token_ids"],answer["eos_id"]),(expected,stop))
                self.assertEqual(received,expected)
                self.assertEqual(graph.generate(ids,4)["token_ids"],expected)
                with self.assertRaises(ValueError):
                    graph.generate(ids,12)
                graph.reset()
                for invalid in ([], [True], [-1], [s.vocab], [1]*7):
                    with self.assertRaises(ValueError):
                        graph.step(invalid)
                self.assertEqual(graph.position,0)

    def test_qwen2(self):
        self.compare("qwen2")

    def test_qwen3(self):
        self.compare("qwen3")

    def test_llama(self):
        self.compare("llama")

    def test_mistral(self):
        self.compare("mistral")

    def test_phi3(self):
        self.compare("phi3")

    def test_gemma(self):
        self.compare("gemma")

    def test_gemma2(self):
        self.compare("gemma2")

    def test_gemma3_text(self):
        self.compare("gemma3_text")

    def test_phi(self):
        self.compare("phi")

    def test_starcoder2(self):
        self.compare("starcoder2")

    def test_granite(self):
        self.compare("granite")

    def test_mask_boundaries(self):
        for window in (None,1,2,7,64,127,256):
            for position in (0,1,5,6,7,63,127,513):
                for count in (1,2,7,19,128):
                    with self.subTest(window=window, position=position, count=count):
                        mask = attention_mask(TestDevice(),count,position,window)
                        if count == 1:
                            self.assertIsNone(mask)
                            continue
                        start = 0 if window is None else max(0,position-window+1)
                        key = torch.arange(start,position+count)
                        query = torch.arange(position,position+count)[:,None]
                        blocked = key > query
                        if window is not None:
                            blocked |= key <= query-window
                        self.assertTrue(torch.equal(mask,torch.zeros_like(mask).masked_fill(blocked,-torch.inf)))

    @torch.inference_mode()
    def test_long_mistral_prefill(self):
        from transformers import MistralConfig, MistralForCausalLM

        class TraceDevice(TestDevice):
            def __init__(self):
                self.maps = []
                self.triangles = 0

            def bmm(self,x,y,trans_b=False):
                result = super().bmm(x,y,trans_b)
                if trans_b:
                    self.maps.append(result.numel())
                return result

            def causal_mask(self,*args):
                self.triangles += 1
                return super().causal_mask(*args)

        with TemporaryDirectory() as tmp,torch.random.fork_rng(devices=[]):
            path = Path(tmp)
            torch.random.default_generator.manual_seed(748)
            config = MistralConfig(hidden_size=128,intermediate_size=256,num_hidden_layers=2,
                                    vocab_size=256,num_attention_heads=4,num_key_value_heads=2,
                                    max_position_embeddings=1024,sliding_window=64,attn_implementation="eager")
            model = MistralForCausalLM(config).eval()
            model.save_pretrained(path,safe_serialization=True)
            ids = [i*317%251+3 for i in range(1024)]
            ref = model(torch.tensor([ids]),use_cache=False).logits[0]
            s, d = Spec.load(path), TraceDevice()
            with Weights(path,s) as src:
                plan = placement(s,1024,32)
                graph = LocalDecoder([d],s,src,plan)
            actual = torch.cat([graph.step(ids[i:i+32],"all") for i in range(0,len(ids),32)])
            torch.testing.assert_close(actual,ref,atol=2e-5,rtol=2e-5)
            # Two initial triangles, then one upper + lower reused for all
            # remaining chunks and layers. Score width stops growing at 63+32.
            self.assertEqual(d.triangles,4)
            expected = [4*32*min(95,i+32) for i in range(0,len(ids),32) for _ in range(2)]
            self.assertEqual(d.maps,expected)
            self.assertEqual(plan["stages"][0]["attention_columns"],95)
            self.assertEqual(plan["stages"][0]["kv"],2*2*2*32*63*4)

    @torch.inference_mode()
    def test_window_cache_and_optional_layouts(self):
        from transformers import (Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM,
                                  PhiConfig, PhiForCausalLM, MistralConfig, MistralForCausalLM,
                                  GemmaConfig, GemmaForCausalLM, Gemma2Config, Gemma2ForCausalLM,
                                  Gemma3TextConfig, Gemma3ForCausalLM, Starcoder2Config, Starcoder2ForCausalLM)
        common = dict(hidden_size=128,num_attention_heads=4,num_key_value_heads=1,num_hidden_layers=3,
                      intermediate_size=256,vocab_size=256,max_position_embeddings=128,eos_token_id=2,
                      attn_implementation="eager")
        layout = ["full_attention","sliding_attention","full_attention"]
        variants = [
            (Qwen2Config(**common,use_sliding_window=True,sliding_window=5,max_window_layers=1),Qwen2ForCausalLM),
            (Qwen3Config(**common,use_sliding_window=True,sliding_window=1,layer_types=layout,head_dim=32),
             Qwen3ForCausalLM),
            (MistralConfig(**common,sliding_window=None),MistralForCausalLM),
            (GemmaConfig(**common,head_dim=32,hidden_act="gelu"),GemmaForCausalLM),
            (Gemma2Config(**common,head_dim=32,attn_logit_softcapping=None,final_logit_softcapping=None,
                          sliding_window=9),Gemma2ForCausalLM),
            (Gemma3TextConfig(**common,head_dim=32,sliding_window=6,final_logit_softcapping=0.5),
             Gemma3ForCausalLM),
            (PhiConfig(**common,qk_layernorm=False,partial_rotary_factor=0.25),PhiForCausalLM),
            (Starcoder2Config(**common,use_bias=False,sliding_window=8),Starcoder2ForCausalLM),
        ]
        ids = [i*13%249+3 for i in range(61)]
        for config,cls in variants:
            with self.subTest(family=config.model_type),TemporaryDirectory() as temp,torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(69)
                path = Path(temp)
                model = cls(config).eval()
                model.save_pretrained(path,safe_serialization=True)
                ref = model(torch.tensor([ids]),use_cache=False).logits[0]
                s = Spec.load(path)
                if s.family == "qwen2":
                    self.assertEqual(s.sliding_layers,(1,2))
                if s.family == "qwen3":
                    self.assertEqual(s.sliding_layers,(1,))
                plan = placement(s,limit=64,chunk=7,devices=(0,1),split=1)
                with Weights(path,s) as src:
                    graph = LocalDecoder([TestDevice(),TestDevice()],s,src,plan)
                pieces = []
                for i in range(0,len(ids),7):
                    pieces.append(graph.step(ids[i:i+7],"all"))
                    for stage in graph.stages:
                        for window,cache in zip(stage.windows,stage.cache,strict=True):
                            expected = min(window-1,graph.position) if window else graph.position
                            if not expected:
                                self.assertIsNone(cache)
                            else:
                                self.assertEqual([x.shape[1] for x in cache],[expected,expected])
                torch.testing.assert_close(torch.cat(pieces),ref,atol=2e-5,rtol=2e-5)
                for stage in graph.stages:
                    if any(stage.windows):
                        self.assertIsNotNone(stage.steady_mask)
                        self.assertIs(stage.masks(7,23)[s.sliding_window],stage.steady_mask)
                graph.reset()
                tokenwise = torch.cat([graph.step([i],"all") for i in ids])
                torch.testing.assert_close(tokenwise,ref,atol=2e-5,rtol=2e-5)

    @torch.inference_mode()
    def test_low_precision_variants(self):
        from transformers import (Qwen2Config,Qwen2ForCausalLM,Qwen3Config,Qwen3ForCausalLM,
                                  LlamaConfig,LlamaForCausalLM,MistralConfig,MistralForCausalLM,
                                  PhiConfig,PhiForCausalLM,Phi3Config,Phi3ForCausalLM,
                                  GemmaConfig,GemmaForCausalLM,Gemma2Config,Gemma2ForCausalLM,
                                  Gemma3TextConfig,Gemma3ForCausalLM,GraniteConfig,GraniteForCausalLM,
                                  Starcoder2Config,Starcoder2ForCausalLM)
        common = dict(hidden_size=96,num_attention_heads=4,num_hidden_layers=2,intermediate_size=256,
                      vocab_size=167,max_position_embeddings=512,eos_token_id=2,pad_token_id=0,bos_token_id=1,
                      attn_implementation="eager")
        variants = [
            (Qwen2Config(**common,num_key_value_heads=1), Qwen2ForCausalLM, torch.bfloat16),
            (Qwen3Config(**common,num_key_value_heads=2,head_dim=16), Qwen3ForCausalLM, torch.float16),
            (LlamaConfig(**common,num_key_value_heads=4,tie_word_embeddings=True), LlamaForCausalLM, torch.bfloat16),
            (MistralConfig(**common,num_key_value_heads=1,sliding_window=3),MistralForCausalLM,torch.float16),
            (PhiConfig(**common,num_key_value_heads=2,qk_layernorm=True),PhiForCausalLM,torch.bfloat16),
            (Phi3Config(**common,num_key_value_heads=2),Phi3ForCausalLM,torch.float16),
            (GemmaConfig(**common,num_key_value_heads=2,head_dim=32),GemmaForCausalLM,torch.bfloat16),
            (Gemma2Config(**common,head_dim=32,sliding_window=3),Gemma2ForCausalLM,torch.float16),
            (Gemma3TextConfig(**common,head_dim=32,sliding_window=4,sliding_window_pattern=2),
             Gemma3ForCausalLM,torch.bfloat16),
            (Starcoder2Config(**common,num_key_value_heads=1),Starcoder2ForCausalLM,torch.float16),
            (GraniteConfig(**common,attention_multiplier=0.3),GraniteForCausalLM,torch.bfloat16),
        ]
        ids = [5,64,90,10,22,107,6,1]
        for config,cls,dtype in variants:
            with self.subTest(family=config.model_type),TemporaryDirectory() as temp,torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(78)
                path = Path(temp)
                m = cls(config).eval().to(dtype)
                m.save_pretrained(path,safe_serialization=True,max_shard_size="96KB")
                # Compare FP32 evaluation of the rounded weights, with pristine
                # non-persistent RoPE buffers, against our FP32 activation path.
                expected = cls(config).float().eval()
                expected.load_state_dict(m.state_dict())
                ref = expected(torch.tensor([ids]),use_cache=False).logits[0]
                spec = Spec.load(path)
                with Weights(path,spec) as src:
                    self.assertEqual(src.types,{"F16" if dtype==torch.float16 else "BF16"})
                    layout = placement(spec,32,4,(0,1),True,False)
                    decoder = LocalDecoder([TestDevice(),TestDevice()],spec,src,layout)
                logits = torch.cat([decoder.step(ids[:4],"all"),decoder.step(ids[4:],"all")])
                torch.testing.assert_close(logits,ref,atol=2e-5,rtol=2e-5)


class LocalCLI(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.base = ["--model",str(self.path)]
        self.config = dict(model_type="qwen2",num_hidden_layers=3,hidden_size=16,vocab_size=256,
                           intermediate_size=24,num_attention_heads=4,num_key_value_heads=2,
                           max_position_embeddings=512,tie_word_embeddings=True,eos_token_id=2)
        self.s = self.write()
        self.data = {name:torch.ones(*shape) for name,shape in self.s.shapes()}
        self.file = self.path / "model.safetensors"
        save_file(self.data,self.file)
        write_tokenizer(self.path)

    def write(self,**kwargs):
        (self.path/"config.json").write_text(json.dumps(dict(self.config,**kwargs)))
        return Spec.load(self.path)

    @torch.inference_mode()
    def test_yarn_frequencies(self):
        from transformers import Qwen3Config
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
        # Include large absolute positions, where swapping the order of
        # scaling and taking the reciprocal can give phase drift.
        for params in ({},dict(original_max_position_embeddings=8192),
                       dict(truncate=False,beta_fast=12.0,beta_slow=1.2),
                       dict(mscale=1.75,mscale_all_dim=0.4),dict(mscale=0.0,mscale_all_dim=0.5),
                       dict(mscale=1.75,mscale_all_dim=0.4,attention_factor=1.12),
                       dict(beta_fast=2.,beta_slow=2.,truncate=False)):
            scaling = dict(rope_type="yarn",factor=4.,**params)
            s = self.write(model_type="qwen3",head_dim=32,rope_scaling=scaling,
                           max_position_embeddings=32768,rope_theta=1e6)
            config = Qwen3Config(head_dim=32,max_position_embeddings=32768,rope_theta=1e6)
            config.rope_scaling = scaling
            freq, factor = ROPE_INIT_FUNCTIONS["yarn"](config, torch.device("cpu"))
            cos,sin = rotary_tables(s,32768)
            locations = torch.tensor([0,1,31,512,1023,8191,8192,16385,32767])
            angle = locations.float()[:,None]*freq
            c, t = angle.cos()*factor, angle.sin()*factor
            with self.subTest(params=params):
                torch.testing.assert_close(cos[locations,0],torch.cat([c,c],1),atol=2e-7,rtol=0)
                torch.testing.assert_close(sin[locations,0],torch.cat([-t,t],1),atol=2e-7,rtol=0)

    def test_signed_tables_across_block_boundary(self):
        from .bench_rope import previous
        # One full block followed by an uneven tail, including negative zero.
        for dim in (64,128):
            length = (1 << 20)//dim + 3
            s = self.write(model_type="qwen3",head_dim=dim,rope_theta=1e6,
                           max_position_embeddings=length)
            for a,b in zip(previous(s,length),rotary_tables(s,length),strict=True):
                self.assertEqual(b.shape,(length,1,dim))
                self.assertTrue(b.is_contiguous())
                self.assertTrue(torch.equal(a.view(torch.int32),b.view(torch.int32)))

    def test_scaled_rope_rejects_malformed_config(self):
        yarn = dict(rope_type="yarn",factor=4.)
        for item in (dict(factor=True),dict(factor=0.5),dict(beta_slow=-1),dict(beta_fast=0),
                     dict(beta_fast=2,beta_slow=3),dict(truncate=1),dict(mscale=-0.1),
                     dict(original_max_position_embeddings=513),dict(attention_factor=float("inf")),
                     dict(mscale_all_dim=float("nan")),dict(type="default"),dict(short_factor=[])):
            with self.subTest(item=item), self.assertRaises(ValueError):
                self.write(rope_scaling={**yarn,**item})
        with self.assertRaises(ValueError):
            self.write(rope_scaling=yarn,rope_theta=1.)
        scaling = dict(type="longrope",long_factor=[1.,2.],short_factor=[1.,1.])
        phi = dict(model_type="phi3",original_max_position_embeddings=128)
        for item in (dict(long_factor=[1]),dict(short_factor=1),dict(long_factor=[1,-1]),
                     dict(long_factor=[1,0]),dict(short_factor=[True,1]),dict(factor=3.),
                     dict(rope_type="su"),dict(short_factor=[1.,float("nan")])):
            with self.subTest(item=item), self.assertRaises(ValueError):
                self.write(**phi,rope_scaling={**scaling,**item})
        for original in (0,1,513,True):
            with self.assertRaises(ValueError):
                self.write(model_type="phi3",original_max_position_embeddings=original,rope_scaling=scaling)
        with self.assertRaises(ValueError):
            self.write(rope_scaling=scaling)
        with self.assertRaises(ValueError):
            self.write(**phi,rope_scaling=yarn)

    def test_longrope_aliases_and_memory(self):
        for alias in ("longrope","su","yarn"):
            s = self.write(model_type="phi3",original_max_position_embeddings=128,
                           rope_scaling=dict(type=alias,short_factor=[1.,2.],long_factor=[2.,4.]))
            self.assertEqual(s.longrope_boundary,128)
            plain = replace(s,rope={"rope_type":"default"})
            for limit in (127,128,129,512):
                def size(spec):
                    return [v["weights_and_tables"] for v in placement(spec,limit,8,(0,1),split=1)["stages"]]
                extra = 2*4*128*s.rotary_dim if limit>128 else 0
                self.assertEqual(size(s),[v+extra for v in size(plain)])

    def test_longrope_transfer_audit(self):
        before = dict(host_to_card_bytes=0,card_to_host_bytes=0,peer_bytes=0,readbacks=0,
                      calls=0,device_failed=False)
        # 15 prompt + 7 decode + 18 re-evaluated tokens.
        run = dict(prompt_tokens=15,selected_tokens=8,replayed_tokens=18)
        first = dict(before,host_to_card_bytes=160,calls=100)
        last = dict(before,card_to_host_bytes=64,peer_bytes=40*128*4,readbacks=8,calls=51)
        report = audit([before,before],[first,last],[run],128,18)
        self.assertEqual(report["input_ids"],40)
        for bad in (0,17,19,18.0,True):
            with self.assertRaises(RuntimeError):
                audit([before,before],[first,last],[dict(run,replayed_tokens=bad)],128,18)
        with self.assertRaises(RuntimeError):
            audit([before,before],[first,last],[run],128)

    def test_longrope_case_validation(self):
        v = rope_examples.references()["switch"]
        run = dict(token_ids=v["token_ids"],eos_id=None,prompt_tokens=15,selected_tokens=8,
                   replayed_tokens=18,answer=v["answer"])
        config = dict(family="phi3",hidden=128,rope={"rope_type":"longrope"})
        layout = dict(limit=128,chunk=8,packed_layers=True,packed_head=True)
        transfers = dict(host_token_ids_only=True,host_to_card_bytes=320,card_to_host_bytes=128,
                         peer_bytes=0,readbacks=16,input_ids=80,selected_ids=16)
        sample = dict(config=config,devices=[0],runs=[run,run],prompt_tokens=15,token_budget=8,
                      identical=True,inference_transfers=transfers,layout=layout,
                      backend="kunlun-local-safetensors",hardware_probed=True)
        self.assertEqual(rope_examples.check_case(sample),("switch",(0,),2))
        for changes in (dict(inference_transfers=dict(transfers,input_ids=44)),
                        dict(runs=[run,dict(run,replayed_tokens=0)]),
                        dict(layout=dict(layout,chunk=4)),dict(config=dict(config,rope={"rope_type":"yarn"}))):
            with self.assertRaises(ValueError):
                rope_examples.check_case(dict(sample,**changes))

    def test_dry_run_and_inspect(self):
        with redirect_stdout(StringIO()) as out:
            main([*self.base,"--devices","1,0","--split","2","--dry-run","--system","한국어","11 12"])
        result = json.loads(out.getvalue())
        self.assertEqual(result["devices"],[1,0])
        self.assertFalse(result["hardware_probed"])
        self.assertEqual(result["prompt_tokens"],7)
        self.assertEqual(result["layout"]["stages"][1]["start_layer"],2)
        self.assertEqual(result["layout"]["limit"],70)
        (self.path/"tokenizer.json").unlink()
        with redirect_stdout(StringIO()) as out:
            main([*self.base,"--inspect","--no-pack"])
        result = json.loads(out.getvalue())
        self.assertEqual(result["devices"],[0])
        self.assertTrue(result["layout"]["shared_head"])
        self.assertFalse(result["hardware_probed"])
        with self.assertRaises(ValueError):
            main([*self.base,"--dry-run","11 12"])

    def test_chat_options(self):
        messages = self.path/"messages.json"
        messages.write_text(json.dumps([dict(role=r,content=str(i)) for i,r in
                            enumerate(["system","user","assistant","user"],10)]))
        args = parse([*self.base,"--messages",str(messages),"--thinking"])
        self.assertEqual(encode(args,self.s)[1],[1,6,10,4,11,5,12,4,13,5,7])
        self.assertEqual(encode(parse([*self.base,"--raw","한국어 11 13"]),self.s)[1],[8,11,13])
        self.assertEqual(encode(parse([*self.base,"--no-thinking","11 13"]),self.s)[1],[1,4,11,13,5])
        messages.write_text('[{"role":"user","content":[]}]')
        with self.assertRaises(ValueError):
            render(args)
        (self.path/"tokenizer_config.json").unlink()
        with self.assertRaisesRegex(ValueError,"chat template"):
            render(parse([*self.base,"11"]))
        (self.path/"chat_template.jinja").write_text("{{ messages[0].content }}")
        self.assertEqual(render(parse([*self.base,"11"])),"11")
        with self.assertRaisesRegex(ValueError,"enable_thinking"):
            render(parse([*self.base,"11","--thinking"]))

    def test_unsupported(self):
        for override in (dict(model_type="qwen3_moe"),dict(quantization_config={}),
                         dict(auto_map={"AutoConfig":"x"}),dict(hidden_act="relu"),dict(mlp_bias=True),
                         dict(rope_scaling={"rope_type":"yarn"}),dict(tie_word_embeddings="true"),
                         dict(rope_interleaved=True),dict(num_key_value_heads=3),dict(hidden_size=12),
                         dict(layer_types=["full_attention","sliding_attention","full_attention"]),
                         dict(use_sliding_window=True),dict(eos_token_id=[9,256]),dict(alibi=True),
                         dict(qk_layernorm=True),dict(rope_scaling={"type":"linear","factor":0.5}),
                         dict(model_type="llama",sliding_window=16),dict(add_cross_attention=True)):
            with self.subTest(override=override), self.assertRaises(ValueError):
                self.write(**override)
        for args in ([],[""],["--raw","--thinking","x"],["--inspect","x"],["x","--messages","foo"],
                     ["x","--tokens","0"],["x","--chunk","129"],["x","--stream","--repeat","2"]):
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                parse(args)

    def test_unsupported_architecture_options(self):
        for override in (
            dict(model_type="gemma3"), dict(model_type="gemma3_text",use_bidirectional_attention=True),
            dict(model_type="gemma3_text",attn_logit_softcapping=3),
            dict(model_type="gemma3_text",sliding_window_pattern=0),
            dict(model_type="gemma3_text",rope_local_base_freq=0),
            dict(model_type="gemma2",attn_logit_softcapping=0),
            dict(model_type="gemma2",final_logit_softcapping=-1),
            dict(model_type="gemma2",query_pre_attn_scalar=True),
            dict(model_type="gemma",hidden_act="gelu",hidden_activation="silu"),
            dict(model_type="mistral",attention_bias=True),
            dict(model_type="mistral",sliding_window=5,layer_types=["full_attention"]*3),
            dict(model_type="mistral",layer_types=["sliding_attention"]*2),
            dict(model_type="mistral",sliding_window=0),
            dict(model_type="phi3",partial_rotary_factor=0.25),
            dict(model_type="phi3",partial_rotary_factor=1.5),
            dict(model_type="phi3",rope_scaling={"type":"longrope"}),
            dict(model_type="phi",use_parallel_residual=False),
            dict(model_type="phi",use_bias=False),
            dict(model_type="phi",qk_layernorm=True,head_dim=8),
            dict(model_type="starcoder2",use_bias=False,attention_bias=True),
            dict(model_type="granite",logits_scaling=0),
            dict(model_type="granite",attention_multiplier="1"),
            dict(model_type="granitemoe"), dict(model_type="mixtral"),
            dict(partial_rotary_factor=0.5), dict(embedding_multiplier=1),
            dict(sliding_window=10), dict(sliding_window=10,use_sliding_window=True,max_window_layers=-1),
            dict(use_sliding_window=False,sliding_window=10,layer_types=["sliding_attention"]*3),
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                self.write(**override)

    def test_sliding_placement(self):
        local = self.write(model_type="mistral",sliding_window=5)
        stage = placement(local,512,17)["stages"][0]
        self.assertEqual(stage["kv"],3*2*local.kv_width*4*4)
        self.assertEqual(stage["attention_columns"],21)
        self.assertEqual(stage["sliding_layers"],3)
        mixed = self.write(sliding_window=5,use_sliding_window=True,max_window_layers=1)
        full,short = placement(mixed,512,17,devices=(1,0),split=1)["stages"]
        self.assertEqual(full["kv"],2*mixed.kv_width*4*512)
        self.assertEqual(short["kv"],2*2*mixed.kv_width*4*4)
        self.assertEqual((full["attention_columns"],short["attention_columns"]),(512,21))
        self.assertLess(short["workspace"],full["workspace"])
        gemma = self.write(model_type="gemma3_text",head_dim=4,sliding_window=5,sliding_window_pattern=2)
        self.assertEqual(gemma.sliding_layers,(0,2))
        self.assertEqual(placement(gemma,512,17)["stages"][0]["weights_and_tables"] -
                         placement(replace(gemma,local_theta=None),512,17)["stages"][0]["weights_and_tables"],
                         2*512*4*4)

    def test_result_comparison(self):
        vectors = references()
        v = vectors["mistral"]
        run = dict(token_ids=v["token_ids"],eos_id=None,prompt_tokens=15,selected_tokens=8)
        counters = dict(host_token_ids_only=True,host_to_card_bytes=88,card_to_host_bytes=64,
                        peer_bytes=0,readbacks=8,input_ids=22,selected_ids=8)
        sample = dict(config=dict(family="mistral",hidden=128),devices=[1],runs=[run],
                      prompt_tokens=15,token_budget=8,identical=True,inference_transfers=counters,
                      backend="kunlun-local-safetensors",hardware_probed=True)
        self.assertEqual(check(sample,vectors),("mistral",(1,),1))
        for changes in (dict(hardware_probed=False),dict(identical=False),dict(token_budget=4),
                        dict(devices=[0,1]),dict(runs=[dict(run,token_ids=[1])]),
                        dict(inference_transfers=dict(counters,host_to_card_bytes=100))):
            with self.assertRaises(ValueError):
                check(dict(sample,**changes),vectors)

    def test_templates_and_tokenizer_fail_cleanly(self):
        args = parse([*self.base,"11"])
        template = self.path/"chat_template.jinja"
        template.write_text("{{ raise_exception('bad conversation') }}")
        with self.assertRaisesRegex(ValueError,"local chat template failed"):
            encode(args,self.s)
        template.write_text("{{ invalid.__class__.__mro__ }}")
        with self.assertRaises(ValueError):
            encode(args,self.s)
        template.unlink()
        (self.path/"tokenizer.json").write_text("not a tokenizer")
        with self.assertRaisesRegex(ValueError,"local tokenizer failed"):
            encode(args,self.s)

    def test_generation_config_and_eos(self):
        (self.path/"generation_config.json").write_text('{"eos_token_id":[7,13]}')
        s = Spec.load(self.path)
        self.assertEqual(s.eos,(7,13))
        class StopDevice(TestDevice):
            argmax = staticmethod(lambda logits:13)
        with Weights(self.path,s) as src:
            graph = LocalDecoder([StopDevice()],s,src,placement(s,12,3))
        out = graph.generate([3,5,6,1],4)
        self.assertEqual((out["stop"],out["eos_id"],out["selected_tokens"]),("eos",13,1))
        self.assertEqual(out["token_ids"],[])
        self.assertIsNone(out["post_first_tps"])

    def test_invalid_headers(self):
        for key,val,pattern in ((EMBED,None,"missing"), (FINAL,torch.ones(32),"expected"),
                                (FINAL,torch.ones(16,dtype=torch.int8),"unsupported"),
                                ("stowaway",torch.ones(16),"unexpected")):
            update = self.data.copy()
            if val is None:
                del update[key]
            else:
                update[key] = val
            save_file(update,self.file)
            with self.assertRaisesRegex(ValueError,pattern), Weights(self.path,self.s):
                pass
        save_file(dict(self.data,**{HEAD:torch.zeros_like(self.data[EMBED])}),self.file)
        with Weights(self.path,self.s) as src, self.assertRaisesRegex(ValueError,"tie_word_embeddings"):
            LocalDecoder([TestDevice()],self.s,src,placement(self.s,12,12))

    def test_bad_shards(self):
        index = self.path/"model.safetensors.index.json"
        for name in ("../outer.safetensors","/other.safetensors","x\\file.safetensors","model.bin"):
            index.write_text(json.dumps(dict(weight_map={EMBED:name})))
            with self.assertRaisesRegex(ValueError,"local filenames"), Weights(self.path,self.s):
                pass
        index.write_text(json.dumps(dict(weight_map={EMBED:self.file.name})))
        with self.assertRaisesRegex(ValueError,"misindexed"), Weights(self.path,self.s):
            pass
        index.write_text('{"weight_map":{},"weight_map":{}}')
        with self.assertRaisesRegex(ValueError,"duplicate"), Weights(self.path,self.s):
            pass

    def test_placement(self):
        args = parse(["x"])
        big = replace(self.s,vocab=128256,hidden=3072,ffn=8192,layers=28,dim=128,heads=24,kv=8,
                      max_positions=32768)
        devices, plan = choose(big,args,2048)
        self.assertEqual(devices,(0,1))
        self.assertTrue(all(p["estimated_peak"] <= p["budget"] for p in plan["stages"]))
        self.assertGreater(len(plan["embedding_parts"]),1)
        self.assertGreater(len(plan["head_parts"]),1)
        for kwargs in (dict(devices=(0,)), dict(devices=(0,0)), dict(devices=(0,1),split=28)):
            with self.assertRaises(ValueError):
                placement(big,2048,128,**kwargs)
        with self.assertRaises(ValueError):
            choose(replace(big,layers=180),args,2048)
        with self.assertRaises(ValueError):
            choose(self.s,args,513)
        with self.assertRaises(ValueError):
            main([*self.base,"--dry-run","x","--context","5"])

    def test_transfer_audit(self):
        before = dict(host_to_card_bytes=13,card_to_host_bytes=0,peer_bytes=0,readbacks=0,
                      calls=3,device_failed=False)
        runs = [dict(prompt_tokens=4,selected_tokens=3),dict(prompt_tokens=4,selected_tokens=1)]
        first = dict(before,host_to_card_bytes=53,calls=100)
        last = dict(before,card_to_host_bytes=32,peer_bytes=640,readbacks=4,calls=51)
        report = audit([before,before],[first,last],runs,16)
        self.assertTrue(report["host_token_ids_only"])
        self.assertEqual(report["input_ids"],10)
        for change in (dict(peer_bytes=0),dict(card_to_host_bytes=48),dict(calls=3),dict(device_failed=True)):
            with self.assertRaises(RuntimeError):
                audit([before,before],[first,dict(last,**change)],runs,16)


if __name__ == "__main__":
    unittest.main()
