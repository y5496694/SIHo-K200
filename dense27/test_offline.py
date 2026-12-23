"""Low-load structural tests. No model graph, driver access or accelerator tasks."""
import contextlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from dense27.index import MODEL,read_index
from dense27 import qwen
from dense27.qwen import text_prompt
from dense27.residency import plan,estimate
from dense27.verify_receipt import check_report,verify,verify_sequence
Q4=HERE.parent/'dense_quantize/models/Qwen3.8-27B-K200-Q4_0.gguf'


class TestReceipts(unittest.TestCase):
    """Only read archived JSON. These tests do not require the GGUF files."""
    def rows(self,name):
        path=HERE.parent/'results'/name
        if not path.is_file():
            self.skipTest('missing reference '+name)
        text=path.read_text(encoding='utf-8')
        if path.suffix=='.jsonl':
            return [json.loads(line) for line in text.split('\n') if line.strip()]
        return [json.loads(text)]

    def test_token_and_counter_types(self):
        r=self.rows('dense-q4.json')[0]
        self.assertTrue(verify(r)['verified'])
        for token in (True,0.,2.25,-1,248320):
            with self.subTest(token=token),self.assertRaisesRegex(ValueError,'token IDs'):
                verify(dict(r,token_ids=[token,*r['token_ids'][1:]]))
        for key,value in [('token_ids',None),('eog',int(r['eog'])),('greedy',False),
                          ('context',float(r['context'])),('batch',True),('prefill_s',float('nan')),
                          ('post_first_tps',float('inf')),('post_first_tps',r['post_first_tps']+1),
                          ('tp_ffn',int(r['tp_ffn'])),('pds',[{},{}]),('model',[]),('answer',{})]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                verify(dict(r,**{key:value}))
        devices=[dict(pd,cl=float(pd['cl'])) for pd in r['pds']]
        with self.assertRaisesRegex(ValueError,'invalid counter cl'):
            verify(dict(r,pds=devices))

    def test_report_boundaries(self):
        r=self.rows('dense-q4.json')[0]
        line=json.dumps(dict(r,answer='첫째\u2028둘째\u2029끝'),ensure_ascii=False)
        with patch.object(Path,'read_text',return_value=line+'\n'):
            self.assertEqual(check_report(Path('example.jsonl')),[verify(r)])
        with patch.object(Path,'read_text',return_value='{"split":0,'+line[1:]):
            with self.assertRaisesRegex(ValueError,'duplicate receipt key'):
                check_report(Path('example.json'))
        with self.assertRaisesRegex(ValueError,'empty report'):
            verify_sequence([])

    def test_direct_lookup_counters(self):
        rows=self.rows('am-direct.jsonl')
        verify_sequence(rows)
        r=next(row for row in rows if row['lookup_direct_calls'])
        for k in ('lookup_direct_calls','lookup_direct_proposed','lookup_direct_accepted'):
            bad=dict(r)
            del bad[k]
            with self.subTest(key=k),self.assertRaises(ValueError):
                verify(bad)
            with self.assertRaises(ValueError):
                verify(dict(r,**{k:False}))
        for bad in (dict(lookup_direct_calls=0),dict(lookup_direct_proposed=r['lookup_proposed']+1),
                    dict(lookup_direct_accepted=r['lookup_accepted']+1),dict(mtp_kv_only=False)):
            with self.assertRaises(ValueError):
                verify(dict(r,**bad))

        # All earlier direct proposals were full-width. An all-accepted
        # short block would consume the entire remaining answer budget.
        for deficit in (1,r['mtp_depth']):
            short=r['lookup_direct_proposed']-deficit
            with self.assertRaises(ValueError):
                verify(dict(r,lookup_direct_proposed=short,lookup_direct_accepted=short))

    def test_bf16_receipt(self):
        r=self.rows('am-bfstart.jsonl')[0]
        verify(r)
        self.assertTrue(r['kv_bf16'])
        for bad in (dict(kv_bf16=False),dict(kv_bf16=1),dict(context=8193),
                    dict(tp_compact=False),dict(parallel_kv=False)):
            with self.assertRaises(ValueError):
                verify(dict(r,**bad))
        with self.assertRaises(ValueError):
            verify(dict(r,pds=[dict(x,cl=x['cl']-16) for x in r['pds']]))

    def test_document_file_receipts(self):
        for name in ('pm-save4','pm-p8','pm-q8s','pm-q8l'):
            rows=self.rows(name+'.jsonl')
            self.assertEqual(len(verify_sequence(rows)),len(rows))
            first=rows[0]
            wrong='read' if first['document_cache']=='write' else 'write'
            for patch in (dict(document_cache=wrong),dict(document_cache=False),
                          dict(document_bytes=first['document_bytes']-4),
                          dict(document_bytes=float(first['document_bytes'])),
                          dict(document_io_s=float('inf')),dict(document_open_s=-1),
                          dict(document_commit_s=first['elapsed_s']+2),
                          dict(fixed_document=False)):
                with self.subTest(case=name,patch=patch), self.assertRaises(ValueError):
                    verify_sequence([dict(first,**patch),*rows[1:]])
            for key in ('document_cache','document_bytes','document_io_s','document_commit_s','document_open_s'):
                with self.assertRaises(ValueError):
                    verify_sequence([{k:v for k,v in first.items() if k!=key},*rows[1:]])
            with self.assertRaises(ValueError):
                verify_sequence(rows+[first])
            with self.assertRaises(ValueError):
                verify_sequence(rows[1:])

    def test_compact_receipts_limits(self):
        for name in ('pm-q8s','pm-p8'):
            r=self.rows(name+'.jsonl')[0]
            for patch in (dict(context=r['context']+1),dict(shared_kv=False),
                          dict(kv_q8=True,kv_bf16=True),dict(kv_q8=False,kv_bf16=False)):
                with self.assertRaises(ValueError):
                    verify(dict(r,**patch))

    @unittest.skipUnless(Q4.is_file(),'needs Q4_0')
    def test_document_cache_flags(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            source=Path(folder)/'notes.txt'
            source.write_text('한국어 문서 테스트입니다.\n'*100)
            target=source.with_suffix('.kv')
            args=['--document',str(source),'--document-cache',str(target)]
            a=qwen.arguments(['요약해 줘',*args])
            self.assertTrue(a.cache_prefix)
            self.assertEqual(a.document_cache,target)
            for flags in (['--document-cache',str(target)],args+['--chat'],
                          args+['--raw'],args+['--batch','4'],args+['--no-tp-gdn']):
                with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                    qwen.arguments(['질문',*flags])
            self.assertFalse(target.exists())

    def test_long_q8_draft_receipt(self):
        r=self.rows('pm-qchat14.jsonl')[0]
        self.assertTrue(verify(r)['verified'])
        for capacity in (14337,16383,16384):
            self.assertTrue(verify(dict(r,context=capacity,draft_kv_bf16=True))['verified'])
        for patch in (dict(context=16384),dict(context=16384,draft_kv_bf16=False),
                      dict(context=16384,draft_kv_bf16=1),dict(draft_kv_bf16=True),
                      dict(context=16385,draft_kv_bf16=True),
                      dict(context=16384,draft_kv_bf16=True,parallel_kv=False),
                      dict(context=16384,draft_kv_bf16=True,document_prefix_tokens=96)):
            with self.subTest(patch=patch),self.assertRaises(ValueError):
                verify(dict(r,**patch))
        for name in ('pm-q8s','pm-q8l'):
            with self.subTest(case=name), self.assertRaises(ValueError):
                verify(dict(self.rows(name+'.jsonl')[0],context=16384,draft_kv_bf16=True))

    def test_mixed_kv_receipts(self):
        r=self.rows('am-bfstart.jsonl')[0]
        for bad in (dict(kv_q8=True),dict(kv_q8=1),dict(kv_q8=True,kv_bf16=False),
                    dict(kv_bf16=False,shared_kv=True),dict(shared_kv=1)):
            with self.assertRaises(ValueError):
                verify(dict(r,**bad))

    def test_lookup_and_fused_ffn_counts(self):
        rows=self.rows('day-copy-tuned.jsonl')
        self.assertEqual(len(verify_sequence(rows)),len(rows))
        first=rows[0]
        # One call made five learned proposals. Reclassifying it as a
        # lookup leaves four evaluations that no invocation could issue.
        self.assertGreater(first['draft_proposed']-first['lookup_proposed'],first['verify_calls'])
        with self.assertRaisesRegex(ValueError,'lookup draft count'):
            verify(dict(first,lookup_calls=first['verify_calls']))
        for key in ('lookup_calls','lookup_accepted','lookup_proposed','verify_calls','cache_batches'):
            with self.subTest(key=key),self.assertRaises(ValueError):
                verify({k:v for k,v in first.items() if k!=key})
        for key in ('ffn_add_calls','draft_steps','lookup_accepted'):
            with self.subTest(key=key),self.assertRaises(ValueError):
                verify(dict(first,**{key:first[key]+1}))
        with self.assertRaisesRegex(ValueError,'fused residual'):
            verify(dict(first,ffn_add_calls=first['ffn_add_calls']+first['lookup_proposed']))

    def test_lookup_pairs_and_chat(self):
        rows=self.rows('day-stage-lkup.jsonl')
        verify_sequence(rows)
        first,second=rows[:2]
        self.assertEqual(second['lookup_calls'],1)
        with self.assertRaisesRegex(ValueError,'lookup score pairs'):
            verify(dict(second,score_pairs=0,wasted_scores=0))
        for change in ({'model':'other.gguf'},{'tp_compact':not second['tp_compact']}):
            modified=dict(second,**change)
            verify(modified)
            with self.assertRaisesRegex(ValueError,'chat history'):
                verify_sequence([first,modified])

    def test_worker_settings_during_restore(self):
        rows=self.rows('day-local-api.jsonl')
        verify_sequence(rows)
        for first,hit in (rows[:2],rows[-2:]):
            self.assertGreater(hit['cached_tokens'],0)
            for missing in (('ffn_add_calls',),('lookup_calls','lookup_proposed','lookup_accepted')):
                # Fixed-depth workers with and without lookup are both
                # legal standalone. Neither can restore the other's state.
                start=dict(first,adaptive_mtp=False)
                modified={k:v for k,v in dict(hit,adaptive_mtp=False).items() if k not in missing}
                verify(modified)
                with self.subTest(turn=hit['turn'],missing=missing),self.assertRaisesRegex(ValueError,'previous prefix'):
                    verify_sequence([start,modified])
        first,hit=rows[:2]
        self.assertEqual(first['pending_updates'],0)
        devices=[dict(pd,cl=pd['cl']+48) for pd in hit['pds']]
        extra=dict(hit,journal_commits=1,pds=devices)
        verify(extra)
        with self.assertRaisesRegex(ValueError,'previous accepted rows'):
            verify_sequence([first,extra])


class TestDense27(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta,cls.header,cls.index=read_index(MODEL)

    def test_model_geometry(self):
        self.assertEqual(self.meta['general.architecture'],'qwen35')
        self.assertEqual(self.meta['qwen35.attention.recurrent_layers'],[True,True,True,False]*16)
        self.assertEqual(len(self.index),755)
        self.assertEqual(self.header,10988800)
        self.assertEqual(self.index['token_embd.weight']['shape'],[5120,248320])
        self.assertEqual(self.index['token_embd.weight']['bytes'],715161600)
        self.assertEqual(self.index['output.weight']['type'],'Q6_K')
        self.assertEqual(sum(v['bytes'] for v in self.index.values())+self.header,MODEL.stat().st_size)

    def test_template(self):
        try:
            import jinja2
        except ImportError:
            self.skipTest('Jinja2 required only for template comparison')
        text=self.meta['tokenizer.chat_template']
        text=re.sub(r'\{%-? (end)?generation -?%\}','',text)
        compiled=jinja2.Template(text)
        for question in ['서울','대한민국의 수도는?']:
            self.assertEqual(text_prompt(question),
                compiled.render(messages=[dict(role='user',content=question)],
                                enable_thinking=False,add_generation_prompt=True))

    def test_layout(self):
        for split,tp in [(34,False),(39,True)]:
            placement=estimate(self.index,512,split,tp)
            self.assertEqual(sum(d['kv'] for d in placement),16*2048*4*512)
            self.assertEqual(sum(d['recurrent'] for d in placement),48*(48*128*128+30720)*4)
            self.assertGreater(min(d['remaining_before_runtime'] for d in placement),250<<20)
        invalid=estimate(self.index,512,32,False)
        self.assertLess(invalid[1]['remaining_before_runtime'],0)

    def test_cli_defaults(self):
        args=qwen.arguments(['질문'])
        preferred=Q4 if Q4.is_file() else MODEL
        self.assertEqual(args.model,preferred.resolve())
        self.assertEqual(args.split,32 if preferred==Q4 else 39)
        self.assertTrue(args.tp_ffn)
        self.assertEqual(args.batch,8)
        self.assertEqual(args.tp_query,qwen.TP_QUERY_DEFAULT and preferred==Q4)
        self.assertFalse(args.cpu_test)
        self.assertFalse(args.cache_prefix)
        self.assertEqual(args.tp_gdn,args.tp_query)
        self.assertEqual(args.parallel_kv,args.tp_attention)
        self.assertEqual(args.prefill_batch,128 if args.tp_query else args.batch)
        with patch.object(qwen,'read_index',return_value=(self.meta,self.header,self.index)):
            for extra,tp,split in [([],True,39),(['--no-tp-ffn'],False,34),
                                   (['--pair'],False,34),(['--cpu-test'],False,34)]:
                alt=qwen.arguments(['질문','--q6',*extra])
                self.assertEqual(alt.model,MODEL.resolve())
                self.assertEqual((alt.tp_ffn,alt.split),(tp,split))
                self.assertEqual(alt.batch,8 if tp else 1)
                self.assertFalse(alt.tp_query)
            with patch.object(qwen,'Q4_MODEL',Q4.with_suffix('.absent')):
                self.assertEqual(qwen.arguments(['질문']).model,MODEL.resolve())

    def test_cli_rejections(self):
        for flags in [['--inter'],['--tok','2'],['--json','--stream'],['--cpu-test','--tp-ffn'],
                      ['--tp-ffn','--no-tp-ffn'],['--q6','--model',str(MODEL)],
                      ['--q6','--no-tp-ffn','--split','32'],['--batch','17'],['--batch','0'],
                      ['--tp-query','--no-tp-query'],['--tp-query','--q6'],
                      ['--tp-query','--cpu-test'],['--tp-query','--no-tp-ffn'],
                      ['--no-tp-query','--tp-gdn'],['--no-tp-attention','--parallel-kv'],
                      ['--prefill-batch','128','--context','96'],['--local-output','--prefill-batch','64'],
                      ['--tp-query','--batch','9'],['--tp-query','--split','31']]:
            with self.subTest(flags=flags),contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as failure:
                qwen.arguments(['질문',*flags])
            self.assertEqual(failure.exception.code,2)

    @unittest.skipUnless(Q4.exists(),'needs local Q4_0 header')
    def test_wide_budget(self):
        m,h,t=read_index(Q4)
        with patch.object(qwen,'read_index',return_value=(m,h,t)):
            opts=qwen.arguments(['--interactive','--cache-prefix','--context','4096','--mtp','3'])
            self.assertEqual((opts.prefill_batch,opts.batch),(128,8))
            self.assertTrue(opts.tp_gdn and opts.tp_attention and opts.parallel_kv)
            opts=qwen.arguments(['--interactive','--no-tp-gdn','--no-parallel-kv','--prefill-batch','8'])
            self.assertEqual(opts.prefill_batch,8)
            self.assertFalse(opts.tp_gdn or opts.parallel_kv)
            self.assertEqual(qwen.arguments(['x','--context','96']).prefill_batch,8)
            self.assertEqual(qwen.arguments(['x','--local-output']).prefill_batch,8)
        budget=estimate(t,4096,32,True,8,True,3,True,True,128,True,True)
        self.assertGreater(min(r['remaining_before_runtime'] for r in budget),144<<20)
        for kwargs in ({'tp_gdn':True},{'parallel_kv':True},{'prefill_batch':64}):
            with self.assertRaises(ValueError):
                estimate(t,512,32,True,8,False,**kwargs)

    @unittest.skipUnless(Q4.exists(),'needs local Q4_0 header')
    def test_prefix_settings_and_workspace(self):
        meta,header,index=read_index(Q4)
        with patch.object(qwen,'read_index',return_value=(meta,header,index)):
            flags=['--interactive','--cache-prefix']
            options=qwen.arguments(flags)
            self.assertTrue(options.cache_prefix and options.tp_query)
            self.assertFalse(options.chat)
            for args in (['질문','--cache-prefix'],['--chat','--cache-prefix'],
                         flags+['--cpu-test'],flags+['--no-tp-query'],
                         flags+['--batch','9'],flags+['--no-tp-ffn']):
                with self.subTest(args=args),contextlib.redirect_stderr(io.StringIO()), \
                        self.assertRaises(SystemExit) as err:
                    qwen.arguments(args)
                self.assertEqual(err.exception.code,2)
        with patch.object(qwen,'read_index',return_value=(self.meta,self.header,self.index)), \
                contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            qwen.arguments(['--interactive','--q6','--cache-prefix'])
        for depth in (0,1,2,3):
            baseline=estimate(index,2048,32,True,8,True,depth)
            cache=estimate(index,2048,32,True,8,True,depth,cache_prefix=True)
            for pd,(old,new) in enumerate(zip(baseline,cache)):
                extra=24*(48*128*128+30720)*4+(5120*4 if pd==1 and depth else 0)
                for key in ('kv','weights','recurrent'):
                    self.assertEqual(new[key],old[key])
                self.assertEqual(new['workspace']-old['workspace'],extra)
                self.assertEqual(new['total']-old['total'],extra)
                self.assertEqual(old['remaining_before_runtime']-new['remaining_before_runtime'],extra)
        with self.assertRaises(ValueError):
            estimate(index,2048,32,True,8,False,cache_prefix=True)

    @unittest.skipUnless((HERE.parent/'results/dense-q4.json').exists(),'live reference absent')
    def test_optimized_receipts(self):
        for name in ('prod2','prod4k','prod-doc','prod-window'):
            path=HERE.parent/('results/dense27-'+name+'.jsonl')
            if not path.exists():
                continue
            rows=list(map(json.loads,path.read_text().splitlines()))
            if not rows:
                continue
            verify_sequence(rows)
            r=rows[0] if name!='prod2' else rows[-1]
            self.assertTrue(r['tp_gdn'] and r['gdn_pair'] and r['wide_blocks']>0)
            for key in ('half_block','tp_gdn','tp_attention','gdn_pair','attention_16'):
                with self.subTest(name=name,key=key),self.assertRaises(ValueError):
                    verify(dict(r,**{key:not r[key]}))
            with self.assertRaises(ValueError):
                verify(dict(r,wide_blocks=r['wide_blocks']+1))
            for side in (0,1):
                devices=[dict(d) for d in r['pds']]
                devices[side]['segments']+=16
                devices[side]['cl']+=16
                with self.assertRaises(ValueError):
                    verify(dict(r,pds=devices))
        path=HERE.parent/'results/dense27-prod-doc.jsonl'
        if path.exists():
            rows=list(map(json.loads,path.read_text().splitlines()))
            if len(rows)>=2:
                with self.assertRaises(ValueError):
                    verify_sequence([rows[0],dict(rows[1],matrix_owners=False)])

    @unittest.skipUnless((HERE.parent/'results/eve-xopt4k.jsonl').is_file(),'needs a 4096-token receipt')
    def test_draft_kv_and_residual_receipt(self):
        path=HERE.parent/'results/eve-xopt4k.jsonl'
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        verify_sequence(rows)
        row=rows[0]
        self.assertTrue(row['mtp_kv_only'] and row['resnorm'] and row['cache_batches'])
        for key in ('resnorm','mtp_kv_only','mtp_cache'):
            for value in (False,1,'true'):
                with self.subTest(key=key,value=value),self.assertRaises(ValueError):
                    verify(dict(row,**{key:value}))
        for pd,field in ((0,'cl'),(1,'cl'),(1,'projection_batches'),(1,'q4')):
            devices=[dict(d) for d in row['pds']]
            devices[pd][field]+=1
            with self.subTest(pd=pd,field=field),self.assertRaises(ValueError):
                verify(dict(row,pds=devices))
        self.assertTrue(rows[1]['continued_chat'] or rows[1]['retained_tokens'])
        for key in ('mtp_kv_only','resnorm'):
            with self.assertRaises(ValueError):
                verify_sequence([row,dict(rows[1],**{key:False})])

    @unittest.skipUnless((HERE.parent/'results/dense27-night-live-auto.jsonl').exists(),'needs a live adaptive receipt')
    def test_adaptive_receipt(self):
        row=json.loads((HERE.parent/'results/dense27-night-live-auto.jsonl').read_text().splitlines()[0])
        verify(row)
        damaged={k:v for k,v in row.items() if k not in ('journal_commits','pending_updates')}
        with self.assertRaisesRegex(ValueError,'journal counters'):
            verify(damaged)
        for key,value in (('packed_gdn',False),('mtp_cache',False),('vocab_mode',1),
                          ('wasted_scores',row['wasted_scores']+1),('score_pairs',0),
                          ('adaptive_mtp',1)):
            with self.subTest(key=key),self.assertRaises(ValueError):
                verify(dict(row,**{key:value}))

    @unittest.skipUnless((HERE.parent/'results/dense27-prod2.jsonl').exists(),'needs a split Q4 receipt')
    def test_paired_vocab_receipt(self):
        rows=list(map(json.loads,(HERE.parent/'results/dense27-prod2.jsonl').read_text().splitlines()))
        base=next(r for r in rows if 0<r['draft_accepted']<r['draft_proposed'] and r['verify_calls']>=2)
        tiles=base['vocab_tiles_per_pd']
        devices=[dict(d,q4=d['q4']+(1-base.get('wasted_scores',0))*tiles) for d in base['pds']]
        record=dict(base,vocab_mode=2,score_pairs=2,wasted_scores=1,pds=devices)
        self.assertTrue(verify(record)['verified'])
        for change in ({'score_pairs':0},{'wasted_scores':0},{'wasted_scores':True},{'vocab_mode':1},
                       {'score_pairs':record['draft_accepted']+2},
                       {'pds':[dict(d,cl=d['cl']+1) for d in devices]}):
            with self.subTest(fields=tuple(change)),self.assertRaises(ValueError):
                verify(dict(record,**change))

    @unittest.skipUnless((HERE.parent/'results/dense-q4.json').exists(),'live reference absent')
    def test_reference_receipt(self):
        record=json.loads((HERE.parent/'results/dense-q4.json').read_text())
        self.assertTrue(verify(record)['verified'])
        record['pds'][1]['cl']-=1
        with self.assertRaises(ValueError):
            verify(record)

    @unittest.skipUnless((HERE.parent/'results/dense27-mix2.jsonl').exists(),'needs verified draft rows')
    def test_journal_receipts(self):
        records=list(map(json.loads,(HERE.parent/'results/dense27-mix2.jsonl').read_text().splitlines()))
        verify_sequence(records)
        with self.assertRaises(ValueError):
            verify(dict(records[0],pending_updates=1))
        with self.assertRaises(ValueError):
            verify(dict(records[4],pending_updates=0))
        with self.assertRaises(ValueError):
            verify(dict(records[4],context=records[4]['session_tokens']))
        first=dict(records[4],chat=True,turn=1)
        following=dict(records[4],chat=True,turn=2,state_reset=False,
                       retained_tokens=first['session_tokens'],session_tokens=2*first['session_tokens'],
                       pds=[dict(pd,cl=pd['cl']-48-i) for i,pd in enumerate(first['pds'])])
        self.assertTrue(verify(following)['verified'])
        with self.assertRaisesRegex(ValueError,'previous accepted rows'):
            verify_sequence([first,following])
        following['journal_commits']=1
        for pd in following['pds']:
            pd['cl']+=24
        self.assertEqual(len(verify_sequence([first,following])),2)

    @unittest.skipUnless((HERE.parent/'results/dense27-night-doc-fixed.jsonl').exists(),'needs document replay')
    def test_document_receipts(self):
        path=HERE.parent/'results/dense27-night-doc-fixed.jsonl'
        rows=list(map(json.loads,path.read_text().splitlines()))
        verify_sequence(rows)
        first,second,third=rows[:3]
        self.assertTrue(all(r['fixed_document'] for r in rows))
        self.assertEqual(first['saved_prefix_tokens'],first['document_prefix_tokens']//8*8)
        self.assertGreater(second['prompt_tokens']//128,first['prompt_tokens']//128)
        self.assertGreater(third['wide_blocks'],1)
        with self.assertRaisesRegex(ValueError,'prefix matrix width'):
            verify(dict(second,fixed_document=False))
        with self.assertRaisesRegex(ValueError,'previous prefix'):
            verify_sequence([dict(first,fixed_document=False),second])
        with self.assertRaisesRegex(ValueError,'64-row tail'):
            verify(dict(second,half_block=not second['half_block']))
        with self.assertRaisesRegex(ValueError,'checkpoint boundary'):
            verify(dict(first,saved_prefix_tokens=first['saved_prefix_tokens']-8))

    @unittest.skipUnless((HERE.parent/'results/dense27-prefix.jsonl').exists(),'needs prefix replay')
    def test_prefix_receipts(self):
        rows=list(map(json.loads,(HERE.parent/'results/dense27-prefix.jsonl').read_text().splitlines()))
        self.assertEqual(len(verify_sequence(rows)),7)
        first,hit=rows[:2]
        self.assertEqual(verify(hit)['prompt_blocks'],4)
        with self.assertRaisesRegex(ValueError,'checkpoint boundary'):
            verify(dict(first,saved_prefix_tokens=first['saved_prefix_tokens']-8))
        with self.assertRaisesRegex(ValueError,'previous prefix'):
            verify_sequence([hit])
        with self.assertRaisesRegex(ValueError,'previous prefix'):
            verify_sequence([first,dict(hit,context=2048)])
        with self.assertRaisesRegex(ValueError,'previous prefix'):
            verify_sequence([*rows,dict(hit,turn=8)])
        with self.assertRaisesRegex(ValueError,'journal commits'):
            verify(dict(hit,journal_commits=1))

    @unittest.skipUnless(Q4.exists(),'optional all-Q4_0 model')
    def test_new_output_head(self):
        model=plan(Q4,512,32,True,1)
        self.assertEqual(model['output_type'],'Q4_0')
        self.assertEqual(model['file_bytes'],15149081856)
        self.assertEqual([d['total'] for d in model['pd_bytes']],[7692398592,7697838080])

    @unittest.skipUnless(Q4.exists(),'optional all-Q4_0 model')
    def test_query_split(self):
        meta,header,index=read_index(Q4)
        with patch.object(qwen,'read_index',return_value=(meta,header,index)):
            for batch in (1,3,8):
                args=qwen.arguments(['질문','--tp-query','--batch',str(batch)])
                self.assertTrue(args.tp_query)
                self.assertTrue(args.tp_attention)
                self.assertEqual(args.batch,batch)
                self.assertEqual(args.split,32)
                sharded=estimate(index,512,32,True,batch,True)
                local=estimate(index,512,32,True,batch,False)
                self.assertEqual(sum(d['weights'] for d in sharded),
                                 sum(d['weights'] for d in local)+(48*256-8*192)*5120*9//16)
                self.assertLess(abs(sharded[0]['weights']-sharded[1]['weights']),4<<20)
                self.assertEqual(args.context,2048)
                half=estimate(index,512,32,True,batch,True,tp_attention=True)
                for original,part in zip(sharded,half):
                    self.assertEqual(part['kv'],original['kv'])
                    self.assertEqual(part['total']-original['total'],8*2*256*4)
            self.assertFalse(qwen.arguments(['질문','--no-tp-query']).tp_query)
            self.assertFalse(qwen.arguments(['질문','--no-tp-attention']).tp_attention)
            self.assertFalse(qwen.arguments(['질문','--no-tp-query']).tp_attention)
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                qwen.arguments(['질문','--no-tp-query','--tp-attention'])
        for i in range(64):
            name='attn_q' if i%4==3 else 'attn_qkv_gate'
            n=12288 if i%4==3 else 16384
            row=index[f'blk.{i}.{name}.weight']
            self.assertEqual(row['shape'],[5120,n])
            self.assertEqual(row['type'],'Q4_0')
            self.assertEqual(row['bytes']//2,(n//2)*5120//32*18)
        for split,tp,batch in [(32,False,1),(33,True,8),(32,True,16)]:
            with self.assertRaises(ValueError):
                estimate(index,512,split,tp,batch,True)
        with self.assertRaises(ValueError):
            estimate(self.index,512,32,True,8,True)

    @unittest.skipUnless(Q4.exists(),'needs local Q4_0 header')
    def test_draft_residency(self):
        _,_,index=read_index(Q4)
        previous=None
        for depth in range(4):
            plan=estimate(index,2048,32,True,8,True,depth)
            self.assertGreater(min(d['remaining_before_runtime'] for d in plan),144*1024**2)
            if depth>1:
                for i in range(2):
                    self.assertEqual(plan[i]['total']-previous[i]['total'],24*4*30720)
            previous=plan
        for depth,batch in ((3,3),(1,2),(4,8)):
            with self.assertRaises(ValueError):
                estimate(index,2048,32,True,batch,True,depth)

    @unittest.skipUnless(Q4.exists(),'needs local Q4_0 header')
    def test_extended_draft(self):
        _,_,index=read_index(Q4)
        for depth in range(4,8):
            pair=[]
            for length in (4095,4096):
                opts=qwen.arguments(['--chat','--context',str(length),'--mtp',str(depth)])
                self.assertTrue(opts.tp_gdn and opts.tp_attention)
                pair.append(estimate(index,length,32,True,8,True,depth,False,True,128,True,True))
            self.assertEqual(pair[0][0]['kv'],pair[1][0]['kv'])
            self.assertEqual(pair[1][1]['kv']-pair[0][1]['kv'],8192)
            self.assertGreater(min(pd['remaining_before_runtime'] for pd in pair[1]),144<<20)
        with self.assertRaises(ValueError):
            estimate(index,4096,32,True,8,True,8,False,True,128,True,True)

    @unittest.skipUnless(Q4.exists(),'needs local Q4_0 header')
    def test_long_draft_memory(self):
        _,_,index=read_index(Q4)
        for depth in range(4):
            small=estimate(index,2048,32,True,8,True,depth)
            long=estimate(index,4096,32,True,8,True,depth)
            for i in range(2):
                self.assertGreater(long[i]['remaining_before_runtime'],250<<20)
                self.assertEqual(long[i]['weights']-small[i]['weights'],
                                 (1-2*i)*int(bool(depth))*15872*2880)
                self.assertEqual(long[i]['kv'],small[i]['kv']*2)
            self.assertLess(abs(long[0]['total']-long[1]['total']),4<<20)
            with self.assertRaises(ValueError):
                estimate(index,4097,32,True,8,True,depth)
        with self.assertRaises(ValueError):
            estimate(index,2049,32,True,8,False)

    @unittest.skipUnless(Q4.exists(),'needs local Q4_0 header')
    def test_compact_kv_residency(self):
        from dense27 import server
        _,_,index=read_index(Q4)
        for capacity in (4095,4096,7168,7169,8191,8192):
            for mtp,cache,width in ((0,True,128),(7,False,128),(7,True,64 if capacity>7168 else 128)):
                pds=estimate(index,capacity,32,True,8,True,mtp,cache,True,width,True,True,True)
                for i,pd in enumerate(pds):
                    self.assertGreaterEqual(pd['remaining_before_runtime'],176<<20)
                    self.assertEqual(pd['kv'],16*((capacity+1)//2)*4096+bool(mtp)*i*capacity*8192)
        for mtp,q8 in [(m,q) for m in range(8) for q in (False,True)]:
            for cache in (True,False):
                cap=((8192 if cache else 9216) if mtp else (12288 if cache else 14336))
                if q8:
                    cap=12288 if mtp and cache else 16384
                small=cache and 0<mtp<=3
                width_default=64 if small else 128
                for width in (8,64,128):
                    if small and width==128:
                        with self.assertRaises(ValueError):
                            estimate(index,cap,32,True,8,True,mtp,cache,True,width,True,True,not q8,q8)
                        continue
                    pds=estimate(index,cap,32,True,8,True,mtp,cache,True,width,True,True,not q8,q8)
                    draft=(cap+128)*4096 if q8 and cap>14336 else cap*8192
                    for i,pd in enumerate(pds):
                        self.assertEqual(pd['kv'],16*((cap+1)//2)*(2304 if q8 else 4096)+
                                         bool(mtp)*i*draft)
                    self.assertGreaterEqual(min(pd['remaining_before_runtime'] for pd in pds),176<<20)
                with self.assertRaises(ValueError):
                    estimate(index,cap+1,32,True,8,True,mtp,cache,True,128,True,True,not q8,q8)
                args=['--context',str(cap),'--kv-q8' if q8 else '--kv-bf16','--mtp',str(mtp)]
                if cache:args.append('--cache-prefix')
                self.assertEqual(server.options(args).prefill_batch,width_default)
                blocked=args.copy()
                blocked[1]=str(cap+1)
                with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                    server.options(blocked)
                if not mtp or qwen.MTP_MODEL.is_file():
                    self.assertEqual(qwen.arguments(args+['--interactive']).prefill_batch,width_default)
                    with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                        qwen.arguments(blocked+['--interactive'])
        with self.assertRaises(ValueError):
            estimate(index,4096,32,True,8,True,0,True,True,128,True,True,True,True)
        for fn in (server.options,qwen.arguments):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                fn(['--kv-q8','--kv-bf16'])
        args=['--context','8192','--kv-bf16','--cache-prefix','--mtp','auto','--lookup']
        self.assertEqual(server.options(args+['--fast-prefill']).prefill_batch,128)
        self.assertEqual(server.options(args+['--prefill-batch','64']).prefill_batch,64)
        for flag in (['--no-parallel-kv'],['--no-tp-gdn']):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                server.options(args+flag)
        if qwen.MTP_MODEL.is_file():
            self.assertEqual(qwen.arguments(args+['--interactive','--fast-prefill']).prefill_batch,128)
            for flag in (['--no-parallel-kv'],['--no-compact'],['--no-tp-gdn']):
                with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                    qwen.arguments(args+['--interactive']+flag)

    @unittest.skipUnless(Q4.exists(),'needs local Q4_0 header')
    def test_long_q8_draft_budget(self):
        _,_,index=read_index(Q4)
        before=None
        for cap in (14336,14337,16383,16384):
            pds=estimate(index,cap,32,True,8,True,7,False,True,128,True,True,False,True)
            self.assertEqual(pds[0]['kv'],16*((cap+1)//2)*2304)
            self.assertEqual(pds[1]['kv']-pds[0]['kv'],cap*8192 if cap==14336 else (cap+128)*4096)
            if before is None:
                before=pds
            for i,pd in enumerate(pds):
                # Count moved 32-row blocks independently in bytes.
                block=32*2880
                old=(14336-4096)*4096//block
                new=(cap-4096)*4096//block-((cap-128)*2048//block if cap>14336 else 0)
                self.assertEqual(pd['weights']-before[i]['weights'],(1-2*i)*(new-old)*block)
                self.assertGreaterEqual(pd['remaining_before_runtime'],176<<20)
        if qwen.MTP_MODEL.is_file():
            a=qwen.arguments(['--chat','--context','16384','--kv-q8','--lookup','--mtp','auto'])
            self.assertTrue(a.adaptive and a.mtp==7 and a.parallel_kv and not a.cache_prefix)

    @unittest.skipUnless((HERE/'build/images.h').exists(),'compile XTDK images first')
    def test_images(self):
        names=('token rms add glu conv decay delta gate rope attn attnb unpack pick zero '
               'rmsb addb convb decayb deltab gateb convv deltav top top_reduce defer commit '
               'filter mixgate norms norm_apply ropeb attnh ropeh joinh deltap deferp commitp deltaw merge segments collect attnh16 '
               'filterh mixgateh gdnjoin decayh deltah deferh commith npack nfinish ndelta ndefer verifyh replayh mtpcat mtpkv ffnadd resnorm kvbf kvq8 draftbf segmentsbf').split()
        images=(HERE/'build/images.h').read_text()
        for name in names:
            self.assertIn('blob_'+name+'[',images)
            source=HERE/'build'/('d27_'+name)
            asm=source.with_suffix('.s').read_text()
            self.assertEqual(source.with_suffix('.entry').read_text().strip(),source.name)
            self.assertNotRegex(asm,r'lm2sm|sm2lm|\.shared')
            frames=list(map(int,re.findall(r'addi\s+sp,\s*sp,\s*-(\d+)',asm)))
            limit=int(re.search(r'addi\s+sp,\s*zero,\s*(\d+)',asm)[1])
            self.assertTrue(0<sum(frames)<limit)
            self.assertLessEqual(sum(frames),13*1024,name)
            padded=((source.with_suffix('.bin').stat().st_size+255)//256+1)*256
            self.assertLessEqual(padded,8192,name)

    @unittest.skipUnless((HERE/'build/strict').exists(),'compile both binaries first')
    def test_transport_isolation(self):
        for name in ['offline','strict']:
            deps=subprocess.check_output(['/lib64/ld-linux-x86-64.so.2','--list',
                                           HERE/'build'/name],text=True,env={})
            self.assertEqual('libxpurt.so.1' in deps,name=='strict')
            self.assertEqual('libkunlunk200' in deps,name=='strict')


if __name__=='__main__':
    unittest.main(verbosity=2)
