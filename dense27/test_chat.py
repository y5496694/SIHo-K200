"""Host-only chat protocol tests. Compile main.cpp against a tracing model in a scratch directory."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from dense27 import qwen


class ChatFlags(unittest.TestCase):
    def test_chat_modes(self):
        chat=qwen.arguments(['--chat'])
        self.assertTrue(chat.interactive and chat.stream and chat.chat)
        self.assertEqual(chat.tokens,128)
        self.assertEqual(chat.mtp,5 if qwen.Q4_MODEL.exists() and qwen.MTP_MODEL.exists() else 0)
        self.assertEqual(qwen.arguments(['--interactive']).mtp,0)
        self.assertEqual(qwen.arguments(['--chat','--batch','1']).mtp,0)
        with patch.object(qwen,'MTP_MODEL',HERE/'missing.gguf'):
            self.assertEqual(qwen.arguments(['--chat']).mtp,0)
        self.assertFalse(qwen.arguments(['--chat','--json']).stream)
        self.assertFalse(qwen.arguments(['--interactive']).chat)
        for flag in ('--cpu-test','--raw'):
            with self.subTest(flag=flag),redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                qwen.arguments(['--chat',flag])

    def test_auto(self):
        if not (qwen.Q4_MODEL.exists() and qwen.MTP_MODEL.exists()):
            self.skipTest('local Q4 and draft required')
        a=qwen.arguments(['--chat','--mtp','auto'])
        self.assertTrue(a.adaptive and a.mtp==5)
        self.assertFalse(qwen.arguments(['--chat','--mtp','5']).adaptive)
        self.assertEqual(qwen.arguments(['--chat','--no-tp-gdn']).mtp,2)
        for flags,depth in (([],7),(['--batch','6'],5),(['--batch','4'],2),
                            (['--no-tp-gdn'],2),(['--no-tp-gdn','--mtp','3'],3)):
            with self.subTest(flags=flags):
                parsed=qwen.arguments(['--chat','--lookup',*flags])
                self.assertEqual((parsed.mtp,parsed.adaptive),(depth,depth>3))
        for extra in (['--batch','2'],['--mtp','1'],['--mtp','auto','--no-tp-gdn']):
            with self.subTest(extra=extra),redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                qwen.arguments(['--chat','--lookup',*extra])
        for extra in (['--mtp','auto','--no-tp-gdn'],['--mtp','7','--batch','6'],
                      ['--mtp','8'],['--fast-prefill','--prefill-batch','64']):
            with self.subTest(extra=extra),redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                qwen.arguments(['--chat',*extra])

    def test_mtp_requires_tp(self):
        self.assertEqual(qwen.arguments(['--chat','--mtp','0']).mtp,0)
        for flags in (['--cpu-test'],['--q6'],['--no-tp-query'],['--batch','2']):
            with self.subTest(flags=flags),redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                qwen.arguments(['a','--mtp','1',*flags])
        with patch.object(qwen,'MTP_MODEL',HERE/'missing.gguf'),redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit):
            qwen.arguments(['a','--mtp','2'])


# No SDK or device calls. The default fake tokenizer maps one UTF-8 byte per
# input token and BOS=256. Output IDs decode to A, B, etc. but are distinct
# from ASCII, making it possible to detect accidental text retokenization.
STUB=r'''
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>
using llama_token=int;
void require(bool ok,const std::string &why){if(!ok)throw std::runtime_error(why);}
#ifdef D27_FILE_VOCAB
#include "llama.h"
#include <sstream>
#include <unistd.h>
#else
struct llama_model{};
using llama_vocab=llama_model;
struct Params{bool vocab_only;int n_gpu_layers;};
Params llama_model_default_params(){return {};}
llama_model *llama_model_load_from_file(const char*,Params){return new llama_model;}
void llama_model_free(llama_model *m){delete m;}
llama_model *llama_model_get_vocab(llama_model *m){return m;}
int llama_vocab_n_tokens(llama_model*){return 248320;}
int llama_model_meta_val_str(llama_model*,const char*,char *p,size_t){std::strcpy(p,"qwen35");return 6;}
int llama_tokenize(llama_model*,const char *s,int len,int *out,int cap,bool bos,bool special){
    require(special,"parse chat markers");
    if(len+bos>cap)return -(len+bos);
    if(bos)out[0]=256;
    for(int i=0;i<len;i++)out[i+bos]=(unsigned char)s[i];
    return len+bos;
}
int llama_token_to_piece(llama_model*,int id,char *out,int,int,bool){*out='A'+id-500;return 1;}
bool llama_vocab_is_eog(llama_model*,int id){return id==1000;}
#endif
int sdk_fill;
void k200_prepare_two_pds(int){}
struct Side {
    struct {int cl=0,q4=0,q6=0,ffn=0,projection_batches=0,ffn_batches=0,segments=0;} counts;
    int bytes=0;
    int id;
    explicit Side(int index):id(index){}
    void select(){}
    void finish(){}
    std::unique_ptr<float[]> storage;
    float *f(size_t words){
        require(!storage,"checkpoint reallocated");
        storage.reset(new float[words]);
        bytes=words*sizeof(float);
        return storage.get();
    }
};
// Exercise the production prefix key and save/restore code. Each simulated
// device buffer contains a single sentinel. Only touch that word in the
// reserved address range so the test stays small.
constexpr int XPU_DEVICE_TO_DEVICE=2;
int xpu_memcpy(float *dst,const float *src,size_t bytes,int kind){
    require(kind==XPU_DEVICE_TO_DEVICE &&
        (bytes==48*128*128*4 || bytes==30720*4 || bytes==5120*4),"checkpoint copy");
    *dst=*src;
    return 0;
}
int xpu_wait(){return 0;}
#define XPU(op) require((op)==0,"transfer failed")
struct Checkpoint {
    Side pd[2]{Side(0),Side(1)};
    int split=32,context=0,draft_depth=0,pending_updates=0;
    bool ffn_add=false,resnorm=false; size_t ffn_add_calls=0;
    bool verifying=false,tp_gdn=false,mtp_cache=false,adaptive=false,draft_kv=false;
    struct Layer {
        struct SideState {float *state,*lag;} gdn[2]{};
        float a=0,b=0,*state=&a,*lag=&b;
    } layers[64];
    float h=0,*history=&h;
#include "prefix.inc"
};
struct Model:Checkpoint {
    bool q6=false,draft_kv_bf16=false;
    int position=0;
    int commits=0;
    int depth=0,limit=501;
    bool reject=false;
    size_t proposed=0,accepted=0,verify_rows=0,verify_calls=0,draft_steps=0;
    size_t cache_rows=0,cache_batches=0,cache_grouped=0;
    int vocab_mode=0;
    size_t score_pairs=0,wasted_scores=0;
    void resume(){
        proposed=accepted=verify_rows=verify_calls=draft_steps=0;
        for(auto &d:pd)d.counts={};
    }
#ifdef D27_FILE_VOCAB
    // Real tokenizer loads the GGUF independently. Never open it as a trace file.
    std::ostringstream trace;
#else
    std::ofstream trace;
#endif
    Model(const char *path,int ctx,int,bool,bool,int,bool,int requested,bool,bool,bool,bool,int fmt){
#ifndef D27_FILE_VOCAB
        trace.open(path);
#endif
        context=ctx;
        draft_kv_bf16=fmt==2 && requested && ctx>14336;
    }
    // Transfer only the token key. Reconstruct the synthetic state on a hit.
    size_t document_file(int fd,bool load,const int *ids,int length){
#ifdef D27_FILE_VOCAB
        const auto bytes=ssize_t(length*sizeof(int));
        if(load){
            std::vector<int> saved(length);
            char tail;
            require(read(fd,saved.data(),bytes)==bytes && read(fd,&tail,1)==0 &&
                    std::equal(saved.begin(),saved.end(),ids),"different disk checkpoint");
            position=length;
            save_prefix(ids,length);
        }else require(write(fd,ids,bytes)==bytes,"checkpoint write failed");
        return size_t(bytes);
#else
        throw std::runtime_error("unexpected document checkpoint");
#endif
    }
    void enable_mtp(const char *path,int requested){
        require(path[0]=='/' && std::ifstream(path).good(),"absolute draft path");
        depth=draft_depth=requested;
    }
    void save_prefix(const int *ids,int length){
        require(position==length,"wrong checkpoint position");
        for(int i=0;i<64;++i){
            *layers[i].state=position+i;
            *layers[i].lag=limit+i;
        }
        h=position;
        Checkpoint::save_prefix(ids,length);
        for(auto &l:layers)*l.state=*l.lag=-1;
        h=-1;
    }
    void restore_prefix(){
        pending_updates=draft_depth;
        Checkpoint::restore_prefix();
        position=int(prefix_ids.size());
        limit=int(*layers[0].lag);
        reject=false;
        require(!pending_updates && (!draft_depth || h==position),"stale MTP state");
        for(int i=0;i<64;++i){
            require(*layers[i].state==(i%4==3?-1:position+i),"state checkpoint");
            require(*layers[i].lag==(i%4==3?-1:limit+i),"lag checkpoint");
        }
        trace<<-2<<" ";
    }
    void reset(){
        position=0;
        limit=501;
        reject=false;
        proposed=accepted=verify_rows=verify_calls=draft_steps=0;
        for(auto &d:pd)d.counts={};
        trace<<-1<<" ";
    }
    int step(const int *ids,int pos,int rows,bool predict){
        require(pos==position,"non-contiguous position");
        position+=rows;
        for(int i=0;i<rows;++i){
            trace<<ids[i]<<" ";
            if(ids[i]=='#')limit=507;
            if(ids[i]=='!')reject=true;
        }
        for(auto &d:pd){d.counts.cl++;d.counts.q4+=rows;d.counts.ffn+=rows;}
        if(!predict)return -1;
        int prev=ids[rows-1];
        return prev<500?500:prev==limit?1000:prev+1;
    }
    std::vector<int> speculate(int next,int pos,int n,const llama_vocab*,PromptLookup*){
        require(n>=1 && n<=depth,"draft depth");
        proposed+=n;draft_steps+=n;verify_rows+=n+1;verify_calls++;
        std::vector<int> result;
        for(int i=0;i<=n;++i){
            next=step(&next,pos++,1,true);
            result.push_back(next);
            if(next==1000 || reject)break;
        }
        accepted+=result.size()-1;
        return result;
    }
};
'''


@unittest.skipUnless(shutil.which('g++'),'needs g++')
class ChatProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root=Path(temp.name)
        (cls.root/'build').mkdir()
        draft=cls.root/'draft.gguf'
        draft.touch()
        weights=patch.object(qwen,'MTP_MODEL',draft)
        weights.start()
        cls.addClassCleanup(weights.stop)
        index=qwen.read_index
        from functools import lru_cache
        reader=patch.object(qwen,'read_index',lru_cache(maxsize=2)(index))
        reader.start()
        cls.addClassCleanup(reader.stop)
        (cls.root/'model.h').write_text(STUB)
        shutil.copyfile(HERE/'lookup.h',cls.root/'lookup.h')
        shutil.copyfile(HERE/'prefix.inc',cls.root/'prefix.inc')
        shutil.copyfile(HERE/'main.cpp',cls.root/'main.cpp')
        subprocess.run(['g++','-std=c++17','main.cpp','-o','build/strict'],cwd=cls.root,check=True)

    def conversation(self,lines,budget=2,context=512,chat=True,stream=False,mtp=0,cache=False,raw=False,
                     document=None,width=None,q8=False):
        trace=self.root/'trace'
        opts=['--chat' if chat else '--interactive','--stream' if stream else '--json',
              '--tokens',str(budget),'--context',str(context),'--mtp',str(mtp)]
        if q8:
            opts.append('--kv-q8')
        if cache:
            opts.append('--cache-prefix')
        if raw:
            opts.append('--raw')
        if document:
            doc=self.root/'input.txt'
            doc.write_text(document)
            opts.extend(['--document',str(doc)])
        if width:
            opts.extend(['--prefill-batch',str(width)])
        args=qwen.arguments(opts)
        args.model=trace
        output,log=io.StringIO(),io.StringIO()
        # Route the wrapper exclusively to the synthetic executable above.
        stub_deps=str(Path.home()/'k200/sdk/xpu-4.33.0/lib64/libxpurt.so.1')
        with patch.object(qwen,'HERE',self.root),patch.object(qwen,'arguments',return_value=args), \
                patch.object(qwen,'os',SimpleNamespace(getenv=lambda key,default=None:'1')), \
                patch.object(subprocess,'check_output',return_value=stub_deps), \
                patch.object(sys,'stdin',io.StringIO('\n'.join(lines+['/quit'])+'\n')), \
                redirect_stdout(output),redirect_stderr(log):
            qwen.main()
        records=output.getvalue().splitlines()
        if not stream:
            records=list(map(json.loads,records))
        return records,list(map(int,trace.read_text().split())),log.getvalue()

    @unittest.skipUnless(qwen.Q4_MODEL.is_file(),'requires a Q4_0 file')
    def test_q8_chat_capacity(self):
        for context,depth,active in ((14336,7,False),(14337,1,True),(16384,7,True),(16384,0,False)):
            records,_,_=self.conversation(['hello'],context=context,mtp=depth,q8=True)
            self.assertIs(records[0].get('draft_kv_bf16',False),active)

    @unittest.skipUnless(qwen.Q4_MODEL.is_file(),'requires a Q4_0 file')
    def test_document_boundary_and_overflow(self):
        doc='공책\n'*27
        for width in (8,64,128):
            rows,_,log=self.conversation(['A'*80,'B'*600,'C'*70],chat=False,document=doc,width=width)
            self.assertIn('문맥 한도',log)
            self.assertNotIn('/reset',log)
            first,other=rows
            self.assertGreater(first['saved_prefix_tokens'],100)
            self.assertLessEqual(first['saved_prefix_tokens'],first['document_prefix_tokens'])
            self.assertEqual(other['cached_tokens'],first['saved_prefix_tokens'])
            split=first['saved_prefix_tokens']
            self.assertEqual(split,first['document_prefix_tokens']//8*8)
            self.assertTrue(first['fixed_document'] and other['fixed_document'])
            spans=(split,first['prompt_tokens']-split)
            expected=sum(n//width+int(width==128 and n%128>=64) for n in spans) if width>8 else 0
            self.assertEqual(first['wide_blocks'],expected)
        rows,_,log=self.conversation(['x'*600,'q','r','/reset','q'],document=doc)
        self.assertIn('문맥 한도',log)
        self.assertEqual(rows[0]['prompt_tokens'],rows[2]['prompt_tokens'])
        self.assertLess(rows[1]['prompt_tokens'],rows[0]['prompt_tokens'])

    @unittest.skipUnless(qwen.Q4_MODEL.is_file(),'requires a Q4_0 file')
    def test_document_tiles_are_independent_of_question_length(self):
        for width in (64,128):
            for depth in (0,2):
                for size in (62,144,195):
                    with self.subTest(width=width,depth=depth,size=size):
                        opts=dict(chat=False,document='d'*size,width=width,mtp=depth,context=1024)
                        lines=['q','x'*96,'y'*284,'q']
                        rows,_,_=self.conversation(lines,**opts)
                        reverse,_,_=self.conversation(lines[::-1][1:],**opts)
                        split=rows[0]['saved_prefix_tokens']
                        self.assertGreaterEqual(split,96)
                        self.assertEqual(reverse[0]['saved_prefix_tokens'],split)
                        self.assertEqual([r['cached_tokens'] for r in rows],[0,split,split,split])
                        self.assertEqual([r['cached_tokens'] for r in reverse],[0,split,split])
                        for r,s in zip(rows[-2::-1],reverse):
                            for key in ('answer','token_ids','prompt_tokens','session_tokens'):
                                self.assertEqual(r[key],s[key])
                        for r in rows+reverse:
                            spans=(r['saved_prefix_tokens'],r['prompt_tokens']-split)
                            full=sum(n//width for n in spans)
                            halves=sum(n%128>=64 for n in spans) if width==128 else 0
                            small=sum((n%64+7)//8 for n in spans)
                            self.assertEqual(r['wide_blocks'],full+halves)
                            self.assertEqual(r['half_block'],bool(halves))
                            self.assertEqual(r['prefill_blocks'],full+halves+small)

    @unittest.skipUnless(qwen.Q4_MODEL.is_file(),'requires a Q4_0 file')
    def test_independent_prefix_restore(self):
        # 127 bytes plus the synthetic BOS form the exact 128-token prefix.
        # Changing # in the suffix also changes the generated response length.
        prefix='d'*127
        first=prefix+'#'+'x'*32
        changed=prefix+'end'
        miss='m'+first[1:]
        short='tiny'
        questions=[first,first,changed,miss,short,miss]
        for depth in (0,2):
            with self.subTest(mtp=depth):
                options=dict(chat=False,raw=True,mtp=depth,budget=5,width=8)
                baseline,_,_=self.conversation(questions,**options)
                records,trace,_=self.conversation(questions,cache=True,**options)
                self.assertEqual([r['cached_tokens'] for r in records],[0,128,128,0,0,0])
                self.assertEqual([r['saved_prefix_tokens'] for r in records],[128,0,0,128,0,128])
                expected=[]
                for prompt,ref,record in zip(questions,baseline,records):
                    self.assertEqual((ref['cached_tokens'],ref['saved_prefix_tokens']),(0,0))
                    self.assertTrue(record['state_reset'] and not record['chat'])
                    self.assertEqual(record['retained_tokens'],0)
                    for key in ('token_ids','eog','prompt_tokens','session_tokens','answer'):
                        self.assertEqual(record[key],ref[key])
                    cached=record['cached_tokens']
                    suffix=[256,*prompt.encode()][cached:]
                    expected+=[-2 if cached else -1,*suffix]
                    expected+=record['token_ids'] if record['eog'] else record['token_ids'][:-1]
                    self.assertEqual(record['prefill_blocks'],(len(suffix)+7)//8)
                    for pd in record['pds']:
                        self.assertEqual(pd['ffn'],record['session_tokens']-cached)
                self.assertEqual(trace,expected)

    @unittest.skipUnless(qwen.Q4_MODEL.is_file(),'requires a Q4_0 file')
    def test_tail_and_cache_layouts(self):
        lines=['p'*(n-1) for n in (63,64,127,128,191,192,256,322)]
        rows,_,_=self.conversation(lines,chat=False,raw=True)
        self.assertEqual([r['half_block'] for r in rows],[False,True,True,False,False,True,False,True])
        self.assertEqual([r['wide_blocks'] for r in rows],[0,1,1,1,1,2,2,3])
        self.assertEqual([r['prefill_blocks'] for r in rows],[8,1,9,1,9,2,2,4])
        saved,_,_=self.conversation(lines,chat=False,raw=True,cache=True)
        self.assertFalse(any(r['half_block'] for r in saved))

    @unittest.skipUnless(qwen.Q4_MODEL.is_file(),'requires a Q4_0 file')
    def test_cache_checks_matrix_width(self):
        for width in (64,128):
            # BOS + 191 tokens leave the 160-token checkpoint in a narrow
            # tail at width 128. At width 64 the checkpoint is 128 instead.
            data=['d'*n for n in (191,211,272,272)]
            rows,_,_=self.conversation(data,chat=False,cache=True,raw=True,width=width)
            self.assertEqual([r['cached_tokens'] for r in rows],
                             [0,160,0,128] if width==128 else [0,128,128,128])
            rows,_,_=self.conversation(['a'*127]*2,chat=False,cache=True,raw=True,width=width)
            self.assertEqual(rows[1]['cached_tokens'],64 if width==64 else 0)

    @unittest.skipUnless(qwen.Q4_MODEL.is_file(),'requires a Q4_0 file')
    def test_checkpoint_near_full_block(self):
        # The stub inserts one BOS token. Verify every point around the
        # threshold, including one-token edits inside the cached region.
        for width in (64,128):
            for tail in (0,23,24,25,28,31,32,33,40):
                length=256+tail
                prompt='q'*(length-1)
                changed=prompt[:254]+'X'+prompt[255:]
                data=[prompt,prompt,changed]
                rows,_,_=self.conversation(data,chat=False,cache=True,raw=True,width=width)
                first,repeat,edit=rows
                expected=256-width if tail<24 else 256+max(0,tail-32)//8*8
                self.assertEqual(first['prefix_tail_min'],24 if 24<=tail<32 else 32)
                self.assertEqual(first['saved_prefix_tokens'],expected)
                self.assertEqual(repeat['cached_tokens'],expected)
                self.assertEqual(edit['cached_tokens'],expected if tail<24 else 0)
                self.assertEqual(first['token_ids'],repeat['token_ids'])

    @unittest.skipUnless(qwen.Q4_MODEL.is_file(),'requires a Q4_0 file')
    def test_prefix_requires_nonempty_suffix(self):
        prefix='a'*127
        prompts=[prefix+'x'*32,prefix,prefix+'z']
        records,_,_=self.conversation(prompts,chat=False,raw=True,cache=True,width=8)
        self.assertEqual([r['cached_tokens'] for r in records],[0,0,96])
        self.assertEqual([r['saved_prefix_tokens'] for r in records],[128,96,0])

    def test_server_variable_budget_and_nonfatal_overflow(self):
        # Exercise the C++ parser against the tracing model in a single process.
        stats=self.root/'server-stats'
        cmd=[self.root/'build/strict',self.root/'server-trace','31','32','32',
             self.root/'server-answer',stats,'1','0','0','8','1']
        with subprocess.Popen(cmd,env={'K200_GUARDED':'1','K200_DENSE_SERVER':'1'},
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT) as p:
            def read_until(marker):
                for line in p.stdout:
                    if line.strip()==marker:
                        return
                self.fail('early EOF from the native worker')
            read_until(b'K200_INTERACTIVE_READY')
            for budget in (2,31,5):
                p.stdin.write(f'1 {budget}\n#'.encode())
                p.stdin.flush()
                read_until(b'K200_INTERACTIVE_DONE')
                record=json.loads(stats.read_text())
                if budget==31:
                    self.assertEqual(record['error'],'context_overflow')
                else:
                    self.assertEqual(record['token_ids'],list(range(500,500+budget)))
                    self.assertTrue(record['state_reset'])
            p.stdin.close()
            self.assertEqual(p.wait(timeout=5),0)

    def test_budget_and_eog(self):
        a,b='안녕','다음'
        first=[-1,256,*qwen.text_prompt(a).encode()]
        rest=list(('<|im_end|>\n'+qwen.text_prompt(b)).encode())
        for budget in (1,2,3):
            with self.subTest(budget=budget):
                (one,two),trace,_=self.conversation([a,b],budget)
                stepped=[500,501][:budget-1]
                carry=[] if budget==3 else [499+budget]
                self.assertEqual(trace,first+stepped+carry+rest+stepped)
                self.assertEqual((one['turn'],two['turn']),(1,2))
                self.assertTrue(one['state_reset'] and not two['state_reset'])
                self.assertTrue(two['chat'] and two['batched_attention'])
                self.assertEqual(one['eog'],budget==3)
                self.assertEqual(one['session_tokens'],len(first)-1+len(stepped))
                self.assertEqual(two['retained_tokens'],one['session_tokens'])
                self.assertEqual(two['prompt_tokens'],len(rest)+len(carry))
                self.assertEqual(two['session_tokens'],len(trace)-1)
                self.assertEqual(two['pds'][0]['ffn'],len(rest)+len(carry)+len(stepped))

    @unittest.skipUnless(qwen.Q4_MODEL.is_file(),'requires a Q4_0 file')
    def test_mtp_chat_keeps_position(self):
        for depth in (1,2,3):
            lines=['#','a','/reset','#','a']
            plain,expected,_=self.conversation(lines,budget=6)
            records,trace,_=self.conversation(lines,budget=6,mtp=depth)
            self.assertEqual(trace,expected)
            self.assertEqual([r['turn'] for r in records],[1,2,1,2])
            self.assertEqual([r['token_ids'] for r in records],[r['token_ids'] for r in plain])
            self.assertEqual(records[0]['verify_calls'],records[1]['verify_calls'])
            self.assertEqual(records[0]['session_tokens'],records[1]['retained_tokens'])

    def test_overflow_preserves_prefix_and_pending_id(self):
        expected,expected_trace,_=self.conversation(['a','b'])
        limit=expected[-1]['session_tokens']+1
        actual,trace,log=self.conversation(['a','x'*500,'longer','b'],context=limit)
        self.assertEqual(log.count('문맥 한도'),2)
        self.assertEqual(trace,expected_trace)
        self.assertEqual([r['turn'] for r in actual],[1,2])
        self.assertEqual(actual[-1]['session_tokens'],limit-1)

    def test_reset_stream_and_independent_mode(self):
        lines=['a','b']
        independent,trace,_=self.conversation(lines,chat=False)
        self.assertTrue(all(r['state_reset'] and not r['chat'] for r in independent))
        records,reset_trace,_=self.conversation(['a','/reset','b'])
        self.assertEqual(reset_trace,trace)
        self.assertEqual([r['turn'] for r in records],[1,1])
        self.assertTrue(all(r['retained_tokens']==0 for r in records))
        answers,stream_trace,log=self.conversation(['a','x'*700,'/reset','b'],stream=True)
        self.assertIn('문맥 한도',log)
        self.assertEqual(answers,['AB','AB'])
        self.assertEqual(stream_trace,trace)

    @unittest.skipUnless(qwen.Q4_MODEL.is_file(),'needs the Q4_0 header')
    def test_mtp_target_matches_single_steps(self):
        # # selects eight target tokens. ! forces rejection on each draft.
        lines=['#','#!','a']
        for budget in (1,2,3,4,5,8,10):
            plain,expected,_=self.conversation(lines,budget,chat=False)
            self.assertNotIn('mtp_depth',plain[0])
            for depth in (1,2,3):
                with self.subTest(budget=budget,depth=depth):
                    actual,trace,_=self.conversation(lines,budget,chat=False,mtp=depth)
                    self.assertEqual(trace,expected)
                    self.assertEqual(len(actual),len(plain))
                    for old,new in zip(plain,actual):
                        for key in ('answer','token_ids','eog','output_tokens','session_tokens'):
                            self.assertEqual(new[key],old[key])
                        self.assertEqual(new['mtp_depth'],depth)
                        self.assertEqual(new['verify_rows'],new['draft_proposed']+new['verify_calls'])
                        self.assertEqual(new['draft_steps'],new['draft_proposed'])
                        self.assertEqual(new['verify_calls']>0,budget>=3)
                        if budget>=2:
                            self.assertGreater(new['post_first_s'],0)
                            self.assertEqual(new['post_first_tps'],(new['output_tokens']-1)/new['post_first_s'])
                    self.assertEqual(actual[1]['draft_accepted'],0)
                    if budget>=3:
                        self.assertGreater(actual[0]['draft_accepted'],0)
                        self.assertEqual(actual[-1]['verify_calls'],1)
        output,_,_=self.conversation(lines,10,chat=False,stream=True,mtp=2)
        self.assertEqual(output,['ABCDEFGH','ABCDEFGH','AB'])


@unittest.skipUnless(shutil.which('g++') and qwen.Q4_MODEL.is_file(),'needs g++ and local vocabulary')
class DocumentRestart(unittest.TestCase):
    """Exercise real Qwen token merging and the native checkpoint decision, without a graph."""
    @classmethod
    def setUpClass(cls):
        station=Path.home()/'k200/qwen4-4pd'
        include=station/'src-kunlun'
        lib=station/'experiments/sdnn-codex-v1/ko-mtp/warm-baseline/owner-review/lib'
        if not (include/'include/llama.h').is_file() or not (lib/'libllama.so.1').is_file():
            raise unittest.SkipTest('station tokenizer library unavailable')
        temp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root=Path(temp.name)
        (cls.root/'build').mkdir()
        fake=cls.root/'quant/build-lib/libkunlunk200.so'
        fake.parent.mkdir(parents=True)
        fake.touch()
        (cls.root/'model.h').write_text(STUB)
        shutil.copyfile(HERE/'main.cpp',cls.root/'main.cpp')
        subprocess.run(['g++','-std=c++17','-DD27_FILE_VOCAB','-I',HERE,
                        '-I',include/'include','-I',include/'ggml/include','main.cpp',
                        lib/'libllama.so.1',lib/'libggml.so.1',lib/'libggml-base.so.1',
                        '-Wl,--disable-new-dtags,-rpath,'+str(lib),'-o','build/strict'],
                       cwd=cls.root,check=True)

    def ask(self,doc,cache,question):
        args=qwen.arguments([question,'--document',str(doc),'--document-cache',str(cache),
                            '--context','16384','--kv-q8','--mtp','0','--tokens','1','--json'])
        output=io.StringIO()
        deps=str(Path.home()/'k200/sdk/xpu-4.33.0/lib64/libxpurt.so.1')
        with patch.object(qwen,'HERE',self.root),patch.object(qwen,'arguments',return_value=args), \
                patch.object(qwen,'os',SimpleNamespace(getenv=lambda key,default=None:'1')), \
                patch.object(subprocess,'check_output',return_value=deps), \
                redirect_stdout(output),redirect_stderr(io.StringIO()):
            qwen.main()
        return json.loads(output.getvalue())

    def restart(self,n,first,again):
        doc=self.root/f'input{n}.txt'
        cache=doc.with_suffix('.kv')
        doc.write_text('가 '*n)
        a=self.ask(doc,cache,first)
        b=self.ask(doc,cache,again)
        self.assertEqual((a['document_cache'],b['document_cache']),('write','read'))
        self.assertEqual(a['saved_prefix_tokens'],b['cached_tokens'])
        self.assertEqual(a['document_bytes'],b['document_bytes'])
        self.assertLess(b['cached_tokens'],b['prompt_tokens'])
        return a,b

    def test_shorter_question(self):
        a,b=self.restart(94,'질문입니다. '*15,'뭐?')
        self.assertGreaterEqual(a['prompt_tokens'],128)
        self.assertLess(b['prompt_tokens'],128)
        self.assertEqual(b['cached_tokens'],96)

    def test_merged_newline(self):
        _,b=self.restart(118,'뭐?','\n질문입니다. '*15)
        self.assertEqual(b['cached_tokens'],120)

    def test_long_document(self):
        _,b=self.restart(16350,'\n설명하세요.','요약하세요.')
        self.assertEqual(b['cached_tokens'],16352)


if __name__=='__main__':
    unittest.main(verbosity=2)
