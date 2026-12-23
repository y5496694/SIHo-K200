"""Exercise one long document, independent questions and live chat over HTTP."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from threading import Thread

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dense27.server import LocalServer,options,resident
from dense27.verify_receipt import verify_sequence
from tests.dense_extended_kv import RETRIEVE,OVERFLOW,text
from tests.dense_server_smoke import check,payload,send


def exercise(port, opts):
    rows=[]
    source=[dict(role='system',content='아래 문서를 참고하여 답하세요.\n'+text(485 if opts.kv_q8 else 321))]
    history=source.copy()
    for turn,(question,answer) in enumerate(RETRIEVE+RETRIEVE[:1]):
        live=turn in (1,3)
        stream=turn in (1,2)
        if not live:
            history=source.copy()
        history.append(dict(role='user',content=question))
        body=payload(question,16,stream)
        body['messages']=history
        status,result=send(body,port=port,timeout=720)
        check(status==200,f'HTTP {status}')
        if stream:
            final,usage=result[-2],result[-1]['usage']
            out=''.join(c['choices'][0]['delta'].get('content','') for c in result[:-1])
        else:
            final,usage=result,result['usage']
            out=final['choices'][0]['message']['content']
        r=final['k200']
        check(r['kv_bf16']==opts.kv_bf16 and r.get('kv_q8',False)==opts.kv_q8 and
              r['context']==opts.context and r['prefill_batch']==opts.prefill_batch and
              r['fast_prefill']==opts.fast_prefill,'wrong cache format')
        check(r['continued_chat']==live and r['fixed_document']!=live,'cache selection')
        check(bool(r['cached_tokens'])==bool(turn) and
              usage['prompt_tokens']==r['prompt_tokens'] and usage['completion_tokens']==r['output_tokens']
              and usage.get('prompt_tokens_details',{}).get('cached_tokens',0)==r['cached_tokens'],'usage')
        history.append(dict(role='assistant',content=out))
        if turn<4:
            invalid=payload(OVERFLOW,16)
            invalid['messages']=history+invalid['messages']
            status,error=send(invalid,port=port)
            check(status==400 and error['error']['code']=='context_length_exceeded','overflow response')
        rows.append(dict(r,answer=out,expected=answer,exact=out.strip()==answer,
                         overflow_checked=turn<4,stream=stream))
        print(json.dumps(rows[-1],ensure_ascii=False),flush=True)
    verify_sequence(rows)
    check(rows[0]['token_ids']==rows[-1]['token_ids'],'prefix restore mismatch')


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--kv-q8',action='store_true',help='Use the 12k Q8 case instead of 8k BF16')
    cli.add_argument('--fast-prefill',action='store_true')
    cli.add_argument('--prefill-batch',type=int,choices=(64,128))
    flags=cli.parse_args()
    extra=['--context','12288','--kv-q8'] if flags.kv_q8 else ['--context','8192','--kv-bf16']
    if flags.fast_prefill:
        extra.append('--fast-prefill')
    if flags.prefill_batch:
        extra+=['--prefill-batch',str(flags.prefill_batch)]
    opts=options(['--cache-prefix','--reuse-chat','--lookup',*extra])
    with LocalServer(0) as http,resident(opts) as worker:
        http.worker=worker
        thread=Thread(target=http.serve_forever,args=(.05,))
        thread.start()
        try:
            exercise(http.server_port,opts)
        finally:
            http.shutdown()
            thread.join()
