"""Check 16K Q8 chat over loopback, including SSE, rejected turns and reset.

Run from the project root with the card idle.
    taskset -c 3 ./run --timeout 1000 -- python -B tests/dense_live16.py
"""
import json
from pathlib import Path
import sys
from threading import Thread

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dense27.server import LocalServer, options, resident
from dense27.verify_receipt import verify_sequence
from tests.dense_extended_kv import RETRIEVE, RESET, OVERFLOW, text
from tests.dense_server_smoke import MODEL, check, payload, send


def exercise(port):
    rows=[]
    history=[]
    for turn,(question,expected) in enumerate(RETRIEVE+[RESET]):
        if turn==0:
            question=text(652)+' '+question
        if turn==len(RETRIEVE):
            history.clear()
        live=bool(history)
        stream=turn in (0,2,3)
        body=payload(question,16,stream)
        history.extend(body['messages'])
        body['messages']=history
        status,result=send(body,port=port,timeout=900)
        check(status==200,f'HTTP {status}')
        if stream:
            check(isinstance(result,list) and len(result)>=3 and
                  len({e['id'] for e in result})==1 and result[-1]['choices']==[] and
                  result[0]['choices'][0]['delta']['role']=='assistant','stream framing')
            final,usage=result[-2],result[-1]['usage']
            answer=''.join(c['choices'][0]['delta'].get('content','') for c in result[:-1])
        else:
            final,usage=result,result['usage']
            answer=final['choices'][0]['message']['content']
        r=final['k200']
        check(final['model']==MODEL and final['token_ids']==r['token_ids'] and
              final['choices'][0]['finish_reason']=='stop' and r['eog'],'completion metadata')
        check(r['context']==16384 and r['kv_q8'] and r['draft_kv_bf16'] and r['fast_prefill']
              and r['mtp_depth']==7 and r['adaptive_mtp'],'cache configuration')
        cached=rows[-1]['session_tokens'] if live else 0
        check(r['continued_chat']==live and not r['fixed_document'] and not r['saved_prefix_tokens']
              and r['cached_tokens']==cached,'live session selection')
        check(usage['prompt_tokens']==r['prompt_tokens'] and
              usage.get('prompt_tokens_details',{}).get('cached_tokens',0)==cached and
              usage['completion_tokens']==r['output_tokens'] and
              usage['total_tokens']==r['session_tokens'],'token accounting')
        check(answer.strip()==expected,f'Wanted {expected}, got {answer!r}')
        history.append(dict(role='assistant',content=answer))
        rejected=turn<len(RETRIEVE)
        if rejected:
            invalid=payload(OVERFLOW,16,not stream)
            invalid['messages']=history+invalid['messages']
            status,error=send(invalid,port=port)
            check(status==400 and error['error']['code']=='context_length_exceeded','overflow error')
        rows.append(dict(r,answer=answer,stream=stream,overflow_checked=rejected))
        print(json.dumps(rows[-1],ensure_ascii=False),flush=True)
    verify_sequence(rows)
    check(rows[0]['prompt_tokens']==16173 and rows[-1]['prompt_tokens']==27,'reset length')


def main():
    opts=options(['--context','16384','--kv-q8','--reuse-chat','--lookup','--fast-prefill'])
    with LocalServer(0) as http,resident(opts) as worker:
        http.worker=worker
        thread=Thread(target=http.serve_forever,args=(.05,))
        thread.start()
        try:
            exercise(http.server_port)
        finally:
            http.shutdown()
            thread.join()


if __name__=='__main__':
    main()
