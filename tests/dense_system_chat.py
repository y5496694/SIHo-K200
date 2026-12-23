"""Repeat variable-length independent questions against a long initial system message."""
import argparse
import json
from pathlib import Path
import sys
from threading import Thread

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dense27.server import LocalServer,options,resident
from dense27.verify_receipt import verify_sequence
from tests.dense_document_prompts import document,varying_questions
from tests.dense_server_smoke import check,payload,send


def cases(i,count):
    name=('파란새','노란별','민들레','해바라기')[i%4]
    color=('초록색','분홍색','빨간색','주황색')[i%4]
    system=('아래 문서를 참고하여 사용자의 질문에 답하세요.\n'+document(count)).replace('파란새',name).replace('초록색',color)
    for q,expected in varying_questions():
        yield system,q,name if expected=='파란새' else color


def run(port,counts):
    rows=[]
    for i,count in enumerate(counts):
        for j,(system,question,expected) in enumerate(cases(i,count)):
            stream=j%2==1
            body=payload(question,16,stream)
            body['messages'].insert(0,dict(role='system',content=system))
            status,result=send(body,port=port)
            check(status==200,f'HTTP {status}')
            if stream:
                final,usage=result[-2],result[-1]['usage']
                answer=''.join(c['choices'][0]['delta'].get('content','')for c in result[:-1])
            else:
                final,usage=result,result['usage']
                answer=final['choices'][0]['message']['content']
            r=final['k200']
            check(usage['prompt_tokens']==r['prompt_tokens'] and
                  usage.get('prompt_tokens_details',{}).get('cached_tokens',0)==r['cached_tokens'] and
                  usage['completion_tokens']==r['output_tokens'],'usage')
            check(not r['continued_chat'] and (j or not r['cached_tokens']),'stale system message')
            rows.append(dict(r,stream=stream,answer=answer,expected=expected,exact=answer.strip()==expected))
            print(json.dumps(rows[-1],ensure_ascii=False),flush=True)
    verify_sequence(rows)


def mixed(port):
    """Live continuation and a rejected turn must leave the document usable."""
    rows=[]
    for idx in range(2):
        turns=list(cases(idx,26))
        system=turns[0][0]
        root=[dict(role='system',content=system)]
        for j,live in enumerate((False,True,True,False,True,False)):
            _,text,expected=turns[j%len(turns)]
            body=payload(text,16)
            if not live:
                history=root.copy()
            history.append(dict(role='user',content=text))
            body['messages']=history
            status,result=send(body,port=port)
            check(status==200,f'HTTP {status}')
            answer=result['choices'][0]['message']['content']
            r=result['k200']
            check(r['continued_chat']==live,'Incorrect live continuation')
            check((r['cached_tokens']>0)==bool(j),'Incorrect turn reuse')
            check(r['fixed_document']!=live,'Incorrect document checkpoint')
            rows.append(dict(r,stream=False,answer=answer,expected=expected,exact=answer.strip()==expected))
            print(json.dumps(rows[-1],ensure_ascii=False),flush=True)
            history.append(dict(role='assistant',content=answer))
            if j in (1,2):
                overflow=payload('문맥 한도 초과 검사 '*1300,16)
                overflow['messages']=history+overflow['messages']
                status,result=send(overflow,port=port)
                check(status==400 and result['error']['code']=='context_length_exceeded',
                      'Overflow was not rejected')
    verify_sequence(rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--rows',type=int,nargs='+',default=[57,140])
    parser.add_argument('--mixed',action='store_true')
    args,rest=parser.parse_known_args()
    opts=options(['--context','4096','--cache-prefix','--reuse-chat',*rest])
    with LocalServer(0) as http,resident(opts) as worker:
        http.worker=worker
        thread=Thread(target=http.serve_forever,args=(.05,))
        thread.start()
        try:
            if args.mixed:
                mixed(http.server_port)
            else:
                run(http.server_port,args.rows)
        finally:
            http.shutdown()
            thread.join()
