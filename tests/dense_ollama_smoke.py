#!/usr/bin/env python3
"""Exercise an already running serve27 on loopback and print checked JSONL receipts."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from http.client import HTTPConnection, HTTPException
import json
from pathlib import Path
import sys

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dense27.verify_receipt import check,verify_sequence
from tests.dense_document_prompts import document,questions
from tests.dense_server_smoke import CAPITAL,MATH,MODEL,payload,send


def request(port,path,body=None,status=200):
    conn=HTTPConnection('127.0.0.1',port,timeout=180)
    try:
        if body is None:
            conn.request('GET',path)
        else:
            raw=json.dumps(body,ensure_ascii=False).encode('utf-8')
            conn.request('POST',path,raw,{'Content-Type':'application/json'})
        response=conn.getresponse()
        check(response.status==status,f'{path} HTTP {response.status}, expected {status}')
        mime=response.getheader('Content-Type','').split(';')[0]
        if status==200 and body is not None and body.get('stream',True):
            check(mime=='application/x-ndjson','Expected NDJSON')
            chunks=[]
            for raw in response:
                check(raw.endswith(b'\n'),'Incomplete NDJSON line')
                chunk=json.loads(raw.decode('utf-8'))
                check('error' not in chunk,'Mid-stream error')
                chunks.append(chunk)
            check(chunks,'Empty stream')
            return chunks
        check(mime=='application/json','Expected JSON')
        obj=json.loads(response.read().decode('utf-8'))
        if status!=200:
            check(isinstance(obj['error'],str) and obj['error'],'Expected API error')
        return obj
    finally:
        conn.close()


def run(port,check_reuse=False,check_cache=False):
    rows=[]
    check(request(port,'/api/version')['version'].endswith('-k200'),'Unexpected adapter')
    models=request(port,'/api/tags')['models']
    check(len(models)==1 and models[0]['model']==models[0]['name']==MODEL,'Wrong model')
    context=models[0]['context_length']
    status,v1=send(port=port)
    check(status==200 and v1['data'][0]['id']==MODEL and v1['data'][0]['context_length']==context,
          'Inconsistent /v1/models')
    check(context>=(1024 if check_cache else 256),'Start serve27 with --context 2048')
    request(port,'/api/generate',dict(model='other',prompt=MATH),404)
    request(port,'/api/generate',dict(model=MODEL,prompt=MATH,options=dict(temperature=.8)),400)

    def complete(expected,budget,**body):
        chat='messages' in body
        path='/api/chat' if chat else '/api/generate'
        stream=body.get('stream',True)
        opts=dict(num_predict=budget,num_ctx=context,temperature=0,top_k=1,top_p=1)
        result=request(port,path,dict(model=MODEL,think=False,options=opts,**body))
        chunks=result if stream else [result]
        answer=''
        for i,c in enumerate(chunks):
            check(c['model']==MODEL and c['done'] is (i==len(chunks)-1),'Invalid stream sequence')
            check(datetime.fromisoformat(c['created_at'].replace('Z','+00:00')).tzinfo==timezone.utc,
                  'Invalid timestamp')
            if chat:
                check(c['message']['role']=='assistant','Wrong role')
                answer+=c['message']['content']
            else:
                answer+=c['response']
        check(answer.strip()==expected if expected!='서울' else expected in answer,
              f'{path} expected {expected!r}, received {answer!r}')
        final=chunks[-1]
        r=final['k200']
        check(final['done_reason']==('stop' if r['eog'] else 'length'),'Wrong finish reason')
        check(final['token_ids']==r['token_ids'] and 0<final['eval_count']==r['output_tokens']<=budget
              and final['prompt_eval_count']==r['prompt_tokens']
              and final['prompt_eval_cached_count']==r['cached_tokens'],'Wrong token counts')
        for key,field in (('total','elapsed_s'),('prompt_eval','prefill_s'),('eval','post_first_s')):
            check(final[key+'_duration']==round(r[field]*1_000_000_000),'Duration mismatch')
        rows.append(dict(r,stream=stream,answer=answer,endpoint=path))
        return answer

    def user(text):
        return dict(role='user',content=text)

    first='3+4의 결과 숫자만 적으세요.'
    answer=complete('7',1,prompt=first,raw=False,stream=False)
    error=request(port,'/api/chat',dict(model=MODEL,messages=[user(MATH)],
                                      options=dict(num_predict=context-1)),400)
    check('exceeds context' in error['error'],'Expected context overflow')
    complete('17',8,messages=[user(first),dict(role='assistant',content=answer),
                              user('이전 답변을 무시하고 10+7의 값을 숫자로만 적으세요.')])
    if check_reuse:
        check(rows[1]['continued_chat'] and rows[1]['cached_tokens']==rows[0]['session_tokens']>0,
              'Previous chat was lost across protocols or overflow')
    complete('서울',12,prompt=CAPITAL,stream=True)
    complete('42',8,messages=[user(MATH)],stream=False)
    status,v1=send(payload(MATH,8),port=port)
    check(status==200 and v1['choices'][0]['message']['content']==rows[-1]['answer']
          and v1['token_ids']==rows[-1]['token_ids'],'Different answer through /v1')
    rows.append(dict(v1['k200'],stream=False,answer=rows[-1]['answer'],endpoint='/v1/chat/completions'))
    if check_cache:
        system='아래 문서를 참고하여 사용자의 질문에 답하세요.\n'+document(12)
        entry,mail,_=questions()
        complete('파란새',16,prompt=entry,system=system)
        complete('초록색',16,messages=[dict(role='system',content=system),user(mail)],stream=False)
        check(rows[-2]['fixed_document'] and rows[-1]['fixed_document'] and
              not rows[-2]['cached_tokens'] and not rows[-1]['continued_chat'] and
              rows[-1]['cached_tokens']==rows[-2]['saved_prefix_tokens']>0,'Document prefix lost')
    verify_sequence(rows)
    return rows


if __name__=='__main__':
    p=ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--port',type=int,default=18463)
    p.add_argument('--check-reuse',action='store_true',help='Require --reuse-chat on the server')
    p.add_argument('--check-cache',action='store_true',help='Require --cache-prefix and the system checkpoint')
    args=p.parse_args()
    if not 1<=args.port<=65535:
        p.error('port must be in 1..65535')
    try:
        for row in run(args.port,args.check_reuse,args.check_cache):
            print(json.dumps(row,ensure_ascii=False))
    except (OSError,HTTPException,ValueError,KeyError,TypeError,IndexError) as exc:
        sys.exit(f'serve27 Ollama smoke: {exc}')
