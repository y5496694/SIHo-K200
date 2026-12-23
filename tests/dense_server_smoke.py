#!/usr/bin/env python3
"""Check an already-running local serve27 instance. Print verified receipts as JSONL."""
from http.client import HTTPConnection
import json
from pathlib import Path
import sys

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dense27.verify_receipt import verify

MODEL='Qwen3.8-27B'
MATH='13+29의 답을 숫자로만 적으세요.'
CAPITAL='대한민국의 수도는? 이름만 적으세요.'


def check(ok,message):
    if not ok:
        raise ValueError(message)


def send(payload=None,*,port=18463,timeout=180):
    conn=HTTPConnection('127.0.0.1',port,timeout=timeout)
    try:
        if payload is None:
            conn.request('GET','/v1/models')
        else:
            raw=json.dumps(payload,ensure_ascii=False).encode('utf-8')
            conn.request('POST','/v1/chat/completions',raw,{'Content-Type':'application/json'})
        response=conn.getresponse()
        if response.getheader('Content-Type','').startswith('text/event-stream'):
            events=[]
            for line in response:
                if not line.strip():
                    continue
                check(line.startswith(b'data: '),'Invalid SSE event')
                if line.strip()==b'data: [DONE]':
                    return response.status,events
                events.append(json.loads(line[6:]))
            raise ValueError('Missing [DONE]')
        return response.status,json.loads(response.read())
    finally:
        conn.close()


def payload(question,budget,stream=False):
    body=dict(model=MODEL,messages=[dict(role='user',content=question)],temperature=0,
              max_tokens=budget,stream=stream)
    if stream:
        body['stream_options']=dict(include_usage=True)
    return body


def completion(question,budget,stream=False,*,port=18463,expected=None):
    status,result=send(payload(question,budget,stream),port=port)
    check(status==200,f'Completion failed with HTTP {status}')
    if stream:
        check(isinstance(result,list) and len(result)>=3,'Expected SSE deltas and usage')
        check(len({e['id'] for e in result})==1,'Changed SSE response ID')
        check(result[0]['choices'][0]['delta']['role']=='assistant','SSE role')
        answer=''.join(e['choices'][0]['delta'].get('content','') for e in result[:-1])
        final,usage=result[-2],result[-1]['usage']
    else:
        final,usage=result,result['usage']
        answer=final['choices'][0]['message']['content']
    check(final['model']==MODEL,'Unexpected completion model')
    if expected is not None:
        check(answer.strip()==expected,f'Expected {expected}, received {answer!r}')
    elif question==MATH:
        check(answer.strip()=='42',f'Expected 42, received {answer!r}')
    else:
        check('서울' in answer,f'Expected 서울, received {answer!r}')
    receipt=final['k200']
    check(verify(receipt)['verified'],'Receipt check failed')
    check(receipt['state_reset'] and receipt['retained_tokens']==0,'Unexpected retained state')
    check(receipt['token_ids']==final['token_ids'],'Token ID mismatch')
    check(0<receipt['output_tokens']==usage['completion_tokens']<=budget,'Output token count')
    check(usage['prompt_tokens']==receipt['prompt_tokens'],'Prompt token count')
    check(usage['total_tokens']==usage['prompt_tokens']+usage['completion_tokens'],'Total token count')
    if receipt.get('cached_tokens') or receipt.get('saved_prefix_tokens'):
        check(usage['prompt_tokens_details']['cached_tokens']==receipt['cached_tokens'],'Cached token count')
    expected='stop' if receipt['eog'] else 'length'
    check(final['choices'][0]['finish_reason']==expected,'Unexpected finish reason')
    print(json.dumps(dict(receipt,answer=answer,stream=stream),ensure_ascii=False),flush=True)
    return receipt


def main():
    status,models=send()
    check(status==200 and models['object']=='list','Model listing unavailable')
    check([m['id'] for m in models['data']]==[MODEL],'Expected the single resident Qwen3.8-27B')
    context=models['data'][0]['context_length']
    completion(MATH,8)
    completion(CAPITAL,8,stream=True)
    # The ChatML header alone consumes more than one input token.
    status,error=send(payload(MATH,context-1,stream=True))
    check(status==400 and error['error']['code']=='context_length_exceeded','Expected context overflow')
    completion(MATH,4)


if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError,KeyError,TypeError,IndexError) as error:
        sys.exit(f'serve27 smoke: {error}')
