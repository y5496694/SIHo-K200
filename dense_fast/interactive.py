"""One warm local llama-server. Each prompt starts with an empty history."""
from http.client import HTTPConnection
import json
import sys


def read_chunks(lines):
    for line in lines:
        if not line.startswith(b'data:'):
            continue
        data=line[5:].strip()
        if data==b'[DONE]':
            return
        message=json.loads(data)
        if 'error' in message:
            raise RuntimeError(str(message['error']))
        for choice in message.get('choices',[]):
            content=choice.get('delta',{}).get('content')
            if content:
                yield content
    raise RuntimeError('Local chat stream closed before [DONE]')


def stream(host, port, alias, question, tokens):
    body=json.dumps(dict(model=alias,messages=[dict(role='user',content=question)],
                         temperature=0,chat_template_kwargs={'enable_thinking':False},
                         max_tokens=tokens,cache_prompt=False,stream=True)).encode()
    conn=HTTPConnection(host,port,timeout=600)
    try:
        conn.request('POST','/v1/chat/completions',body,{'Content-Type':'application/json'})
        response=conn.getresponse()
        if response.status!=200:
            raise RuntimeError(f'Local chat HTTP {response.status} '+response.read(1024).decode(errors='replace'))
        printed=False
        for chunk in read_chunks(response):
            print(chunk,end='',flush=True)
            printed=True
        if not printed:
            raise RuntimeError('Empty response from local model')
        print(flush=True)
    finally:
        conn.close()


def loop(args,host,alias):
    from qwen4_runner.qwen import questions
    count=0
    print('Qwen3.8 27B 준비 완료. 질문마다 새로 시작합니다. 종료하려면 /quit',file=sys.stderr,flush=True)
    for text in questions(args.prompt):
        stream(host,args.port,alias,text,args.tokens)
        count+=1
        if not args.interactive:
            break
    return count
