"""Guarded loopback replay of live KV, independent prefixes and overflow."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from threading import Thread

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tests.dense_long_prompt import prompt
from tests.dense_server_smoke import check,send,payload,MATH
from dense27.server import options,resident,LocalServer
from dense27.verify_receipt import verify_sequence


def rounds(count):
    """Vary both the evidence and the length while keeping one model resident."""
    labels=('파란새','노란별','민들레','해바라기','도토리','물방울')
    for i in range(count):
        name=labels[i%len(labels)]
        question=prompt(111+i*13%36).replace('파란새',name)
        tasks=[(question,name,12)]
        for j in range(10):
            a,b=13+(i*11+j*7)%53,5+(i*13+j*3)%22
            tasks.append((f'{a}+{b}의 값만 숫자로 적으세요.',str(a+b),8))
        tasks.append(('2+5의 결과를 한 자리 숫자로 쓰세요.','7',1))
        tasks.append(('첫 질문의 비품 창고 출입 표시 이름만 다시 적으세요.',name,12))
        yield tasks


def exercise(opts,port,paragraphs,cycles=0):
    rows=[]

    def complete(messages,budget,expected,stream=False,live=True):
        body=payload('',budget,stream)
        body['messages']=messages
        status,response=send(body,port=port)
        check(status==200,f'HTTP {status}')
        if stream:
            final,usage=response[-2],response[-1]['usage']
            text=''.join(chunk['choices'][0]['delta'].get('content','') for chunk in response[:-1])
        else:
            final,usage=response,response['usage']
            text=final['choices'][0]['message']['content']
        r=final['k200']
        if live is not None:
            check(r['continued_chat']==(live and opts.reuse_chat),'wrong continuation')
        check(r['token_ids']==final['token_ids'] and r['prompt_tokens']==usage['prompt_tokens'] and
              r['output_tokens']==usage['completion_tokens'] and
              r['cached_tokens']==usage.get('prompt_tokens_details',{}).get('cached_tokens',0),
              'usage mismatch')
        if not cycles:
            check(text==expected,f'answer {text!r} expected {expected!r}')
        rows.append(dict(r,stream=stream,answer=text))
        if cycles:
            rows[-1].update(expected=expected,exact=text.strip()==expected)
        else:
            verify_sequence(rows)
        print(json.dumps(rows[-1],ensure_ascii=False),flush=True)
        return [*messages,dict(role='assistant',content=text)]

    def ask(text):
        return dict(role='user',content=text)

    if cycles:
        for tasks in rounds(cycles):
            history=[]
            for i,(q,expected,budget) in enumerate(tasks):
                if i==len(tasks)-1:
                    status,err=send(payload(MATH,opts.context-1),port=port)
                    check(status==400 and err['error']['code']=='context_length_exceeded','overflow not rejected')
                history=complete([*history,ask(q)],budget,expected,stream=i%2==1,
                                 live=None if i else False)
                if not i:
                    checkpoint=rows[-1]['saved_prefix_tokens']
                    check(not rows[-1]['cached_tokens'] and checkpoint>0,'old document reused')
            first,answer,budget=tasks[0]
            complete([ask(first)],budget,answer,live=False)
            check(rows[-1]['cached_tokens']==checkpoint,'saved document not restored')
            verify_sequence(rows)
        return

    first=[ask(prompt(paragraphs))]
    history=complete(first,12,'파란새',live=False)
    status,err=send(payload(MATH,opts.context-1),port=port)
    check(status==400 and err['error']['code']=='context_length_exceeded','overflow not rejected')
    again=ask('그 표시의 이름을 한 번 더 적으세요. 이름만 쓰세요.')
    history=complete([*history,again],12,'파란새',stream=True)
    history=complete([*history,ask('3+4의 결과 숫자만 적으세요.')],1,'7')
    check(not rows[-1]['eog'],'length-limited generation expected')
    complete([*history,again],12,'파란새',stream=True)
    if opts.cache_prefix:
        complete(first,12,'파란새',live=False)
        check(rows[-1]['cached_tokens']==rows[0]['saved_prefix_tokens']>0,'saved prefix lost')
    # Alter just the final sampled token after a one-token reply. A live
    # match would be wrong even though the stepped prefix still matches.
    brief=complete([ask('3+4의 결과 숫자만 적으세요.')],1,'7',live=False)
    brief[-1]['content']='8'
    complete([*brief,ask('이전 답변을 무시하고 10+7의 값을 숫자로만 적으세요.')],8,'17',live=False)
    complete([ask('26+47을 계산하고 결과 숫자만 적으세요.')],8,'73',live=False)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--paragraphs',type=int,default=26)
    p.add_argument('--no-reuse',action='store_true')
    p.add_argument('--cycles',type=int,default=0,help='Repeat long 14-request conversations on a single worker')
    a,other=p.parse_known_args()
    opts=options(other+([] if a.no_reuse else ['--reuse-chat']))
    if a.cycles<0 or (a.cycles and not (opts.context==4096 and opts.reuse_chat and opts.cache_prefix)):
        p.error('use --cycles N with --context 4096 --cache-prefix and live reuse')
    with LocalServer(0) as http,resident(opts) as worker:
        http.worker=worker
        thread=Thread(target=http.serve_forever,args=(.05,))
        thread.start()
        try:
            exercise(opts,http.server_port,a.paragraphs,a.cycles)
        finally:
            http.shutdown()
            thread.join()


if __name__=='__main__':
    main()
