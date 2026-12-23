"""Run through ./run on a free card. Use a temporary loopback port."""
from argparse import ArgumentParser
from pathlib import Path
import sys
from threading import Thread

sys.path.insert(0,str(Path(__file__).resolve().parent))
from dense_long_prompt import prompt
from dense_server_smoke import check, completion, payload, send, MATH
from dense27.server import LocalServer, options, resident


def main():
    p=ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--mtp',choices=range(4),type=int,default=0)
    p.add_argument('--context',type=int,default=512)
    p.add_argument('--paragraphs',type=int,default=7)
    a=p.parse_args()
    opts=options(['--cache-prefix','--mtp',str(a.mtp),'--context',str(a.context)])
    with LocalServer(0) as http, resident(opts) as worker:
        http.worker=worker
        thread=Thread(target=http.serve_forever,args=(.05,))
        thread.start()
        port=http.server_port
        try:
            question=prompt(a.paragraphs)
            first=completion(question,12,port=port,expected='파란새')
            check(first['saved_prefix_tokens']>0 and not first['cached_tokens'],'Cache save')
            status,err=send(payload(MATH,a.context-1),port=port)
            check(status==400 and err['error']['code']=='context_length_exceeded','Overflow')
            repeat=completion(question,12,stream=True,port=port,expected='파란새')
            check(first['saved_prefix_tokens']==repeat['cached_tokens'] and
                  first['token_ids']==repeat['token_ids'],'Cache restore after rejected request')
            other=completion(MATH,8,port=port)
            check(not other['cached_tokens'] and not other['saved_prefix_tokens'],'Cache miss')
        finally:
            http.shutdown()
            thread.join()


if __name__=='__main__':
    main()
