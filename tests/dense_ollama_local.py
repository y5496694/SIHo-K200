"""Start a single-user loopback server on a temporary port and check both client protocols."""
import json
from pathlib import Path
import sys
from threading import Thread

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dense27.server import LocalServer,options,resident
from tests.dense_ollama_smoke import run


if __name__=='__main__':
    opts=options(['--context','2048','--cache-prefix','--reuse-chat',*sys.argv[1:]])
    with LocalServer(0) as http,resident(opts) as worker:
        http.worker=worker
        server=Thread(target=http.serve_forever,args=(.05,))
        server.start()
        try:
            for row in run(http.server_port,True,True):
                print(json.dumps(row,ensure_ascii=False),flush=True)
        finally:
            http.shutdown()
            server.join()
