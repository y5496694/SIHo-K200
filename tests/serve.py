"""Run a bounded integration test against a temporary loopback-only server."""
import argparse
import base64
import json
from pathlib import Path
import signal
import subprocess
import time

from llm.qwen import api, check_port, STEM


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--image",type=Path)
    args=p.parse_args()
    port=18466
    check_port(port)
    cmd=["./k200ctl","serve","--port",str(port)]
    if args.image:
        cmd.append("--vision")
    proc=subprocess.Popen(cmd)
    try:
        deadline=time.monotonic()+180
        while proc.poll() is None and time.monotonic()<deadline:
            try:
                if api(port,"/health",timeout=2).get("status")=="ok":
                    break
            except (OSError, RuntimeError):
                pass
            time.sleep(.4)
        else:
            raise RuntimeError("startup failed")
        reply=json.loads(subprocess.check_output(["./k200ctl","ask","대한민국의 수도는 어디인가요? 한글 두 글자로만 답하세요.","--port",str(port),"--tokens","16","--json"],timeout=100))
        assert reply["model"]==STEM+"-k200-sdnn" and "서울" in reply["answer"],reply
        print(json.dumps(reply,ensure_ascii=False),flush=True)
        if args.image:
            uri="data:image/png;base64,"+base64.b64encode(args.image.read_bytes()).decode()
            parts=[dict(type="image_url",image_url=dict(url=uri)),
                   dict(type="text",text="이 그림의 물 위에 있는 물체를 한국어로 짧게 설명하세요.")]
            answer=api(port,"/v1/chat/completions",{"model":reply["model"],
                "messages":[dict(role="user",content=parts)],"temperature":0,"max_tokens":64})
            print(json.dumps(answer,ensure_ascii=False),flush=True)
            assert answer["choices"][0]["message"]["content"].strip()
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
        proc.wait(timeout=20)
if __name__=="__main__":
    main()
