# K200 한 장으로 Qwen3.8-27B 로컬 API 실행

먼저 [27B 실행기](README.md)의 외부 의존성과 모델을 준비한다. 초안 파일이 없으면 서버 실행 명령에 `--mtp 0`을 붙이고 `--lookup`을 생략한다. 프로젝트 루트에서 다음 명령을 실행한다.

```sh
./k200ctl solo serve27
```

터미널에 `Qwen3.8-27B ready`가 표시되면 다른 터미널에서 요청을 보낸다.
서버는 `127.0.0.1:18463`에서만 동작한다. 모델 적재 후에는 한 프로세스가 K200의 두 PD를 계속 점유한다. 다른 K200 작업을 시작하려면 서버 터미널에서 Ctrl+C로 종료한다. 종료 시 서버는 실행기의 입력을 닫고 종료를 기다린다.

같은 포트에서 [Ollama 형식의 로컬 텍스트 API](OLLAMA.md)도 사용할 수 있다. `/api/chat`과 `/api/generate`는 기본적으로 NDJSON을 보낸다.

| 옵션 | 기본값 | 설명 |
| --- | ---: | --- |
| `--port` | 18463 | 루프백 포트 1~65535 |
| `--context` | 2048 | 입력과 생성 예산을 합해 32~4096토큰. 압축 캐시의 설정별 한도는 27B 설정표 참고 |
| `--kv-q8` | 꺼짐 | 카드에서 본 모델의 KV를 32개 값마다 양자화한다. BF16과 함께 쓸 수 없고 답변이 달라질 수 있다. |
| `--kv-bf16` | 꺼짐 | 본 모델의 KV를 카드에서 BF16으로 저장한다. 반올림으로 답변이 바뀔 수 있다. |
| `--mtp` | auto | 자동 모드는 기본 최대 5개, `--lookup`을 켜면 최대 7개. 0은 초안 끔, 1~7은 고정 상한. `--no-tp-gdn`에서는 기본 2이고 0~3만 가능 |
| `--fast-prefill` | 꺼짐 | 128행 입력의 일부 행렬에서 부분합을 줄임. 문장이 달라질 수 있음 |
| `--reuse-chat` | 꺼짐 | 바로 전 답변까지 토큰 ID가 일치하는 대화의 상태를 재사용 |
| `--prefill-batch` | 128 | 입력 처리 묶음 크기 8, 64, 128 중 선택. 문맥 길이가 128 미만이면 기본 8. 아래의 긴 문서 설정에서는 기본 64 |
| `--tp-gdn` | 켜짐 | 칩마다 순환 헤드 24개를 처리. `--no-tp-gdn`으로 해제 |
| `--parallel-kv` | 켜짐 | 긴 KV 기록을 구간별로 나눠 병렬로 처리. `--no-parallel-kv`로 해제 |
| `--cache-prefix` | 꺼짐 | 같은 문서 앞부분의 계산 결과를 한 개 보관 |
| `--lookup` | 꺼짐 | 이번 요청의 입력과 생성에서 후보를 찾는다. MTP 깊이 2 이상이 필요하다. |

`./k200ctl solo serve27 --context 8192 --kv-bf16 --reuse-chat --cache-prefix`로 긴 대화와 문서 질문을 함께 처리할 수 있다.
문맥 길이는 [27B 설정표](README.md#긴-입력과-문서-캐시)를 따른다. 서버의 MTP 기본값은 `auto`다. 예를 들어 `./k200ctl solo serve27 --context 12288 --kv-q8 --reuse-chat --cache-prefix --fast-prefill`로 12,288토큰까지 사용할 수 있다.
`--cache-prefix`와 고정 MTP 깊이 1~3을 함께 쓰면 BF16에서 7,168토큰, Q8에서 11,264토큰을 초과할 때 기본 64행으로 전환된다. 그 경우에는 `--fast-prefill`을 생략한다. 서버의 재사용 상태는 메모리에만 남는다. `--cache-prefix`를 끄면 `./k200ctl solo serve27 --context 16384 --kv-q8 --reuse-chat --fast-prefill`로 16,384토큰 대화와 자동 MTP를 함께 사용할 수 있다. 초안 모델의 KV는 이 경우 첫 128토큰 이후 BF16이다.
BF16과 Q8은 모두 분할 GDN과 병렬 KV가 필요하다. `--no-tp-gdn` 또는 `--no-parallel-kv`를 쓰면 두 압축 옵션을 사용할 수 없다.
긴 문서의 첫 입력은 수 분이 걸릴 수 있으므로 HTTP 클라이언트의 응답 제한 시간도 여유 있게 설정한다.
[장문 설정과 실기 재현](README.md)을 참고한다.
서버는 [Q4_0 모델](../dense_quantize/README.md)과 분할 FFN·쿼리 투영을 사용한다. MTP를 켜면 [초안 파일](README.md)도 필요하다. 모델 계산과 greedy 토큰 선택은 카드가 수행한다. 호스트는 HTTP 처리, 토큰화, 실행 제어, 초안 ID 비교와 출력 조립을 담당한다. CPU 추론 대체 경로는 없다.

## 긴 입력 처리

첫 `system` 메시지가 매번 같다면 `--cache-prefix`를 사용한다. 전체 요청이 128토큰 이상이고 시스템 구간의 공통 토큰이 96개 이상이면 메시지 경계까지의 공통 부분을 8토큰 단위로 저장한다. 질문 길이가 달라져도 저장한 토큰 전체가 일치할 때만 복원한다. `--reuse-chat`을 함께 사용하면 직전 답변까지 이어지는 대화가 우선한다. 보관한 문서는 별도로 유지한다. 입력 한도를 넘긴 요청은 기존 상태를 덮어쓰지 않는다. 캐시 사용 여부는 `k200.cached_tokens`, `k200.fixed_document`, `k200.continued_chat`에서 확인한다.


`--prefill-batch`는 한 요청 안에서 함께 계산할 입력 토큰 수다. 지정한 크기만큼 채울 수 있는 묶음을 먼저 처리한다. 128행 설정에서 앞부분 캐시를 끄면 남은 입력 중 64행을 한 번 더 묶을 수 있다. 고정된 `system` 구간을 저장할 때는 그 구간과 뒤쪽 질문에 각각 이 규칙을 적용한다. 나머지는 최대 8토큰씩 계산한다. 이 옵션은 답변 생성의 초안 길이나 동시 요청 수를 바꾸지 않는다. 문맥 길이를 초과하는 묶음 크기는 사용할 수 없다.

묶음 크기와 KV 병렬 처리에 따라 반올림과 합산 순서가 달라져 답변이 달라질 수 있다. 작은 묶음으로 비교하려면 다음 명령을 사용한다.

```sh
./k200ctl solo serve27 --context 4096 --prefill-batch 8 --no-parallel-kv
```

이 옵션들은 서버를 시작할 때 정한다. 요청 본문에서 변경할 수 없다. 실행 전 두 칩의 예상 메모리 사용량을 검사한다. 여유 공간이 부족하면 입력 묶음 크기를 줄이거나 문맥을 짧게 설정한다. 응답의 `k200.prefill_batch`에서 설정한 묶음 크기를, `k200.wide_blocks`에서 8토큰보다 큰 묶음으로 처리한 횟수를 확인할 수 있다.

## 이전 대화를 포함한 연속 요청

```sh
./k200ctl solo serve27 --context 4096 --reuse-chat --cache-prefix
```

한 사용자가 신뢰하는 클라이언트를 쓸 때만 두 옵션을 켠다. 요청마다 지금까지의 `messages` 전체를 전송한다. 직전 입력과 답변이 새 입력의 앞부분과 토큰 단위로 일치하면 카드에 남은 위치부터 처리한다. `k200.continued_chat`과 `usage.prompt_tokens_details.cached_tokens`에서 확인할 수 있다. 입력이 한도를 넘으면 기존 대화를 유지한다.

답변이 토큰 한도에서 잘렸을 때는 마지막으로 표시한 토큰도 일치하는지 확인한다. 이 토큰은 다음 요청에서 처음 계산하므로 캐시 사용량에서 제외한다. 답변을 편집하거나 경계에서 토큰이 바뀌면 일치하는 문서 체크포인트를 찾고, 없으면 처음부터 계산한다. 문맥을 순서대로 이어 계산한 결과는 대화 전체를 하나의 새 입력으로 읽었을 때와 다를 수 있다. 서버는 대화를 사용자별로 분리하지 않는다.

## 한 문서에 여러 질문 보내기

`./k200ctl solo serve27 --context 4096 --cache-prefix`로 시작한 뒤 매 요청에 같은 문서를 먼저 넣고 질문을 끝에 붙인다. 저장한 앞부분의 토큰 ID가 모두 일치하는 경우 K200에서 계산 결과를 복원할 수 있다. 기본적으로 마지막 32토큰 이상을 남겨 둔다. 큰 입력 묶음 뒤에 24~31토큰이 남은 경우에는 해당 묶음의 끝을 저장 지점으로 삼는다. 서로 다른 질문의 답변은 공유하지 않는다. `usage.prompt_tokens`는 전체 입력 길이이며, 캐시를 저장하거나 재사용한 요청의 `usage.prompt_tokens_details.cached_tokens`는 다시 계산하지 않은 토큰 수다. 스트리밍에서는 `stream_options.include_usage`를 켜면 확인할 수 있다.

문서 체크포인트는 서버 전체에서 한 개를 공유한다. `user`나 `metadata` 값으로 구분하지 않으며 재사용 여부가 응답에 드러난다. **한 사용자가 신뢰하는 프로그램으로만 접근할 때** 이 옵션을 사용한다. 서버를 종료하면 저장한 상태는 사라진다.

## 요청 보내기

```sh
curl --noproxy '*' http://127.0.0.1:18463/v1/models

curl --noproxy '*' http://127.0.0.1:18463/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-27B","messages":[{"role":"user","content":"13+29의 답을 숫자로만 적으세요."}],"max_tokens":8,"temperature":0}'

curl --noproxy '*' -N http://127.0.0.1:18463/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-27B","messages":[{"role":"system","content":"간단하게 답하세요."},{"role":"user","content":"대한민국의 수도는? 이름만 적으세요."}],"max_tokens":16,"stream":true,"stream_options":{"include_usage":true}}'
```

OpenAI Python 클라이언트가 설치되어 있다면 다음과 같이 로컬 주소를 지정한다. `api_key`에는 예시처럼 임의의 문자열을 넣으면 된다.

```python
import httpx
from openai import OpenAI

with OpenAI(base_url="http://127.0.0.1:18463/v1", api_key="local",
            http_client=httpx.Client(trust_env=False)) as client:
    result = client.chat.completions.create(
        model="Qwen3.8-27B",
        messages=[{"role": "user", "content": "서울에서 산책할 곳 한 곳을 추천해 줘."}],
        max_tokens=64,
        temperature=0,
    )
    print(result.choices[0].message.content)
```

## 대화와 응답 형식

- `POST /v1/chat/completions`는 요청을 한 번에 하나씩 처리한다. 기본 설정에서는 매번 입력을 처음부터 읽는다. `--reuse-chat`을 켠 경우에도 이전 `user`와 `assistant` 메시지를 포함한 전체 기록을 `messages`에 넣는다. 실행기가 정확히 일치하는 부분을 확인한 뒤 재사용한다.
- 첫 메시지는 선택적으로 `system`일 수 있고 마지막 메시지는 `user`여야 한다. 본문은 문자열 또는 `type: text`인 텍스트 조각 배열을 받는다. 배열은 구분자 없이 합치며 각 메시지의 앞뒤 공백과 줄바꿈을 제거한다. 이미지, 도구 호출, 여러 후보 생성과 무작위 샘플링은 지원하지 않는다. `temperature`는 0, `top_p`와 `n`은 1로 지정하거나 생략한다.
- `max_tokens` 또는 `max_completion_tokens` 중 하나로 생성 예산을 정한다. 1 이상이고 문맥 길이보다 작은 정수가 필요하다. 생략하면 128과 문맥 길이의 절반 중 작은 값을 사용한다. 템플릿까지 포함한 입력과 생성 예산이 문맥을 초과하면 HTTP 400과 `context_length_exceeded`를 반환한다. 입력이나 예산을 줄여 다시 요청할 수 있다.
- 일반 응답의 `choices[0].message.content`에 답변이 들어간다. `stream: true`이면 SSE로 `choices[0].delta.content`를 전달하고 `data: [DONE]`으로 끝낸다. `stream_options.include_usage`가 참이면 종료 직전에 사용량을 별도로 보낸다.
- `token_ids`와 `k200`은 응답 최상위에 있다. 스트리밍에서는 `choices[0].finish_reason`이 `stop` 또는 `length`인 청크의 최상위에서 확인한다. `k200`에는 입력·출력 토큰 수, 첫 토큰 이후 처리 속도, MTP 정보와 PD별 연산 횟수가 들어간다. 종료 토큰은 출력 토큰 수에서 제외한다. 연결이 끊기면 실행 중인 답변을 끝까지 읽어 버린 뒤 다음 요청을 처리한다.

## 접근 범위와 검사

이 서버는 같은 컴퓨터의 신뢰할 수 있는 프로그램을 위한 도구다. 인증을 요구하지 않으므로 다른 로컬 계정도 접근할 수 있다. 외부 호스트명, `Origin` 또는 프록시 전달 헤더가 있는 요청은 거절한다. CORS를 제공하지 않는다. 요청은 `Content-Length`가 있는 UTF-8 JSON으로 최대 1 MiB까지 받는다. 서버는 질문이나 답변을 액세스 로그에 남기지 않는다.

모의 검사는 실행 중인 서버나 K200이 필요 없다.

```sh
python3 -B dense27/test_server.py
```

다음 실기 검사는 기본 포트에서 이미 실행 중인 서버를 사용한다. 모델 조회, 일반 응답, SSE, 문맥 초과와 이후 정상 응답을 검사한다. 결과 파일에는 답변과 토큰 ID가 포함된다.

```sh
mkdir -p results
python3 -B tests/dense_server_smoke.py > results/serve27.jsonl
python3 -B dense27/verify_receipt.py results/serve27.jsonl
```

다음 검사는 비어 있는 K200에서 임시 루프백 포트로 서버를 띄운다. 초안 없이 문서를 저장하고 문맥 초과 요청 직후 스트리밍으로 같은 문서를 다시 보낸다. 응답의 재사용 토큰 수와 토큰 ID를 확인한 뒤 짧은 질문을 처리하고 서버를 종료한다.

```sh
taskset -c 3 ./run -- python -B tests/dense_cached_server.py
```


초안 계산과 긴 입력을 동시에 확인하려면 다음 명령을 사용한다. 임시 서버를 종료하면 같은 포트를 계속 점유하지 않는다.

```sh
taskset -c 3 ./run -- python -B tests/dense_cached_server.py --context 4096 --mtp 2 --paragraphs 28
```
