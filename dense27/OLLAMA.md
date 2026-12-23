# serve27의 Ollama 형식 텍스트 API

프로젝트 루트에서 `./k200ctl solo serve27`을 시작한다. 준비 메시지가 보이면 클라이언트에 `http://127.0.0.1:18463`을 지정한다. `/v1`과 `/api`는 같은 K200 모델을 사용하고 요청을 하나씩 처리한다. 별도 모델 서버나 다운로드는 필요 없다.

## 요청 예시

한 번에 JSON으로 받으려면 `stream`을 `false`로 보낸다.

```sh
curl --noproxy '*' http://127.0.0.1:18463/api/generate \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-27B","prompt":"3+4의 결과 숫자만 적으세요.","options":{"num_predict":1},"stream":false}'
```

답변이 `7`이었다면 다음 요청에 실제 답변을 포함한 전체 대화를 보낸다. 기본 응답은 [NDJSON 스트림](https://docs.ollama.com/api/streaming)이다.

```sh
curl --noproxy '*' -N http://127.0.0.1:18463/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-27B","messages":[{"role":"user","content":"3+4의 결과 숫자만 적으세요."},{"role":"assistant","content":"7"},{"role":"user","content":"앞의 답에 10을 더한 결과 숫자만 적으세요."}],"options":{"num_predict":8,"temperature":0}}'
```

## 지원 범위

| 경로 | 요청과 결과 |
| --- | --- |
| [POST /api/chat](https://docs.ollama.com/api/chat) | `messages` 배열의 각 원소는 문자열 `role`과 `content`만 받는다. 선택적인 첫 `system` 뒤에 `user`와 `assistant`를 번갈아 보내고 `user`로 끝낸다. 답변은 `message.content`에 있다. |
| [POST /api/generate](https://docs.ollama.com/api/generate) | 문자열 `prompt`와 선택적인 문자열 `system`을 받는다. 답변은 `response`에 있다. `raw`는 생략하거나 `false`로 보낸다. |
| [GET /api/tags](https://docs.ollama.com/api/tags) | 현재 모델 한 개의 이름, 문맥 길이, GGUF 속성을 반환한다. 파일을 조회할 수 있으면 크기와 수정 시간도 제공한다. digest는 제공하지 않는다. |
| [GET /api/version](https://docs.ollama.com/api-reference/get-version) | 이 호환 API의 버전인 `0.1.0-k200`을 반환한다. |

생성 요청의 `model`은 대소문자까지 `Qwen3.8-27B`로 맞춘다. `:latest` 별칭은 없다. `stream`은 불리언이고 기본값은 `true`다. `think`는 생략하거나 `false`로 보낸다. [Python 클라이언트](https://github.com/ollama/ollama-python/blob/main/ollama/_client.py)가 일반 채팅에도 보내는 `tools: []`는 허용한다.

greedy 방식으로 한 개의 답을 생성한다. 선택적인 `options`에는 아래 값만 넣을 수 있다.

| 필드 | 허용값 |
| --- | --- |
| `num_predict` | 1 이상 문맥 길이 미만의 정수. 기본값은 128과 문맥 길이 절반의 내림값 중 작은 값이다. 입력과 합쳐 문맥을 넘으면 400을 반환한다. |
| `num_ctx` | 서버를 시작할 때 정한 문맥 길이와 같은 정수 |
| `temperature`, `top_p`, `top_k` | 각각 0, 1, 정수 1 |

두 경로 모두 [serve27](SERVER.md)의 고정 ChatML 양식을 쓴다. 앞뒤 공백을 제거하고 빈 시스템 메시지는 생략한다. 사용자 질문은 비어 있을 수 없다. 각 assistant 메시지와 생성 시작 부분에 빈 `<think>` 블록을 붙인다. 메시지 안에 `<|im_start|>`나 `<|im_end|>`를 넣을 수 없다.

임의 템플릿, 원시 프롬프트, `suffix`, 토큰 배열 `context`, `keep_alive`, `format`, `stop`, 도구 호출, 이미지와 그 밖의 미지원 필드는 거절한다. 모델 관리, `/api/show`, 임베딩 등 다른 API가 필요한 클라이언트는 동작하지 않을 수 있다.

## 응답과 재사용

스트림은 `application/x-ndjson`으로, 줄마다 UTF-8 JSON 한 건을 보낸다. 텍스트 조각을 순서대로 합친다. 마지막 줄은 빈 텍스트와 `done: true`를 포함한다. 일반 JSON에서는 같은 객체에 전체 답변이 있다. `done_reason`은 종료 토큰이면 `stop`, 생성 한도에 이르면 `length`다.

마지막 응답의 [시간 단위](https://docs.ollama.com/api/usage)는 나노초다. `total_duration`은 모델 프로세스에 요청을 전달하고 답을 회수하는 시간이다. 이미 적재한 모델이므로 `load_duration`은 0이다. `prompt_eval_duration`은 입력 계산 시작부터 첫 토큰까지, `eval_duration`은 첫 토큰 이후의 계산 시간이다. 첫 토큰을 제외한 초당 생성량은 `k200.post_first_tps`로 확인한다.

`prompt_eval_count`는 전체 입력 토큰 수, `eval_count`는 실제 출력 토큰 수다. 추가 필드 `prompt_eval_cached_count`는 생략한 입력 토큰 수다. `token_ids`와 `k200`에는 [기존 서버](SERVER.md)와 같은 출력 토큰 ID와 실행 기록을 담는다.

**신뢰하는 한 사용자만** 접근하는 환경에서 `--reuse-chat --cache-prefix`를 켤 수 있다. 모든 경로가 직전 대화 한 개와 문서 체크포인트 한 개를 공유한다. 대화별 세션 ID는 없다. 직전 답변까지 토큰이 일치하면 `k200.continued_chat`이 참이다. 같은 긴 system 메시지에 다른 질문을 붙이면 저장한 앞부분을 재사용할 수 있다. 입력 한도 초과는 이전 대화를 지우지 않는다.

## HTTP 제한과 오류

`127.0.0.1`로 직접 접속하고 Host에 `127.0.0.1` 또는 `localhost`와 실제 포트를 쓴다. 브라우저 Origin 및 프록시 전달 헤더가 있으면 403을 반환한다. 인증 없이 동작하므로 외부 접속을 중계하지 않는다. POST에는 단일 Content-Length와 `Content-Type: application/json`이 필요하다. UTF-8 본문은 최대 1 MiB이고 중복 JSON 키와 chunked 요청은 거절한다.

[오류 응답](https://docs.ollama.com/api/errors)은 `{"error":"설명"}` 형식이다. 잘못된 입력은 400, 없는 모델이나 경로는 404, 잘못된 메서드는 405다. 본문 읽기 시간 초과는 408, 길이 헤더 문제는 411, 크기 초과는 413, 잘못된 미디어 형식은 415다. 모델 프로세스가 실패하면 응답 시작 전에는 500을 반환하고, 스트리밍 중에는 오류 한 줄로 끝낸다. 성공 여부는 마지막 `done: true`까지 확인한다. 클라이언트 연결이 끊겨도 현재 답변을 끝까지 소비한 뒤 다음 요청을 받는다.

## 검증

장치 없이 HTTP 동작을 확인하려면 프로젝트 루트에서 `python3 -B -m unittest dense27.test_server dense27.test_ollama`를 실행한다. 실기 시험은 `./k200ctl solo serve27 --context 2048 --reuse-chat --cache-prefix`로 새 서버를 시작하고 다른 터미널에서 아래 명령을 실행한다. 시험 중에는 다른 클라이언트의 요청을 보내지 않는다.

```sh
mkdir -p results
python3 -B tests/dense_ollama_smoke.py --check-reuse --check-cache > results/serve27-ollama.jsonl
python3 -B dense27/verify_receipt.py results/serve27-ollama.jsonl
```

서버 포트를 바꿨다면 시험 명령에 `--port`를 준다. 기본 서버 설정을 확인할 때는 두 `--check-` 옵션을 생략한다.
