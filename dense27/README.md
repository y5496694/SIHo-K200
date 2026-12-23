# K200 한 장에 Qwen3.8 27B 상주

[27B 장문·생성 성능 상세 기록](RESULTS.md) · [전체 측정 기록](../history/README.md)

이 디렉터리의 실행기는 한국어 텍스트 대화를 위한 64층 Qwen3.8 27B 전용이다. 두 PD에 모델을 미리 올린 뒤 원본 GGUF 가중치 매핑을 해제한다. 그 뒤 입력 임베딩, 48개 Gated DeltaNet 층, 16개 어텐션 층, FFN, 출력 투영과 다음 토큰 선택은 K200이 계산한다. 두 PD가 공유하는 데이터는 장치 간 복사로 전달한다.

호스트는 시작 점검, GGUF 해석과 가중치 재배열, 토큰화, 연산 제출, 동기화와 문자열 출력을 담당한다. 최댓값을 선택할 때마다 호스트가 읽는 결과는 ID를 포함한 32바이트다. MTP를 쓰면 호스트가 초안과 본 모델의 ID를 비교해 매번 확정할 토큰 수를 정한다. 분할 Q4_0의 입력 행렬은 최대 128토큰씩 처리한다. 샘플러는 greedy다. 이 실행기는 텍스트 입력과 출력만 지원한다.

## 빌드 전 확인

**이 저장소 단독으로는 27B 실행기를 빌드할 수 없다.** KL1 SDK, 같은 버전의 외부 커널 소스와 설치 폴더, GGML·llama 라이브러리 및 초기화 코드가 필요하다. 아래 경로는 공개본이 사용하는 디렉터리 구조다. SDK와 호환되는 외부 파일을 따로 준비해야 한다. 일반 llama.cpp 배포판에는 이 초기화 코드와 launch pack이 없다.

| 변수 또는 위치 | 필요한 파일 |
| --- | --- |
| `K200_HOME` | 기본값은 `$HOME/k200`이다. 이 폴더의 `env.sh`가 있으면 해당 설정을 사용하고, 없으면 [기본 SDK 경로](../scripts/sdk-env.sh)를 사용한다. `XRE`, `XDNN`, `XTDK_DIR`은 절대 경로여야 한다. |
| `XRE`, `XDNN` | XRE 4.33.0 헤더 및 `libxpurt.so.1`, KL1 XDNN 헤더 및 `libxpuapi.so` |
| `XTDK_DIR` | `bin/clang-10`과 `lib/clang/10.0.1`, KL1 장치 코드 컴파일에 쓰는 라이브러리 |
| `K200_KL1_VENDOR` | 기본값은 `$K200_HOME/dual/src/llama/vendor/KunlunK200`이다. `cmake/compile-native.sh`와 `kernels/fp16-device.h`를 사용한다. |
| `K200_LAUNCH_PACK` | 기본값은 `$K200_HOME/k200-launch-pack-v1`이다. `library/{cmake,include,kernels,src}`와 `install/{include,lib/kunlunk200/kernels}`가 필요하다. |
| `$K200_HOME/qwen4-4pd` | `src-kunlun`의 llama·GGML 헤더와 `experiments/sdnn-codex-v1` 폴더가 필요하다. 후자에서 `expert/activation.h`, `ko-mtp/startup-quality`의 초기화 소스 및 `k8-lifetime-v2` 헤더, `ko-mtp/warm-baseline/owner-review/lib`의 `libllama.so.1`, `libggml.so.1`, `libggml-base.so.1`을 사용한다. |

저장소 루트에서 실행한다. 경로에 공백이 없어야 하며, 신뢰할 수 있는 빌드 입력과 셸 설정을 사용한다.

```bash
export K200_HOME="${K200_HOME:-$HOME/k200}"
export K200_LAUNCH_PACK="${K200_LAUNCH_PACK:-$K200_HOME/k200-launch-pack-v1}"
make dense27
```

`make dense27`은 먼저 `./dense27/check-deps`를 실행한다. 이 스크립트는 주요 외부 파일의 존재 여부만 검사한다. 모델과 장치를 열지 않는다. 런타임 ABI와 소스 호환 여부는 빌드 단계에서도 확인해야 한다. `quant/build-lib.sh`는 launch pack 소스를 별도 폴더에 복사한 뒤 수정한다. `Unexpected library revision` 또는 `Unexpected KL1 kernel revision`이 나오면 실제 파일의 버전을 확인한다. 이 검사를 건너뛰면 잘못된 코드가 생성될 수 있다. 공유 라이브러리에 빌드 경로가 포함되므로 설치 위치가 바뀌면 다시 빌드한다.

## 모델 준비

가중치는 별도다. [양자화 안내](../dense_quantize/README.md)에서 지원하는 `qwen35` 구조와 토크나이저를 확인한다. CLI에서 `--model`로 호환 GGUF 경로를 지정할 수 있다. 기본 경로는 다음과 같다.

- 본 모델은 저장소의 `dense_quantize/models/Qwen3.8-27B-K200-Q4_0.gguf`다. 서버도 이 파일을 사용한다.
- `--q6`은 `$K200_HOME/models/deployment-validation/Qwen3.8-27B-Q4_0-experiment.gguf`를 읽는다. 출력층은 Q6_K다.
- MTP를 켤 때에는 `$K200_HOME/models/deployment-validation/mtp-Qwen3.8-27B-Q4_0.gguf`가 추가로 필요하다. 초안 파일이 없다면 CLI와 서버 모두 `--mtp 0`을 지정하고 `--lookup`을 생략한다.

## 실행

아래 명령은 독립적인 실행 예시다. 요구하는 모델을 확인하고 한 번에 하나만 실행한다. 먼저 `./run --status`로 두 PD가 준비되어 있는지 확인한다.

```sh
./k200ctl solo 27b --chat
./k200ctl solo 27b --chat --context 4096
./k200ctl solo 27b --interactive --document ./자료.txt --mtp auto
./k200ctl solo 27b --interactive --cache-prefix --mtp auto --context 4096
./k200ctl solo serve27 --context 4096 --reuse-chat
./k200ctl solo 27b --chat --context 4096 --fast-prefill
./k200ctl solo 27b --chat --mtp 3 --tokens 256
./k200ctl solo 27b --chat --mtp 0
./run -- python3 dense27/qwen.py '대한민국의 수도는?' --tokens 12 --json
./run -- python3 dense27/qwen.py --interactive --stream
./run -- python3 dense27/qwen.py '대한민국의 수도는?' --q6 --tokens 12 --json
```

- `--chat`은 이전 턴의 순환 상태와 KV 캐시를 K200의 HBM에 유지한다. 다음 질문이 들어오면 이전 턴의 끝에서 이어 계산한다. `/reset`은 문맥을 초기화하며 적재한 가중치는 유지한다. 한도를 넘긴 질문은 건너뛰고 이전 대화를 유지한다. `/quit` 또는 Ctrl+D로 종료한다.
- `--interactive`는 가중치를 한 번 적재하고 질문을 한 줄씩 입력받는다. 답변에 이전 대화를 포함하지 않는다. 앞부분 캐시가 일치하면 저장한 상태를 복원하고, 그 밖에는 처음부터 계산한다. `/quit`, `/exit`, Ctrl+D로 종료한다. 입력을 기다리는 동안에도 장치와 HBM을 점유한다.
- **같은 파일에 대해 여러 번 질문할 때**는 `--interactive --document ./자료.txt --mtp auto`로 실행한다. UTF-8 일반 텍스트를 시작할 때 한 번 읽는다. 줄바꿈과 한글을 유지하며 파일 상한은 1MiB다. 이와 별개로 문서, 질문, 채팅 서식과 응답 예산의 합이 문맥 한도 안에 들어야 한다. 파일을 바꾼 뒤에는 재시작해야 한다. 제어 문자와 모델용 예약 토큰은 거절한다.
- 분할 Q4_0 문서 모드의 기본 문맥은 4,096토큰이다. `--interactive`에서는 문서 끝의 토큰 경계를 확인해 캐시를 자동으로 켠다. 질문은 서로 독립적이다. 입력이 128토큰 이상이고 문서의 공통 부분이 96토큰 이상이면 작은 묶음 단위로 문서 저장 위치를 정한다. 이때 문서와 질문 각각에 128행, 64행, 8행 순으로 적용할 수 있는 묶음을 사용한다. 질문이 길어져도 저장 위치까지의 토큰 ID가 같으면 해당 구간을 다시 계산하지 않는다. 이전 실행기의 묶음과 달라지면 반올림 차이로 답변이 바뀔 수 있다. `--chat --document ./자료.txt`에서는 첫 질문과 초기화 직후의 질문에 문서를 붙이고 이후에는 대화를 이어 간다.
- `--interactive --cache-prefix`는 직접 입력한 긴 문자열의 앞부분을 재사용한다. 분할 Q4_0에서 입력이 128토큰 이상이면 끝에 보통 32토큰 이상을 남긴다. 64행 또는 128행 묶음 뒤에 24~31토큰이 남으면 그 묶음 끝에서 저장한다. 일반 입력은 큰 행렬을 자르지 않으므로 실제 저장 범위는 더 짧을 수 있다. 128행 설정에서 128~151토큰의 일반 입력은 저장 지점이 없다.
- 저장 지점 한 곳에 순환 행렬, 합성곱 이력과 초안 상태를 복사하고 해당 위치까지의 KV를 보존한다. PD당 약 75MiB가 더 든다. 토큰 ID가 모두 같고 새 질문의 계산 단위가 같으며 뒤에 처리할 토큰이 남은 경우만 복원한다. 그 외에는 키를 지우고 처음부터 읽는다. `--chat`과 `--cache-prefix`는 동시에 쓸 수 없다.
- `--stream`은 완성된 UTF-8 문자부터 출력한다. `--json`을 선택하면 토큰 ID, 단계별 소요 시간과 장치별 연산 횟수를 볼 수 있다. 대화형에서는 질문마다 JSON 한 줄을 출력한다. 두 옵션은 함께 쓸 수 없다.
- `--tokens`는 답변의 최대 토큰 수다. 기본은 대화 기억 모드에서 128개, 그 밖에는 32개다. 문맥이 작을 때는 기본 예산을 문맥의 절반으로 제한한다. 입력과 생성 예산의 합은 `--context`를 넘을 수 없다. 기본 문맥은 Q4_0 출력층과 분할 FFN을 쓸 때 2,048토큰이고 이 중 분할 질의로 문서를 읽을 때는 4,096토큰이다. 그 밖에는 512토큰이다. 기본 분할 Q4_0의 문맥은 32~4,096토큰이다. 캐시를 압축하면 BF16은 최대 14,336토큰, Q8은 최대 16,384토큰까지 지정할 수 있다. 분할 질의를 쓰지 않으면 최대 2,048토큰이다. 한도를 넘는 질문은 대화 상태를 유지하고 건너뛴다. 기본 프롬프트는 GGUF의 사용자 템플릿에 `enable_thinking=false`를 적용한다. `--raw`는 특수 토큰을 포함한 직접 작성 텍스트를 받는다.
- `--batch`는 작은 입력 묶음의 상한이다. FFN 분할 시 기본 8, 그 밖에는 1이다. 2~16은 FFN 분할이 필요하다. 분할 Q4_0의 기본 설정인 `--prefill-batch 128`은 128행 단위로 입력을 계산하고, 앞부분 캐시가 꺼져 있으면 남은 입력 중 64행을 한 번 더 묶을 수 있다. 파일의 고정 구간과 질문은 각자 이 규칙을 따른다. 나머지는 최대 8행씩 처리한다. `--prefill-batch 64`는 64행부터 묶는다. 넓은 행렬에는 8행 기본 묶음과 분할 어텐션·출력 투영이 필요하다.
- 긴 이력을 읽을 때 `--parallel-kv`는 128번째 위치부터 1~8행의 어텐션에 문맥 구간별 온라인 소프트맥스를 적용한다. 각 구간의 최댓값을 맞춰 지수 합과 가중합을 FP32로 합친다. 입력에서 과거 토큰을 버리거나 문맥을 줄이지 않는다. 64·128행 입력은 16행씩 K와 V를 함께 읽고 각 질의의 시간 순서를 보존한다.
- 넓은 행렬과 구간별 어텐션은 덧셈 순서를 바꾼다. 생성 문구가 달라질 수 있다. 이전 8행 순서와 비교할 때는 **`--prefill-batch 8 --no-parallel-kv`** 를 쓰고 MTP 깊이와 모델을 같게 맞춘다. 칩별 분할 자체를 비교할 때는 `--no-tp-gdn` 또는 `--no-tp-attention`을 쓴다.
- 기본값은 `dense_quantize/models/Qwen3.8-27B-K200-Q4_0.gguf`다. 해당 파일이 없거나 `--q6`을 지정하면 기존 Q6_K 출력층 모델을 읽는다. `--model 경로`로 같은 규격의 GGUF를 직접 지정할 수 있다.
- 실기 기본값인 `--tp-ffn`은 각 FFN의 17,408차원 중간값을 두 칩에 8,704개씩 나누고 결과를 합산한다. `--split`은 두 번째 PD에서 어텐션을 시작할 첫 층 번호다. `--no-tp-ffn`은 각 층 전체를 해당 층 담당 PD에 놓는다. `--pair`는 단일 PD에서 gate/up 활성값 재사용을 시도한다. `--split`을 생략하면 Q4_0 출력층은 32, Q6_K 출력층은 분할 FFN에서 39, 단일 PD FFN에서 34를 사용한다.
- 기본 Q4_0 설정에서 켜지는 `--tp-query`는 어텐션의 Q와 순환 층의 QKV·게이트 투영을 출력 행 기준으로 반씩 나눈다. 어텐션은 칩마다 질의 헤드 12개와 KV 헤드 2개를 보관한다. 순환층은 칩마다 24개 헤드의 상태와 초안 복구 정보를 보관한다. 각 칩에서 4,096열과 4,352열의 투영을 따로 계산해 기존 누산 순서를 유지하고, 합성곱과 순환 갱신에서 두 버퍼를 직접 읽는다. 각자 계산한 3,072개 결과를 담당 PD에서 합친다. Q4_0 출력층, `--tp-ffn`, `--split 32`, `--batch 1`~`8` 조건에서만 지원하며 CPU 시험에서는 사용할 수 없다. `--no-tp-query`는 각 층의 담당 PD에서 전체 투영을 계산한다. 두 칩이 Q 투영을 분담하면 어휘 출력도 칩당 124,160행씩 보유한다. 두 칩이 각자 후보를 뽑아 PD0에서 PD1로 64개 레코드 2,048바이트를 보낸다. 기존에는 PD0의 전체 점수 496,640바이트를 전송했다. 동점이면 전체 어휘에서 더 작은 토큰 ID가 우선한다.
- 같은 설정에서는 본 모델의 6,144×5,120 출력 투영도 각각 2,560행씩 나눠 계산하고, 여러 행의 입력을 처리할 때 칩 하나가 양자화한 입력과 스케일을 다른 칩과 공유한다. `--local-output`과 `--no-compact`는 각각 출력 분할과 양자화 입력 공유를 끄는 비교용 옵션이다. JSON의 `tp_query`, `tp_vocab`, `shard_argmax`, `tp_output`, `tp_compact`로 확인한다. 분할한 Q와 출력 투영은 담당 PD에 논리적으로 한 번 집계한다.
- [로컬 API](SERVER.md)는 `k200ctl solo serve27`로 실행한다. `127.0.0.1:18463`에서 모델 조회와 텍스트 대화 요청을 한 번에 하나씩 처리한다. 각 요청에서 이전 대화를 포함해 전송한다. 모델 가중치는 상주한다. 기본 설정은 요청마다 입력을 처음부터 계산하며, `--reuse-chat`과 `--cache-prefix`를 켜면 일치하는 구간을 재사용할 수 있다.
- `--verbose`는 로더와 장치 작업 로그를 표준 오류에 유지한다. `post_first_tps`는 첫 토큰 이후 구간만 센다. 첫 토큰까지는 `setup_s`와 `prefill_s`를 확인한다. 연속 질문에서는 두 번째부터 `setup_s`가 0이다.

## 다음 토큰을 미리 제안하는 MTP

설치된 27B Q4_0과 초안 파일을 함께 쓰면 기본 대화와 로컬 API는 `--mtp auto`로 동작한다. K200이 계산한 초안의 1·2위 점수 차이를 보고 호스트가 다음 후보를 더 요청할지 결정한다. 기본 설정에서는 한 번에 1~5개를 제안하고, 8행 묶음의 `--lookup`에서는 최대 7개를 제안한다. 점수가 비슷하면 빨리 검증하고, 한 후보가 뚜렷하게 앞서면 더 길게 제안한다. 초안 길이는 채택 여부를 결정하지 않는다. 모든 후보는 본 모델이 검증한다.

| 선택 | 사용 조건 |
|---|---|
| `--mtp 0` | 초안 없이 한 토큰씩 생성. 일반 단발 질문과 독립 요청의 기본값 |
| `--mtp 1` ~ `--mtp 3` | 분할 Q4_0과 FFN, 32층 경계. 작은 입력 묶음 크기가 최소 3이고 초안 깊이보다 커야 함 |
| `--mtp 4` ~ `--mtp 7` | 추가로 분할 GDN이 필요. 숫자 나열에 유리할 수 있으나 불규칙한 산문에서는 느려질 수 있음 |
| `--mtp auto` | 분할 GDN과 작은 입력 묶음 크기 6 이상. 일반 단발 질문이나 문서 질의에도 명시 가능 |
| `--lookup` | 현재 질문과 대화에서 일치하는 구절을 찾아 검증 후보를 추가한다. 최소 MTP 깊이 2가 필요하다. 단독 지정 시 8행 묶음의 자동 모드에서 복사를 포함해 최대 7토큰, 6~7행에서는 최대 5토큰을 검증한다. 분할 GDN을 끄거나 3~5행으로 지정하면 2토큰으로 설정한다. |

대화 기본값은 분할 GDN을 끄거나 묶음이 3~5행이면 깊이 2, 초안을 쓸 수 없으면 0이다. 고정 길이는 설정한 개수를 상한으로 쓴다. 종료 토큰, 남은 답변 예산, 남은 문맥에 따라 실제 후보는 줄어든다.

- 초안은 `$K200_HOME/models/deployment-validation/mtp-Qwen3.8-27B-Q4_0.gguf`의 64번 블록과 추가 투영·정규화 가중치를 쓴다. 두 파일의 임베딩 및 출력 행렬은 서로 다른 양자화 값이므로 본 모델의 입력 임베딩과 어휘 투영을 양쪽에서 공유하는 방식을 택했다. 초안 파일에서 사용하는 텐서는 15개다.
- K200에서 본 모델 64개 층을 실행해 토큰을 검증한다. 처음 불일치한 위치에는 본 모델의 예측을 쓰고 그 뒤 후보는 버린다. 합성곱은 중간 상태를 보관하고, 순환 행렬은 확정 입력을 처리한 뒤 한 번 저장한다. 추가 후보마다 FP32 키 벡터와 보정값, 감쇠율을 기록한다. 다음 검증 블록은 채택된 행의 갱신만 순서대로 적용한다. 일반 입력 처리로 넘어갈 때는 별도 커널로 반영한다. 거부한 후보의 KV는 그 자리부터 덮어쓴다. `pending_updates`는 다음 블록에서 반영할 행 수, `journal_commits`는 일반 입력 처리를 위해 별도로 반영한 횟수다. 잘린 답변의 마지막 토큰은 다음 턴에 한 번만 계산한다.
- 배치 검증은 한 행씩 계산할 때와 활성값 정밀도가 다르다. 출력의 완전한 일치는 보장되지 않는다. 속도는 초안 채택률과 질문 내용에 따라 달라진다. `--json`의 `draft_proposed`, `draft_accepted`, `verify_rows`로 확인할 수 있다. `retained_tokens`는 이전 대화에서 재사용한 토큰 수이며 `prompt_tokens`는 이번 요청의 전체 입력 길이다. 독립 요청에서 실제 계산한 행 수는 `prompt_tokens - cached_tokens`다. 새로 보관한 길이는 `saved_prefix_tokens`로 확인한다.
- `python3 -B dense27/verify_receipt.py my-result.jsonl`은 본 모델, 초안, 어휘 계산과 거부된 위치까지 작업 수를 대조한다. `./dense27/check-cl`에서는 CPU에서 커널 소스의 메모리 경계, 배치 전후 일치, 되돌린 상태에서 새 토큰을 처리한 결과를 대조한다. 실제 장치 작업 수는 보호 실행기 로그에 기록한다.

## 긴 입력과 문서 캐시

기본 분할 Q4_0 모델에서 입력과 생성 예산을 합친 길이를 `--context`로 지정한다. 표의 상한은 사용자에게 보이는 텍스트와 채팅 서식, 사용자 질문, 이전 대화 및 답변 예산을 모두 포함한다.

| 본 모델 KV 저장 방식 | MTP 사용, 대화 | MTP 사용, 앞부분 저장 | MTP 끔, 대화 | MTP 끔, 앞부분 저장 |
| --- | ---: | ---: | ---: | ---: |
| 기본 FP32 | 4,096 | 4,096 | 4,096 | 4,096 |
| `--kv-bf16` | 9,216 | 8,192 | 14,336 | 12,288 |
| `--kv-q8` | 16,384 | 12,288 | 16,384 | 16,384 |

- 대화 열은 앞부분을 따로 저장하지 않는 일반 질문에도 적용된다. `--interactive --document`와 `--document-cache`는 앞부분 저장을 켠다.
- 128행 입력은 `--mtp auto`와 `--lookup`에서도 쓸 수 있다. **고정 깊이 1~3**에서 앞부분 캐시를 쓰고 BF16의 경우 7,168토큰, Q8의 경우 11,264토큰을 넘으면 64행으로 전환한다. 이 경우 `--fast-prefill`을 생략한다.
- BF16과 Q8은 둘 중 하나만 고른다. 기본 분할 어텐션, 분할 GDN, 병렬 KV와 압축 전송이 필요하다. 두 옵션 모두 `--context`를 자동으로 키우지 않는다.
- 16개 어텐션 층의 키와 값은 카드에서 압축한다. Q8은 값 32개마다 FP32 스케일 하나를 저장한다. 어텐션 누산과 순환 상태는 FP32다. 초안 모델의 KV 캐시는 기본 FP32다. `--kv-q8`과 MTP를 켜고 `--context`를 14,337~16,384로 지정하면 초안의 첫 128토큰 이후 KV를 BF16으로 저장한다. 이때 앞부분 저장은 끈다. 원래 모델 파일은 유지된다. 두 압축 방식과 `--fast-prefill` 모두 수치 차이로 답변이 달라질 수 있다.

```bash
./k200ctl solo 27b --chat --context 9216 --kv-bf16 --fast-prefill
./k200ctl solo 27b --chat --context 14336 --kv-q8 --lookup --fast-prefill
./k200ctl solo 27b --chat --context 16384 --kv-q8 --lookup --fast-prefill
./k200ctl solo 27b --interactive --document 자료.txt --context 16384 --kv-q8 --mtp 0 --fast-prefill
```

### 같은 문서로 다시 시작하기

다음 명령에서 `자료.txt`는 UTF-8 일반 텍스트다. 최초 실행에는 전체 문서를 읽는다. 질문을 바꾸고 같은 명령을 다시 실행하면 디스크에 저장한 상태를 카드로 복원한다. 질문에 따라 달라지는 마지막 구간은 매번 계산한다. 한 실행 안에서 반복 질문할 때는 `--interactive`로 모델 적재 시간도 아낄 수 있다.

```bash
./k200ctl solo 27b '주요 수치는 무엇인가요?' --document 자료.txt --document-cache 자료.kv --context 12288 --kv-q8 --lookup --fast-prefill --json
./k200ctl solo 27b '내용을 세 줄로 요약해 주세요.' --document 자료.txt --document-cache 자료.kv --context 12288 --kv-q8 --lookup --fast-prefill --json
```

- `--document-cache`는 로컬 CLI에서 `--document`, 분할 질의·어텐션·GDN, `--batch 8`을 쓸 때 지원한다. `--chat`, `--raw`와 함께 쓸 수 없다. 파일을 읽거나 쓰는 시점은 문맥 한도 안에서 처음 처리한 질문 한 번뿐이다. 저장할 문서 접두어가 96토큰 미만이거나 전체 입력이 128토큰 미만이면 캐시를 만들지 않는다. 이미 저장된 파일은 전체 입력이 128토큰 미만이어도 불러올 수 있다. 문서와 질문 사이의 최종 줄바꿈은 질문과 함께 다시 계산한다.
- 이 옵션은 토큰 ID와 모델의 중간 상태를 호스트에 한 번 전송한다. 캐시는 수백 MiB 크기의 **암호화되지 않은 개인 파일**이다. 본인만 쓸 수 있는 디렉터리에 새 이름을 지정하고 사용을 마치면 문서와 함께 관리한다. 신뢰할 수 있는 직접 생성 파일만 열어야 한다.
- 파일은 소유자 전용 권한으로 만들고 기존 이름을 덮어쓰지 않는다. 문서 내용, 실행 옵션, 실행 파일, 연산 라이브러리, 모델 파일의 위치와 파일시스템 정보, 저장 길이 및 SHA-256 무결성을 확인한다. 모델 전체를 다시 해시하지 않는다. 문서나 설정을 바꾸거나 실행 파일을 갱신했다면 새 파일명을 사용한다. 질문은 바꿔도 된다. 하드 링크, 심볼릭 링크 및 비공개 조건을 만족하지 않는 파일은 거부한다.
- `--json`의 첫 응답에서 `document_cache`가 `write` 또는 `read`인지 확인한다. `cached_tokens`는 실제로 재사용한 길이다. `document_bytes`는 헤더를 제외한 저장량이다. `prefill_s`에는 장치 상태 전송이 포함된다. 파일 열기와 검증, 최초 저장 확정, 모델 준비를 포함해 첫 응답까지 비교하려면 `elapsed_s`를 본다.

장문 복사에는 `--lookup`을 추가할 수 있다. 이미 확정된 마지막 16~64토큰과 가장 길게 일치하는 구간을 찾는다.
최장 일치 구간이 여럿이면 이어지는 후보가 모두 같을 때만 직접 복사 후보로 쓴다.
후보마다 본 모델이 검증하며 한 번이라도 다르면 해당 위치부터 다시 생성한다.
거절 직후에는 96토큰 동안 직접 복사를 멈춘다.
JSON의 `lookup_direct_calls`, `lookup_direct_proposed`, `lookup_direct_accepted`는 각각 직접 복사 시도 횟수와 제안·채택 토큰 수다.
`lookup_*` 합계에 이미 포함되어 있다.

재현 시험은 프로젝트 루트에서 실행한다. 첫 명령은 8,048토큰 입력 후 한도 초과, 대화 유지와 초기화를 검사한다.
두 번째는 동적 루프백 포트에서 HTTP와 스트리밍, 세션과 문서 캐시를 번갈아 검사한다.

```bash
python3 -B tests/dense_extended_kv.py | taskset -c 3 ./k200ctl solo 27b --chat --context 8192 --kv-bf16 --fast-prefill --tokens 16 --json
taskset -c 3 ./run --timeout 900 -- python -B tests/dense_extended_server.py
```

실행 기록을 별도 폴더에 남기려면 아래 명령을 사용한다. `8k`는 대화와 초기화를, `file8k`는 고정된 파일과 독립 질문 다섯 건을 검사한다.
`file8k`와 `file12k`에서는 `--mtp 1`~`3`을 지정하면 기본 묶음이 64행이고, `--mtp auto`와 `--lookup`은 128행을 유지한다. `file16k`는 `--mtp 0`이 필요하다.

```bash
python3 -B tests/benchmark-long 8k --fast-prefill
python3 -B tests/benchmark-long file8k --lookup
python3 -B tests/benchmark-long 16k --lookup --fast-prefill
python3 -B tests/benchmark-long file12k file12k --lookup --fast-prefill --document-cache ./bench12.kv
python3 -B tests/benchmark-long file8k --mtp 0 --fast-prefill
```

## HBM 예산

Q4_0 출력 버전은 15,149,081,856바이트 GGUF다. 기존 실험용 GGUF는 15,476,864,256바이트이며 출력층만 Q6_K다. Q6_K는 KL1 전용 배치로 바꾸는 과정에서 커지므로 출력층이 있는 PD1의 어텐션 층 수를 줄인다. Q4_0으로 바꾼 출력층은 원본과 토큰 선택이 달라질 수 있다.

```sh
python3 -B dense27/residency.py --tp-ffn --tp-query --tp-attention --tp-gdn --parallel-kv --prefill-batch 128 --cache-prefix --mtp 3 --context 4096 --model dense_quantize/models/Qwen3.8-27B-K200-Q4_0.gguf
python3 -B dense27/residency.py --tp-ffn --model $K200_HOME/models/deployment-validation/Qwen3.8-27B-Q4_0-experiment.gguf
```

메모리 계산에는 행렬 패딩, 입력 임베딩, KV, 순환 상태, MTP 갱신 기록, 넓은 행렬의 부분합과 문서 캐시가 들어간다. 실행기와 드라이버가 별도로 쓰는 메모리를 위해 실행 전 추산 여유가 각 칩에서 144MiB 이상이어야 한다. BF16이나 Q8 캐시를 사용하면 각 칩에 176MiB 이상의 여유가 필요하다. 감시 주기 사이의 짧은 최대치는 누락될 수 있다.

## 현재 설정의 연산

- 어휘 248,320개 중 칩마다 124,160개를 처리한다. 고속 경로는 8,704열짜리 14조각과 마지막 2,304열을 쓴다. 초안 검증 시 두 행을 묶어 계산할 수 있다. 먼저 검증한 행에서 거부가 발생하면 다음 행의 점수를 폐기한다. `score_pairs`는 두 행을 함께 계산한 횟수, `wasted_scores`는 버린 행 수다.
- GDN은 각 칩에서 합성곱, 정규화와 게이트 계산을 묶는다. 초안 4개 이상은 같은 키를 쓰는 여러 헤드가 갱신 기록을 공유한다. 소비 중인 기록과 새 기록은 별도 공간에 둔다. 합성곱은 연속된 행을 저장해 되돌릴 지점만 바꾼다.
- 초안의 문맥을 채울 때는 본 모델이 이미 읽은 임베딩을 다시 쓴다. 입력과 직전 상태를 묶어 정규화하고 투영은 기존 8행 단위로 유지한다. 주 어텐션의 KV는 두 시점씩 이웃해 둔다. 홀수 용량의 마지막 한 행은 패딩한다.
- `--fast-prefill`은 128행 입력을 처리할 때 일부 행렬의 FP32 부분합을 4개에서 2개로 줄인다. 덧셈 순서가 바뀌어 생성 문장이 달라질 수 있다. 기본 설정은 기존 합산 순서를 유지한다.
- 초기 적재 시 정렬된 Q4 가중치와 스케일은 각 바이트를 한 번씩 채운다. 패딩이 있으면 먼저 0으로 채운다. glibc에서는 FFN 임시 버퍼를 층 사이에 재사용한 뒤 모델과 초안을 올린 직후 여유 공간을 반환한다. 이 설정은 해당 실행 프로세스에 한정된다.

### 장문 시험 재현

프로젝트 루트에서 실제 장치가 비어 있을 때 실행한다. 한 번에 하나의 모델만 실행한다. 명령마다 `results/long-*` 아래에 읽은 토큰 수, 입력 시간, 캐시 사용량, 답변과 검증용 로그를 저장한다. 논리 CPU 기본값은 3이며 `--cpu`로 지정할 수 있다.

```sh
./tests/benchmark-long 4k file recall
./tests/benchmark-long --mtp 3 generate
./tests/benchmark-long --mtp auto eval write0 write1 write2
./tests/benchmark-long --mtp auto sweep0 sweep1 sweep2 sweep3
./tests/benchmark-long --mtp auto --fast-prefill 4k file
./tests/benchmark-long --prefill-batch 8 --no-parallel-kv recall
```

- `4k`는 4,021토큰 입력 뒤 한도가 넘는 질문을 보낸다. 다음 요청에서 대화가 유지되는지 확인하고 초기화 후 덧셈 답을 기록한다.
- `file`은 UTF-8 문서를 읽고 세 가지 질문을 독립적으로 처리한다. `generate`는 같은 파일로 동화와 표를 생성한 뒤 첫 요청을 반복한다. 마지막으로 짧은 사실 질문에 답한다.
- `recall`은 정답의 위치와 단어가 다른 문서 여섯 개를 사용한다. 저장한 답변의 양쪽 공백을 제거한 뒤 전체 일치와 단어 포함을 각각 집계한다.

### 출력 검증

```bash
./k200ctl solo 27b '13+29의 답은?' --mtp 0 --json > my-result.json
python3 -B dense27/verify_receipt.py my-result.json
```

확인 도구는 각 레이어의 계산에 필요한 연산 수와 실행기 카운터를 대조한다. 사용자가 만든 JSON·JSONL에는 프롬프트에 대한 답변과 장치 정보가 들어 있으므로 공개 전에 내용을 확인한다.
