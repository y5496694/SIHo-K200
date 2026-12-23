# K200 한 장에서 Qwen4 한국어 Heretic 실행

[35B 성능 변화와 Gate·HC 실험](../history/QWEN4.md) · [전체 측정 기록](../history/README.md)

**외부 KL1 백엔드에 적용하는 35B 전용 확장이다.** 소스와 SDK만으로는 전체 모델을 실행할 수 없다. 전용 GGML 로더와 플러그인 소스, 커널 이미지, 가중치는 포함하지 않는다. 모든 구성 요소에 접근할 수 있는 환경에서 아래 절차를 사용한다. CPU와 K200을 함께 쓰는 모드는 [혼합 실행기](../llm/README.md)를 참고한다.

## 준비

x86-64 Linux와 GCC의 C++17, Python 3.12, K200 한 장의 두 PD가 필요하다. 드라이버나 펌웨어를 변경하지 않는다. 프로젝트 루트에서 아래 변수를 설정하며 이미 설정한 변수는 유지한다.

```sh
export K200_HOME="${K200_HOME:-$HOME/k200}"
export XRE="${XRE:-$K200_HOME/sdk/xpu-4.33.0}"
export XDNN="${XDNN:-$K200_HOME/sdk/xdnn}"
```

기본 모델은 `$K200_HOME/qwen4-4pd/models/pbomaster-Qwen4-35B-A3B-Heretic-v3-KO-Gate-Q4_K_M/Qwen4-35B-A3B-Heretic-v3-KO-Gate-Q4_K_M.gguf`이며 크기는 36,078,192,352바이트다. `python3 -B qwen4_analysis/inspect_gguf.py --manifest`로 헤더와 텐서 배치를 장치 없이 확인할 수 있다.

외부 의존성에는 `$XRE`의 헤더와 라이브러리, `$XDNN/so`, `$K200_HOME/dual/install`의 헤더와 `lib/libkunlunk200.so.0.7.15`, `$K200_HOME/qwen4-4pd/src-kunlun`의 llama·GGML 헤더가 있다. 아래 항목은 모두 `$K200_HOME/qwen4-4pd/experiments/sdnn-codex-v1/`을 기준으로 한다.

| 상대 경로 | 용도 |
| --- | --- |
| `ko-mtp/warm-baseline/owner-review/lib/` | Qwen4 전용 로더가 들어 있는 libllama.so.1, libggml.so.1, libggml-base.so.1 |
| `ko-mtp/warm-baseline/cpu-provider/libggml-cpu.so` | 호스트 입출력 버퍼 제공 및 CPU 그래프 요청 차단·집계 |
| `ko-mtp/gdn-align/plugin-v1/` | 백엔드 원본과 검증된 커널 이미지 |
| `ko-mtp/gdn-align/captured-fixture-review/kernel-155-review/ko-review/lib/` | 플러그인 링크용 libggml-base.so.1 |
| `ko-mtp/startup-quality/`, `expert/`, `ko-mtp/standalone/greedy/` | 시작 검사와 장치 토큰 선택 코드 |
| `integrated/validated/native/` | KL1 네이티브 커널 경로 |
| `ko-mtp/replay-batch/build-v3/`, `ko-mtp/gdn-align/plugin-v1/libxpurt.so.1` | 선택적 CPU 시뮬레이터 의존성 |

추가 헤더 검색 경로는 [빌드 스크립트](../qwen4_analysis/build.py)의 `relative_includes` 목록에 있다. 스크립트는 외부 원본에서 필요한 코드가 각각 정확히 한 번 나타나는지 확인한다. 일치하지 않으면 해당 외부 버전은 지원하지 않는다. 빌드 출력은 `qwen4_analysis/build/`와 `qwen4_runner/bin/`에 쓴다.

## 빌드와 사용

프로젝트 루트에서 다음 명령을 차례로 실행한다. 첫 두 명령을 `make strict`로 함께 실행할 수 있다.

```sh
python3 -B qwen4_analysis/build.py
qwen4_runner/build
./k200ctl solo chat '대한민국의 수도는? 한글 두 글자로만 답하세요.' --tokens 4 --json
./k200ctl solo chat '광합성을 한 문장으로 설명해 줘.' --tokens 64 --stream
```

`./k200ctl solo chat`은 `./run`을 통해 `qwen4_runner/qwen.py`를 실행하고 온도와 장치 상태를 감시한다. 실제 장치에서는 보호 실행기를 통해서만 시작할 수 있다.

여러 질문을 처리할 때는 `--interactive`로 모델을 한 번만 준비한다. 한 줄에 한 질문을 입력한다. **매번 문맥과 샘플러를 새로 만들며 이전 대화는 기억하지 않는다.** 공백 줄은 건너뛴다. `/quit`, `/exit` 또는 Ctrl+D로 종료한다. 질문을 기다리는 동안에도 모델과 장치 사용권을 유지한다.

```sh
./k200ctl solo chat --interactive --stream
printf '%s\n' '대한민국의 수도는?' '일본의 수도는?' | ./k200ctl solo chat --interactive --tokens 8 --json
```

- 기본값은 단일 사용자 대화, 추론 모드 끔, greedy 선택, 512토큰 문맥, 최대 32토큰 생성이다. `--raw`로 완성한 대화 템플릿을 직접 넣을 수 있다. 특수 토큰도 해석하므로 신뢰하는 로컬 입력에 사용한다.
- `--context`는 128부터 4096까지 128 단위로 지정한다. 대화 템플릿을 포함한 입력 토큰 수와 생성 예산의 합이 이 값보다 작아야 한다. 문맥을 초과하거나 연산이 실패하면 프로세스가 종료된다.
- `--stream`은 생성 중에 완성된 UTF-8 문자를 바로 출력한다. 생성 예산이 문자 중간에서 끝나면 마지막 불완전한 바이트는 대체 문자로 표시한다. `--json`과 함께 사용할 수 없다.
- `--cache N`은 각 PD에서 144 MiB짜리 Q4_K 전문가 저장 공간 세 개에 더해 최대 N개까지 필요에 따라 할당한다. N의 범위는 0~20이며 실기 기본값은 12, 시뮬레이터는 0이다. 명령줄 값을 생략하면 `K200_BANK_CACHE` 환경 변수로 기본값을 바꿀 수 있다. 문맥이 길거나 메모리가 부족하면 이 값을 낮춘다.
- `--json`은 답변, 토큰 ID, 모델 준비 시간, 첫 토큰까지 프롬프트 처리 시간, 이후 생성 속도, 각 PD의 완료 횟수와 Q4_K 전송량을 출력한다. 생성 토큰이 두 개 미만이면 `post_first_tps`는 null이다. `--interactive --json`은 질문마다 JSON 한 줄을 출력하며 첫 질문에만 모델 적재 시간을 포함한다. 입력 대기 시간은 제외한다. `model_held_bytes`는 질문 사이에 유지하는 모델 할당량이며 `released_bytes_still_tracked`는 해당 요청 종료 후 추가로 남은 할당량이다.
- `--verbose`는 상세 로그를 표준 오류에 보낸다. CL·SDNN 카운터는 플러그인이 직접 추적하는 작업만 센다. `guard-logs/`에서 하드웨어 작업 수와 온도를 별도로 확인할 수 있다.

## 두 PD 병렬 처리

기본 설정에서는 큰 Q4_K·Q6_K 행렬의 출력 행을 둘로 나눈다. 두 PD에 같은 입력을 보낸 뒤 각 PD가 절반씩 계산한 결과를 원래 행 순서로 이어 붙인다. 한 출력을 계산하는 커널과 누산 순서는 그대로다. 같은 요청 안에서 반복해서 읽는 가중치의 복사본을 상대 PD에 최대 512 MiB까지 보관한다. 원본 버퍼를 수정하거나 해제하면 해당 상태를 무효화한다.

입력을 한 번에 최대 128토큰씩 처리한다. 한 묶음이 4토큰 이상이고 연산 조건이 맞으면 F32 라우터와 Q6_K 전문가 Down에서 두 PD가 입력 토큰을 나눠 처리한다. 1~3토큰 묶음은 이 두 연산의 기존 경로를 쓴다.

`--cache 0`은 Q4_K 전문가 저장 공간의 추가 창만 끈다. `--no-dual-rows`는 출력 행 분할, 상대 PD의 가중치 캐시, 라우터와 전문가의 입력 분할을 함께 끈다. 어느 설정에서나 모델의 층은 두 PD에 나뉘어 있다.

```sh
./k200ctl solo chat '무지개의 일곱 색을 순서대로 나열해.' --tokens 16 --cache 20 --json
./k200ctl solo chat '무지개의 일곱 색을 순서대로 나열해.' --tokens 16 --cache 20 --no-dual-rows --json
python3 -B qwen4_analysis/inspect_gguf.py --context 512 --cache 20
```

- `windows[].dual_rows.weights`는 해당 PD에서 보낸 가중치 바이트다. `retained`는 상대 PD가 보관한 바이트, `reused`는 재전송을 생략한 호출 수다. `dual_router`와 `dual_q6`에 병렬 입력 처리 건수가 나온다. 해당 경로를 쓰지 않은 요청에서는 항목이 생략된다.
- `inspect_gguf.py`의 추정치는 복사본 한도 전체를 포함한다. 임시 전송·연산 버퍼, 선택한 Q6_K 전문가의 임시 가중치, 드라이버 사용량은 추가로 필요하다. 실제 최고 관측량은 보호 실행 기록에서 확인한다.
- 두 PD 출력 비교에서 816회, 17,573,888개 값이 원본과 비트 단위로 일치했다. 라우터 39회와 Q6_K 전문가 80회도 같은 방식으로 대조했다. 비교용 실행은 기준 커널을 한 번 더 실행하고 결과를 호스트로 가져온다. 일반 실행에는 이 비교가 없다.

### 한 장에서 측정한 35B 성능

같은 실행기에서 병렬 처리 옵션만 바꿔 두 질문을 같은 순서로 한 번씩 실행했다. 각 질문은 서식을 포함해 37토큰이다. 두 조건 모두 문맥 512토큰, `--interactive --tokens 16 --cache 20`, MTP 끔, CPU 그래프 호출 0회였다. 아래 값은 이 짧은 시험에서 측정한 결과다.

| 항목 | 분할 끔 | 분할 켬 |
| --- | ---: | ---: |
| 첫 질문의 모델·문맥 준비 | 14.50초 | 14.88초 |
| 준비 후 첫 토큰까지 | 55.94초 | 52.50초 |
| 첫 토큰 이후 15개 생성 | 46.58초 | 36.62초 |
| 첫 토큰 이후 속도 | 0.3220토큰/초 | **0.4097토큰/초** |
| 첫 질문 전체 경과 시간 | 117.03초 | 104.00초 |
| 두 번째 질문의 준비 후 첫 토큰까지 | 55.88초 | 52.63초 |

첫 답변은 16토큰 한도에서 끊겼다. 첫 토큰 이후 속도는 27.21% 올랐고, 준비와 입력을 포함한 첫 요청의 전체 시간은 11.13% 줄었다. 두 번째 답변은 `서울` 한 토큰이라 생성 속도를 계산하지 않았다. 두 답변 모두 조건 간 토큰 ID가 일치했다. `--json`의 `prefill_s`는 모델·문맥 준비가 끝난 뒤 첫 토큰이 결정될 때까지의 시간이다. 두 입력의 `prefill_s` 합계는 111.82초에서 105.13초로 5.98% 줄었다.

분할 켬 감시 기록에서 관측한 최대 HBM 사용량은 PD0 6,851 MiB, PD1 6,730 MiB다. 분할 끔에서는 각각 6,388 MiB와 6,430 MiB였다. 일반 사용은 기본 `--cache 12`로 시작한다. CPU 3번을 사용할 수 있는 환경에서 측정 설정을 재현하려면 프로젝트 루트에서 Bash로 실행한다.

```bash
questions=('무지개의 일곱 색을 순서대로 나열해.' '대한민국의 수도는? 한글 두 글자로만 답하세요.')
opts=(--interactive --tokens 16 --cache 20 --json --verbose)
printf '%s\n' "${questions[@]}" | taskset -c 3 ./k200ctl solo chat "${opts[@]}" --no-dual-rows
printf '%s\n' "${questions[@]}" | taskset -c 3 ./k200ctl solo chat "${opts[@]}"
```

## 연산과 메모리

두 PD가 40개 본 레이어를 차례로 실행한다. 입력 토큰 임베딩은 PD0에 올리고, PLE 임베딩은 읽기 전용 GGUF 매핑에서 필요한 행만 전송한다. Q6_K 전문가와 일반 가중치, KV 상태는 장치에 둔다. 호스트는 14,400 MiB의 Q4_K 전문가를 한 번 재배열하고, 장치가 고른 전문가 ID에 해당하는 조각을 HBM에 전송한다. 따라서 전체 모델이 장치 메모리에 상주하지 않는다. 모델 파일 매핑과 호스트 버퍼를 위한 시스템 RAM 및 PCIe 대역폭이 필요하다.

모델 그래프와 다음 토큰 선택은 K200이 담당한다. CPU는 시작 검사 준비, 토큰화, 프롬프트 구성, 텐서 배치, 메모리 전송과 출력 처리를 맡는다. CPU 그래프 요청이 발생하거나 두 PD 중 어느 한쪽의 그래프 완료 기록이 없으면 실패한다. MTP는 끈다.

기존 로더의 입력 임베딩 자동 배치는 PD 네 개를 전제로 한다. `main.cpp`는 두 입력 테이블의 자료형과 크기를 지정해 플러그인의 `k200_input_rows_type_v1`을 호출하고, 반환받은 버퍼를 `tensor_buft_overrides`로 두 입력에 명시한다. PLE 매핑은 `KUNLUN0_FileRows`가 관리하므로 llama의 기본 지연 로딩은 끈다. `qwen4_analysis/build.py`는 두 PD만 등록하고 Q4_K 전문가 버퍼와 전송 경로를 교체한다.

## 장치 없는 회귀 검사

```sh
python3 -B qwen4_runner/test_offline.py
qwen4_analysis/check
qwen4_runner/build --replay
printf '%s\n' '서울' '부산' | python3 -B qwen4_runner/qwen.py --replay --interactive --raw --tokens 2 --json
```

첫 검사에서 파일이 없는 항목은 건너뛴다. 나머지 명령은 해당 외부 개발 트리와 시뮬레이터가 필요하다. 첫 검사는 라이브러리 지문, 가중치 배치, GGUF 대화 템플릿, 연속 두 질문의 독립성, UTF-8 분할과 실행 제한을 확인한다. Jinja2가 없으면 대화 템플릿 비교를 건너뛴다. `--replay`는 CPU 시뮬레이터를 사용하고 결과 또는 표준 오류에 `cpu-simulated-kl1`을 기록한다. 기존 시뮬레이터가 준비 과정에서 가상 PD 네 개를 요구하므로 네 개를 초기화하고 모델 그래프는 앞의 두 개만 사용한다. 시뮬레이터의 시간과 카운터는 실제 K200 성능을 나타내지 않는다.
