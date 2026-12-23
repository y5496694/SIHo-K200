# 한국어 Qwen4 Heretic 혼합 실행기

**이 경로는 CPU와 K200을 함께 사용합니다.** 모델 그래프를 K200에서 실행하는 경로는 [35B 단독 실행기](../qwen4_runner/README.md)에서 확인합니다. 두 방식 모두 Qwen4 전용 외부 구성 요소를 요구합니다. 일반 llama.cpp와 SDK만 설치한 상태에서는 사용할 수 없습니다.

## 필요한 외부 파일

이 저장소는 아래 배포 도구, 수정된 서버, 커널 이미지, 바이너리, 가중치를 포함하지 않습니다. 사용 권한이 있는 호환 빌드를 직접 준비해야 합니다. 각 환경 변수에는 절대 경로를 지정합니다.

| 변수 | 기본 위치 | 필요한 파일과 용도 |
| --- | --- | --- |
| `K200_HOME` | `~/k200` | `qwen4-4pd/src-upstream`의 llama·GGML 헤더와 `qwen4-4pd/build-cpu/bin/llama-server` |
| `XRE` | `$K200_HOME/sdk/xpu-4.33.0` | XRE의 `include`, `lib64`, `bin/xpu_smi` |
| `XDNN` | `$K200_HOME/sdk/xdnn` | KL1용 `so/` 라이브러리 |
| `K200_UNIVERSAL` | `$K200_HOME/universal` | 모든 배치에서 쓰는 `k200-deploy/k200.py`와 관련 모듈. 일반 GGML 경로에서는 `final-build/llama-build/bin`과 `final-build/install/lib`도 사용합니다. |
| `K200_STATION` | `$K200_HOME/station-k200-live` | SDNN용 `pack.h`, `ko_q6_head_sdnn_wide-image.h`, `lib/`의 `libggml-cpu.so.1`, `libggml-base.so.1`, `libllama.so.1` |
| `K200_FFMPEG_DIR` | `/usr/bin` | 선택적 영상 입력을 처리하는 `ffmpeg` 위치 |

기본 모델은 `$K200_HOME/qwen4-4pd/models/pbomaster-Qwen4-35B-A3B-Heretic-v3-KO-Gate-Q4_K_M/Qwen4-35B-A3B-Heretic-v3-KO-Gate-Q4_K_M.gguf`입니다. 크기는 36,078,192,352바이트입니다. `--vision`은 같은 디렉터리의 `mmproj-Qwen4-35B-A3B-Heretic-v3-KO-Gate-BF16.gguf`를 요구합니다.

`llm/build-sdnn`은 x86-64 AVX2, OpenMP와 C++17을 사용해 `llm/libsdnn.so`를 만듭니다. 이 플러그인은 `k200_q6_head_attach` 등의 확장 기호가 있는 GGML CPU 라이브러리를 요구합니다. `K200_UNIVERSAL`의 Python 모듈과 `K200_STATION` 라이브러리는 실제 코드를 실행하므로 신뢰하는 설치 경로만 지정합니다.

## 빌드와 실행

프로젝트 루트에서 플러그인을 한 번 빌드하고 배치 계획을 확인합니다. `--dry-run`에도 외부 파일과 모델이 필요합니다.

```bash
make llm
python3 -B llm/qwen.py serve --dry-run
```

한 번만 질문하려면 `chat`을 사용합니다. 서버를 시작해 질문 한 건을 처리하고 자체 서버를 종료합니다. 표준 출력에는 답변만 남습니다. `--json`으로 토큰 수, 소요 시간과 가속기 실행 정보도 받을 수 있습니다.

```bash
./run -- python3 llm/qwen.py chat '한국어로 인사를 해줘.' --tokens 64
```

여러 요청에 같은 모델을 쓰려면 아래 명령으로 서버를 실행합니다.

```bash
./run -- python3 llm/qwen.py serve
```

서버에서 준비 메시지가 나오면 다른 터미널에서 질문합니다. 첫 터미널에서 Ctrl+C로 종료하면 K200을 다른 작업에 사용할 수 있습니다.

```bash
python3 llm/qwen.py ask '하루 동안 서울을 여행하는 코스를 짜 줘.' --tokens 256
python3 llm/qwen.py ask '한글 창제의 배경을 설명해 줘.' --json
```

OpenAI 형식의 로컬 주소는 `http://127.0.0.1:18462/v1`입니다. `GET /v1/models`에서 실행 중인 모델 ID를 조회하고 `POST /v1/chat/completions`로 요청합니다. `ask` 명령은 단일 요청만 보냅니다. 대화 이력이나 멀티모달 입력은 클라이언트에서 메시지 배열로 보냅니다. 서버는 한 번에 하나의 대화만 처리합니다. 기본 문맥은 8,192토큰입니다.

## 검증

```bash
python3 -B -m unittest -v llm.test_qwen
./run --timeout 240 -- python3 llm/qwen.py smoke --cores 9 --context 8192 --bench-tokens 64 --repeats 3
```

`--dry-run`은 위의 외부 파일이 있을 때 호스트 경로, 코어와 배치 계획을 확인합니다. 장치나 드라이버를 열지 않습니다. 실기 `smoke`는 비어 있는 포트에서 자체 서버를 실행하고 한국어 응답에 ‘서울’이 포함되는지, 요청한 모든 PD가 행렬 연산을 수행했는지, 정상 종료했는지 확인합니다. 장치를 열거나 가중치를 올리는 로그는 연산 증거에 포함하지 않습니다.

`--bench-tokens`는 추가로 한국어 서술형 질문을 보냅니다. 속도 비교에는 실제 생성된 토큰 수와 `benchmark.timings.predicted_per_second`를 확인합니다. `--repeats`로 같은 질문을 반복하면 프롬프트 캐시를 재사용할 수 있습니다. `median_decode_tps`는 이 반복의 생성 속도 중앙값이며 `same_text`는 반복마다 출력 텍스트가 일치했는지 나타냅니다. `request_s`는 모델 로드가 끝난 뒤 해당 HTTP 추론 요청 전체 시간입니다. `sdnn_columns`는 MTP 초안과 검증을 포함해 실기 출력층이 계산한 총 열 수입니다.

## 배치 선택

* `--sdnn`은 K200 한 장 전용입니다. 이 모드는 CPU용 GGML 그래프에 SDNN 호출을 연결합니다. `--device none`으로 시작하는 서버의 Q6_K 출력층이 두 PD에서 직접 실행됩니다. 나머지 레이어, 전문가와 KV는 호스트에 있습니다. `sdnn.cpp`는 62,080행 SDNN 커널 및 패커를 재사용하고 PD마다 두 파티션을 배치합니다. 기존 Heretic 파일에서 직접 읽은 전체 어휘 248,320행이 대상입니다. 입력을 PD마다 한 번씩 보내며 두 칩을 모두 실행한 뒤 결과를 읽습니다. 각 배치 폭의 첫 실행은 칩당 열별 16개의 로짓을 동일한 GGUF 가중치의 CPU 내적과 비교합니다. 모든 결과가 유한한지와 출력 버퍼 경계를 매번 검사합니다.
* 기본 Heretic 모델과 K200 한 장에서는 SDNN 모드가 자동 선택됩니다. 이 구성에서는 llama.cpp가 자체 GPU를 찾지 못했다는 경고를 표시할 수 있습니다. 실제 출력층 계산은 `KUNLUN Q6 SDNN dispatch PD0` 및 `PD1`과 최종 열 수로 확인합니다.
* 일반 GGML 방식은 `./run -- python3 llm/qwen.py serve --ggml`로 실행합니다. 외부 통합 GGML-Kunlun 빌드가 양자화 형식 및 칩별 여유 HBM에 따라 투영 행렬을 배치합니다. Heretic은 `--gpu-layers 0`에 텐서별 배치를 추가합니다. 전문가와 KV는 호스트에 두고 일반 행렬 207개를 두 칩에 배치할 계획입니다. 실제 사용량은 계산 버퍼, MTP 활성화 여부 등에 따라 달라집니다.
* `--model /path/to/file.gguf`는 일반 GGML 실행기에서 다른 GGUF를 선택합니다. 분할본은 첫 파일을 지정합니다. 모델별 아키텍처·연산·양자화 지원이 필요하며 임의의 CUDA 또는 Vulkan 프로그램 호환성을 보장하지 않습니다. `--panel`은 일반 실행기의 별도 실험용 전문가 커널로 실기 검증이 필요합니다.
* `--cpu`는 같은 모델을 별도 CPU 전용 서버로 실행합니다. `--cores`는 물리 코어 1~9개, `--context`는 문맥 크기입니다. `--mtp`는 Heretic GGUF에서 1토큰 초안을 사용합니다. `--vision`은 함께 보관된 BF16 프로젝터를 호스트에 읽어 입력 이미지 처리 기능을 켭니다. 영상·이미지 생성은 상위 폴더의 별도 미디어 백엔드를 사용합니다.
* SDNN 모드에서는 물리 9코어에 스레드를 고정하고 MTP를 끕니다. `--no-pin`으로 코어별 고정을 해제할 수 있습니다. CPU 전용 및 일반 GGML 모드는 기본 4코어이며 `--pin`으로 고정합니다. `--poll`은 GGML의 대기 중 폴링 수준으로 기본값은 0입니다. `--mtp-depth 0`은 초안 사용을 끄고 1과 2는 초안 길이를 지정합니다. 길이에 따라 모델이 검증하는 배치의 폭과 최종 토큰이 달라질 수 있습니다.
