# 한 장의 K200으로 Qwen3.8-27B 실행

이 경로는 K200 두 칩과 CPU를 함께 쓴다. 이미 있는 `Qwen3.8-27B-Q4_0-experiment.gguf`와 외부 `mtp-Qwen3.8-27B-Q4_0.gguf`를 읽는다. CPU에서 KV, 순환 상태, 일부 투영, 초안 후보 선별과 서버 처리를 담당한다. CPU 코어 수와 메모리 대역폭에 따라 속도가 달라진다.

## 외부 실행 환경

실행기, 모델과 외부 커널은 별도 설치해야 한다. [K200 상주 추론](../dense27/README.md)과 입력 파일 구성이 다르다.

- `K200_HOME`은 기본 `$HOME/k200`이다. `models/deployment-validation` 아래에 Q6_K 출력층이 있는 위의 본 모델과 선택적인 MTP 초안 파일을 준비한다.
- `K200_LAUNCH_PACK`의 기본값은 `$K200_HOME/k200-launch-pack-v1`이다. `build/bin/llama-server`, `build/bin/libggml-kunlun.so`, `install/lib/libkunlunk200.so` 및 `install/lib/kunlunk200/kernels`가 필요하다. 이 서버와 플러그인은 이 분할 방식과 명령행 옵션을 지원하는 빌드여야 한다.
- `K200_DENSE_PROJECT`의 기본값은 `$K200_HOME`이다. 외부 보조 모듈 `$K200_DENSE_PROJECT/k200-deploy/k200.py`에서 GGUF 판독 및 CPU 배치 함수를 불러온다. 신뢰하는 코드만 지정한다.
- `--dry-run`도 서버, 가중치와 보조 모듈을 확인한다. 초안을 준비하지 않았다면 `--mtp 0`을 지정한다.

## 실행

한 번 로드하고 매번 생성되는 토큰을 보려면 다음 명령을 실행한다. 질문 사이에는 이전 대화를 기억하지 않는다. 한 줄에 질문 하나를 입력하고 `/quit`로 종료한다.

```bash
./k200ctl fast27 --interactive --tokens 128
./k200ctl fast27 '한 문장으로 인사해 줘.' --stream
```

프로젝트 최상위 폴더에서 세부 설정과 반복 시험을 실행할 수 있다.

```bash
python3 -B -m dense_fast --dry-run
./run --timeout 360 -- python -m dense_fast '대한민국의 수도는 어디인가요?' --tokens 12
./run --timeout 600 -- python -m dense_fast '한글의 창제 배경을 한국어로 자세히 설명해 주세요.' --tokens 64 --repeats 3 --json
```

단일 질문이나 반복 시험에서는 루프백 서버를 잠시 열고 종료한다. 여러 질문을 처리할 때는 다음 명령으로 가중치를 한 번만 올릴 수 있다. 시작 완료 뒤 별도 터미널에서 요청한다. 첫 터미널에서 Ctrl+C를 누르면 자원을 반환한다.

```bash
./run -- python -m dense_fast --serve
```

```bash
python3 -B llm/qwen.py ask '서울에서 가볼 만한 곳 세 곳을 알려주세요.' --port 18467 --tokens 64
```

## 계산 배치와 속도 확인

- 기본 설정은 물리 9코어, 문맥 512, 칩 두 개의 텐서 병렬 처리다. `--context` 값은 512~8192, `--cores`는 1~9 중에서 선택한다. 문맥에는 채팅 서식과 질문도 포함된다.
- `--ffn-layers 64`는 전체 FFN을 채널 방향으로 나눠 칩마다 중간 차원 8,704개씩 배치한다. 기본 `--attention-layers 64`는 전체 64개 블록의 대규모 어텐션 및 순환층 투영을 분할한다. 두 인자 모두 0부터 64까지 8단위로 조절한다.
- 출력층은 입력 폭 5,120, 어휘 수 248,320인 Q6_K 행렬이다. 31,040행짜리 블록을 PD마다 네 개씩 배치한다. 기존 2,048차원 Heretic 전용 플러그인과 별개의 커널이다.
- 기본 `--mtp 2`는 외부 초안 모델로 최대 두 토큰을 제안한다. 초안의 FFN도 두 칩에 분할한다. CPU 후보 인덱스로 어휘를 좁힌 뒤 본 모델의 전체 어휘 투영으로 검증한다. `--mtp 1`로 제안을 한 토큰으로 줄이거나 `--mtp 0`으로 끈다.
- 기본 `--tuned`는 두 칩의 투영 결과 결합, 직접 회수와 GDN 최적화를 켠다. `--no-tuned`로 해제할 수 있다. `--stock-lib`은 외부 launch pack의 가중치 재배열 라이브러리를 사용한다. 기본값은 [벡터화한 가중치 재배열](../dense27/quant/build-lib.sh)을 먼저 찾고, 빌드가 없으면 외부 launch pack의 라이브러리를 사용한다. `planned_library`와 `loaded_libraries`에 예상 경로와 실제로 서버가 읽은 경로가 나온다.
- 기본 배치의 계산용 가중치는 칩당 약 7,355 MiB로 예상된다. `--attention-layers 48`을 쓰면 약 6,871 MiB다. 장치마다 사용 가능한 8,064 MiB의 나머지는 연산 및 관리 버퍼에 사용된다. 실행 전에 실제 가용량과 예상 가중치 크기를 비교한다. 큰 배치나 긴 문맥에서는 메모리 한도에 도달할 수 있다.
- `--json`에서는 로드 시간 `setup_s`, 요청별 `timings`, 생성 속도 중앙값 `median_decode_tps`, 반복 답변 일치 여부 `same_text`를 확인한다. 매회 입력 캐시를 끄며 속도는 llama-server가 보고하는 첫 토큰 이후 생성 속도다. `q6_rows`와 `fused_ffn`은 서버 종료 시 집계된 두 칩의 전체 어휘 계산 행 수와 융합 FFN 호출 수다. 초안 검증을 위해 실제 반환 토큰보다 많은 행을 처리할 수 있다.
