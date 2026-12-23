# SIHo - K200

[MIT 라이선스](LICENSE) · [개발 기록과 실행 939건](history/README.md) · [27B 장문 성능](dense27/RESULTS.md) · [35B 최적화 실험](history/QWEN4.md)

Experimental inference backend for a Baidu Kunlun K200 (KL1). It supports device-resident inference, selected CUDA host APIs and Vulkan compute workloads. [English setup guide](docs/SETUP.md) · [Third-party components](THIRD_PARTY.md)

<p align="center">
  <a href="https://youtu.be/G5_5zgd-UKU"><img src="docs/images/siho-k200-overview.jpg" width="74%" alt="YouTube 본편 재생 | K200 한 장으로 Qwen3.8 27B 실행" title="Watch the full video on YouTube (52s)"></a>
  <a href="https://youtube.com/shorts/AiuzxYY0vQU"><img src="docs/images/siho-k200-shorts.jpg" width="23.4%" alt="YouTube 쇼츠 재생 | 최고 21.489 TPS와 중앙값 12.545 TPS 비교" title="Watch the TPS comparison on YouTube Shorts (25s)"></a>
  <br>
  <a href="https://youtu.be/G5_5zgd-UKU">▶ 본편 · 27B 추론 구조 (52초)</a>
  &nbsp;·&nbsp;
  <a href="https://youtube.com/shorts/AiuzxYY0vQU">▶ 쇼츠 · 초당 토큰 수 비교 (25초)</a>
</p>

K200 한 장의 두 연산 장치(PD)를 사용하는 추론 백엔드입니다. 작은 언어 모델, PyTorch와 ONNX 추론, 이미지와 영상 생성부터 시작할 수 있습니다. **27B와 35B 전용 실행기는 추가 소스와 라이브러리가 필요합니다.** 아래 표에서 필요한 모듈을 먼저 확인하세요.

| 하고 싶은 일 | 필요한 구성 | 시작 문서 |
| --- | --- | --- |
| K200에서 첫 답변 생성 | 기본 빌드와 Qwen2.5 0.5B | [작은 모델](resident_llm/README.md) |
| 로컬 safetensors 모델 실행 | 기본 빌드와 지원하는 모델 구조 | [지원 계열·메모리 검사](resident_llm/LOCAL.md) |
| 이미지와 영상 생성 | 기본 빌드와 SD 1.5 계열 가중치, 영상에는 모션 모듈 추가 | [단일 체크포인트·LoRA·영상](resident_media/README.md) |
| 기존 모델 연결 | 지원하는 계산 그래프와 연산 | [PyTorch](k200/solo_torch.md) · [ONNX](onnx_backend/README.md) · [세션 재사용](onnx_backend/SESSION.md) |
| C/C++ 앱 연결 | 이 저장소의 헤더와 라이브러리로 다시 빌드 | [CUDA·cuBLAS](cuda/README.md) · [cuDNN](cuda/CUDNN.md) · [Vulkan](vulkan/README.md) |
| 27B 전용 추론과 API | 별도 KL1 커널 소스, GGML 환경, 대상 GGUF | [27B 빌드](dense27/README.md) · [양자화](dense_quantize/README.md) · [API](dense27/SERVER.md) · [Ollama 호환 범위](dense27/OLLAMA.md) |
| 35B 전용 추론 | 별도 SDNN 플러그인 소스, GGML 환경, 대상 GGUF | [K200 모델 연산](qwen4_runner/README.md) · [CPU 혼합](llm/README.md) |

`solo`는 지원하는 신경망 연산을 K200에서 실행합니다. 호스트는 초기 적재, 토큰화, 장치 명령 제출, 전송, 입출력을 담당합니다. 지원하지 않는 연산은 오류로 보고합니다. CUDA 호환 계층은 호스트 호출의 일부를 구현하고 Vulkan은 등록된 계산 패턴을 처리합니다. 임의의 CUDA 실행 파일, PTX, SPIR-V 또는 모든 모델을 자동 변환할 수는 없습니다.

## 1. 준비

검증 환경은 Ubuntu 24.04 x86-64, Python 3.12, K200 한 장과 PD당 HBM 8,064 MiB입니다. 드라이버, XRE와 KL1용 XDNN은 직접 설치해야 합니다. 이 저장소에는 드라이버 로더, 펌웨어, SDK, 모델 가중치, 개인 캐시가 없습니다. 패키지 설치 전에 [의존성 목록과 버전](THIRD_PARTY.md)을 확인하세요.

```bash
git clone https://github.com/y5496694/SIHo-K200.git
cd SIHo-K200
sudo apt-get install build-essential python3.12-venv python3.12-dev xxd \
  libvulkan-dev mesa-vulkan-drivers glslang-tools
python3.12 -m venv .venv
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.lock
```

기본 SDK 경로는 다음과 같습니다. 경로가 다른 경우 `XRE`, `XDNN`, `K200_HOME`을 먼저 지정하세요. `K200_HOME`은 실행 잠금을 만들 수 있는 디렉터리여야 합니다.

```text
~/k200/
└── sdk/
    ├── xpu-4.33.0/    bin/xpu_smi, include/xpu/runtime.h, lib64/libxpurt.so
    └── xdnn/          include/xpu/xdnn.h, so/libxpuapi.so
```

## 2. 빌드와 검사

시스템 Vulkan 도구를 사용한다면 새 셸마다 `SDK=/usr`를 지정합니다. 기존에 직접 준비한 `$K200_HOME/env.sh`가 있으면 실행기가 읽습니다. 그 외에는 [기본 설정](scripts/sdk-env.sh)을 사용합니다.

```bash
export SDK=/usr
source scripts/sdk-env.sh
make doctor
make -j2 core
make offline
./k200ctl status
```

- `make doctor`는 경로와 도구, KL1 XDNN 해시를 확인합니다. `python3 scripts/doctor.py --runtime`은 드라이버와 센서 파일까지 검사합니다.
- `make offline`은 실제 카드 없이 Python과 CUDA 호환 계층을 검증하고 Vulkan은 Mesa Lavapipe로 대조합니다. 별도 모듈은 `make check-python`, `make check-cuda`, `make check-vulkan`으로 검사합니다. 표준 Python과 Bash만 있으면 `make check-guard`로 잠금과 CLI를 검사할 수 있습니다.
- 실제 실행은 Kunlun 드라이버의 `/proc/xpu`, `xpu_smi`, PCIe 루트 포트 AER 카운터, Intel `coretemp` 센서를 요구합니다. 두 PD와 온도, 메모리 상태가 정상인지 먼저 확인하세요. 감시 프로그램은 칩 또는 HBM 72°C, CPU 75°C에서 작업을 중단합니다. 이 값은 프로젝트의 중단 기준입니다.
- 장치가 비어 있을 때 한 작업씩 실행합니다. 서버와 CLI를 같이 실행하지 마세요. 상태와 온도 기록은 `guard-logs/`에 저장합니다. 빌드 또는 검사 실패 시 [문제 해결](docs/SETUP.md#troubleshooting)을 확인하세요.

## 3. 첫 실행

작은 모델부터 시작합니다. 첫 명령은 모델 파일 약 950 MiB를 다운로드하고 해시를 검사합니다. 두 번째는 장치를 열지 않고 입력을 확인합니다.

```bash
.venv/bin/python -B -m resident_llm.fetch
.venv/bin/python -B -m resident_llm '대한민국의 수도는?' --tokens 12 --dry-run
./k200ctl solo small '대한민국의 수도는?' --tokens 12 --json
```

로컬 모델은 지원 구조와 메모리를 먼저 점검할 수 있습니다.

```bash
.venv/bin/python -B -m resident_llm.local --model /path/to/model --inspect --context 2048
./k200ctl solo hf --model /path/to/model '안녕하세요' --tokens 32
```

이미지와 영상은 첫 실행에서 필요한 모델을 받습니다. 로컬 캐시가 준비된 뒤에는 `--offline`으로 다운로드를 막을 수 있습니다. 출력에는 새 파일명을 사용하세요.

```bash
./k200ctl solo image --prompt 'A sailboat at sunrise on a mountain lake' \
  --width 320 --height 320 --output boat.png
./k200ctl solo video --prompt 'Ocean waves rolling onto a beach at sunset' \
  --width 384 --height 256 --frames 12 --fps 6 \
  --parallel-video --head-tiles --shared-text --output coast.mp4
```

## 4. 27B와 35B 확장 모듈

`make core`는 아래 전용 실행기를 만들지 않습니다. `./dense27/check-deps`로 추가 파일을 먼저 확인하세요. 별도 GGML 라이브러리를 설치했다면 `make check-quantize`로 GGUF 변환기를 검사할 수 있습니다. 일반 llama.cpp와 SDK만으로는 전용 실행기를 빌드할 수 없습니다. 별도 초기화 코드와 커널 패키지가 준비되지 않았다면 기본 빌드의 `solo small`과 `solo hf` 경로를 사용할 수 있습니다.

```bash
# 27B 전용 의존성과 모델 준비 후
./dense27/check-deps
make dense27
./k200ctl solo 27b --chat --context 4096
./k200ctl solo 27b --chat --context 16384 --kv-q8 --lookup --fast-prefill

# 35B 전용 의존성과 모델 준비 후
make strict
./k200ctl solo chat --interactive --stream
```

16K 대화 예시는 MTP 초안 파일도 필요합니다. 초안이 없다면 `--lookup`을 빼고 `--mtp 0`을 사용하세요. 문맥 한도는 서식과 이전 대화, 답변 예산을 포함합니다. Q8 캐시와 빠른 입력은 답변을 바꿀 수 있습니다. `--document-cache`는 토큰과 중간 상태를 암호화하지 않고 저장합니다. 본인만 접근할 수 있는 디렉터리에서 직접 만든 캐시만 사용하세요.

## 측정 결과

[날짜별 개발 과정](history/DEVELOPMENT.md)과 [실험 자료](history/README.md)에서 개선 전후 수치, 중단된 실험, 장치별 메모리와 온도를 확인할 수 있습니다. `python3 -B history/verify.py`로 주요 수치를 다시 계산할 수 있습니다.

개발 장비 한 대에서 측정했습니다. 생성 속도는 첫 토큰 이후 구간이고 입력 시간은 모델 준비를 제외합니다. 추가 모듈의 측정은 해당 외부 의존성을 갖춘 개발 환경에서 수행했습니다.

| 시험 | 결과 | 조건 |
| --- | ---: | --- |
| 27B 일반 생성 | 12.54 토큰/초 | 한국어 12건, 각 128토큰, 3회 중앙값 |
| 27B 입력 4,021토큰 | 98.57초 / 94.86초 | 기본 / 빠른 입력, 3회 중앙값 |
| 27B 같은 문서 재시작 | 595.66초 → 13.51초 | 16,206토큰 중 16,176토큰 복원, 모델 준비와 첫 답변 완료 포함 |
| 35B 한국어 Heretic | 0.322 → 0.410 토큰/초 | 2PD 행 분할 끔 / 켬, 16토큰 답변 1건, `--cache 20` |
| 이미지 생성 | 4.83초 | 320×320, 16단계, 파이프라인 시간 |
| 영상 생성 | 10.57초 | 384×256, 12프레임, 4단계, 파이프라인 시간 |

세부 문서의 측정값은 개발 장비 기록입니다. 개인 로그와 모델을 제외했으므로 같은 입력과 하드웨어를 갖추고 직접 재측정해야 합니다. [벤치마크](tests/benchmark-long)와 [장치 감시 코드](guard.py)를 참고하세요.

## 프로젝트 안내

SIHo는 이 프로젝트에 사용하는 브랜드입니다. 이 저장소는 독립적인 호환성 구현입니다. 제품명은 지원 대상과 의존성을 설명하기 위해 표기했습니다. [외부 코드와 모델 고지](THIRD_PARTY.md)를 확인하세요.

## 라이선스

Copyright (c) 2026 SIHo

SIHo가 작성한 코드와 문서는 [MIT 라이선스](LICENSE)로 배포합니다. 외부 코드와 SDK, 모델 가중치에는 [각 제공자의 조건](THIRD_PARTY.md)이 적용됩니다.
