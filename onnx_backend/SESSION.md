# 입력을 바꿔 가며 K200에 상주한 ONNX 모델 실행하기

`from onnx_backend.session import InferenceSession`으로 가져옵니다. [ONNX Runtime Python API](https://onnxruntime.ai/docs/api/python/api_summary.html)의 `get_inputs()`, `get_outputs()`, `run(output_names, input_feed)` 호출 형태를 지원합니다. 구현은 이 프로젝트의 [K200 상주형 ONNX 경로](README.md#k200-상주형-onnx-경로)를 씁니다. K200의 PD 한 개에서 실행하며 CPU 추론 대체 경로가 없습니다. ONNX Runtime 실행 공급자 등록, 다른 공급자 선택, ORT 세션·실행 옵션과 I/O 바인딩은 지원하지 않습니다.

## 바로 실행하기

프로젝트 루트에서 새 예제 디렉터리를 만들고 두 가지 토큰 입력으로 실행합니다. 아래 예제에서 첫 호출은 전체 출력을, 두 번째 호출은 `y`만 가져옵니다.

```bash
.venv/bin/python -B -m onnx_backend.workloads decoder demo-session
./run -- python -B - <<'PY'
import numpy as np
from onnx_backend.session import InferenceSession

with np.load("demo-session/in.npz", allow_pickle=False) as data:
    feeds = {key: data[key] for key in data.files}

with InferenceSession("demo-session/model.onnx", device=0, pack=True) as session:
    for arg in session.get_inputs() + session.get_outputs():
        print(arg.name, arg.type, arg.shape)
    y, present_k, present_v = session.run(None, feeds)
    feeds["ids"] = (feeds["ids"] + 1) % 256
    feeds["pos"] = (feeds["pos"] + 1) % 32
    y2, = session.run(["y"], feeds)
    assert not np.array_equal(y, y2)
    assert session.last_run["cache_hit"]
    print(session.last_run)
PY
```

예제의 어휘 크기 256과 위치 표 길이 32는 이 모델에만 해당합니다. 토큰과 위치가 각각 `[2, 13]`이라서 두 번째 호출에 전송할 ID는 장치의 INT32 형식으로 총 208바이트입니다. 출력 선택은 호스트로 복사하는 배열을 결정합니다. 그래프 전체의 실행 계획은 유지합니다.

## 호출 규약

| 항목 | 동작 |
| --- | --- |
| `InferenceSession(path_or_bytes, *, device=0, pack=False, fold_bn=False, promote=False)` | 신뢰하는 로컬 ONNX 파일의 문자열 경로나 `Path` 또는 자체 완결형 ONNX `bytes`를 받습니다. 외부 가중치 파일이 있는 모델은 파일 경로로 엽니다. 처음에는 모델 구조와 연산을 검사하고 첫 `run`에서 장치를 엽니다. |
| `get_inputs()`, `get_outputs()` | 선언 순서에 따라 `name`, `type`, `shape`를 가진 객체 목록을 돌려줍니다. 예를 들어 `tensor(int64)`와 `["batch", 13]`입니다. 이름 없는 동적 차원은 `None`입니다. 모델에 포함된 초기 가중치는 입력에서 제외합니다. 메타데이터 조회에는 장치가 필요 없습니다. |
| `run(output_names, input_feed)` | 입력 이름과 NumPy 배열을 매핑합니다. 모든 입력을 요청마다 제공하고 자료형과 기호 차원을 맞춥니다. 출력 이름으로 `None` 또는 빈 목록을 주면 전체를, 목록이나 튜플을 주면 그 순서대로 FP32 NumPy 배열의 목록을 반환합니다. |
| `clear_cache()` | 준비한 장치 가중치와 빈 버퍼를 해제합니다. 다음 호출은 다시 준비합니다. 장치를 열었다면 해제 후의 계수기를 반환합니다. |
| `close()` | 장치와 모델 참조를 해제합니다. `with` 블록을 벗어날 때 자동으로 호출됩니다. |

`device`는 0 또는 1입니다. `pack=True`는 고정 행렬·합성곱 가중치를 장치에서 INT16 형식으로 준비합니다. `fold_bn=True`는 조건을 만족하는 고정 Conv와 추론용 BatchNormalization을 통합합니다. 두 설정 모두 반올림에 영향을 줄 수 있습니다. `promote=True`는 원본 FP16 자료를 FP32로 확장합니다. 입력은 원래 자료형을 유지하고 반환값은 FP32입니다. 명시적인 FP16 반올림 경계 등 변환할 수 없는 그래프는 거절합니다. 각 옵션은 기존 `--pack`, `--fold-bn`, `--promote`에 대응합니다.

## 어떤 상태를 재사용하나요

- 세션마다 한 가지 입력 모양과 정수 제어값 조합을 보관합니다. 같은 조합에서는 장치에 준비된 상수와 전치·패킹·정규화 계수를 재사용합니다. 호출마다 새 입력을 전송합니다. 불리언 마스크 변환도 다시 실행합니다.
- 토큰과 위치 ID는 원래 정수형에서 범위를 확인하고 INT32로 전송합니다. 여러 표에 같은 ID를 쓰면 가장 짧은 표에도 유효해야 합니다. 직접 참조하거나 연속된 뷰를 거친 인덱스의 값만 바뀌면 계획을 유지합니다. 이 규칙은 FP32 입력의 임의 한 축에서 실행하는 `Gather`에도 적용됩니다. 이때 고정된 인덱스에는 음수를 쓸 수 있습니다.
- 입력 모양, `Reshape` 크기, `Slice` 범위나 간격, `Pad` 폭 같은 정수 제어값이 달라지면 먼저 새 계획을 검증합니다. 같은 배열을 ID와 크기 양쪽에 쓰면 크기 변경도 검사합니다. 유효한 새 계획으로 교체할 때 이전 가중치를 해제하고 다시 준비합니다. 잘못된 입력은 기존 계획을 유지한 채 거절합니다.
- [opset 24 외부 KV 캐시](README.md#외부-kv-캐시가-있는-attention)의 `nonpad_kv_seqlen`도 정수 제어값입니다. 예를 들어 `[2, 9]`를 `[9, 2]`로 바꾸면 최장 길이는 같아도 배치별 인과 마스크가 달라져 다시 준비합니다. 길이가 매번 달라지는 작업에서는 이 비용도 측정해야 합니다.
- 대화 기록이나 이전 예측을 자동으로 이어 쓰지 않습니다. 모델이 이전 K/V 캐시를 입력으로 받는다면 호출자가 해당 배열을 제공해야 합니다. 요청 사이에 전달하는 출력은 호스트를 거칩니다.
- 세션의 호출은 직렬로 처리됩니다. 실행이 끝날 때까지 호출자가 입력 배열을 다른 스레드에서 수정하지 않아야 합니다. 장치를 연 세션을 복사하거나 프로세스 사이에 공유할 수 없습니다. 장치 실행이나 전송 검증이 실패하면 세션을 닫습니다.

## 전송량과 지연 시간 확인하기

`session.last_run`에서 마지막 성공 호출의 기록을 읽습니다. 호출이 실패하면 `None`입니다. `cache_hit`는 계획 재사용 여부이고 `preparations`는 누적 준비 횟수입니다. `weight_ops`, `input_ops`, `resident_ops`는 단계별 계획을 보여줍니다.

| 단계 | 측정값 |
| --- | --- |
| `plan_s` | 입력 검사, 필요 시 특수화, ID 형식 준비 |
| `setup_s`, `setup` | 첫 장치 열기, 계획 교체 시 이전 버퍼 해제, 가중치 준비. 재사용 시 가중치 전송과 추가 패킹이 없습니다. |
| `input_s`, `inputs` | 이번 요청의 입력 전송과 마스크 등 입력 의존 연산 |
| `inference_s`, `inference` | 장치 추론과 완료 동기화. 커널이 없거나 호스트·다른 PD와의 전송이 발생하면 실패합니다. |
| `readback_s`, `readback` | 요청한 출력만 호스트로 복사합니다. 전송량이 실제 배열 크기와 일치해야 합니다. |
| `total_s`, `live_bytes` | 호출 전체 소요 시간과 임시 텐서 해제 뒤 남은 장치 할당량입니다. |

다음 실기 시험은 디코더 ID, 불리언 주의 마스크, 이미지, 인코더 입력을 차례로 바꿉니다. `--device 1`로 다른 PD를 선택하거나 `vision`처럼 단일 사례를 지정할 수 있습니다.

```bash
./run -- python -B -m onnx_backend.bench_session --device 0 --pack --fold-bn --repeat 7
./run -- python -B -m onnx_backend.bench_session vision --device 1 --pack --fold-bn --promote --repeat 7
.venv/bin/python -B -m unittest -v onnx_backend.test_session
```

실기 시험은 동일 입력 순서로 매번 준비하는 `Program.run`과 재사용 세션을 비교합니다. 각 경로에서 장치를 한 번 열고 반복 실행합니다. 첫 호출을 제외한 지연 시간 중앙값이 `fresh_median_s`, `session_median_s`입니다. `speedup`은 앞 값을 뒤 값으로 나눈 비율이므로 1 미만이면 해당 사례에서 세션이 느립니다. 첫 호출 시간 중 세션 쪽에만 장치 열기가 포함됩니다. 모델 읽기와 별도 CPU ONNX 기준값 계산은 비교 시간에서 제외합니다.

각 호출의 모든 출력을 기준값과 비교하며 절대·상대 허용 오차는 모두 0.001입니다. `saved_upload_bytes`는 이후 호출마다 절약한 호스트 전송량입니다. 고정 가중치가 없는 마스크 사례에서는 0일 수 있습니다. `released`는 캐시를 비운 후 살아 있는 할당과 예약된 버퍼가 모두 없어졌는지 나타냅니다. 마지막 단위 시험 명령은 모의 장치만 사용합니다.
