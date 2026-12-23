# ONNX 추론

프로젝트 최상위 폴더에서 실행합니다. 신뢰할 수 있는 ONNX 그래프를 [onnx2torch](https://github.com/ENOT-AutoDL/onnx2torch)로 PyTorch 모듈로 변환합니다. K200에 보낼 수 없는 PyTorch 연산은 CPU에서 실행합니다. ONNX 변환기가 지원하지 않는 연산이나 opset을 만나면 오류를 반환합니다. 이 경우 `--device cpu`로 바꾸어도 변환 문제는 그대로입니다.

## 예제 실행

가상 환경에는 필요한 패키지가 설치되어 있습니다. 새 환경에서는 PyTorch 2.10.0+cpu와 NumPy를 먼저 설치하고 다음 명령으로 추가 패키지를 설치합니다.

```bash
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r onnx_backend/requirements.txt
```

아래 예제는 고정 시드로 Gemm과 Relu를 연결한 그래프와 입력 텐서를 만듭니다. 새 폴더를 사용하세요.

```bash
.venv/bin/python -m onnx_backend.example demo-onnx
.venv/bin/python -m onnx_backend --model demo-onnx/model.onnx --inspect
OPENBLAS_NUM_THREADS=1 ./run -- python -m onnx_backend \
  --model demo-onnx/model.onnx --inputs demo-onnx/in.npz \
  --output demo-onnx/out.npz --repeat 3 --verify
```

## 다른 모델 사용

1. `--inspect`로 모델이 요구하는 입력 이름, 자료형, 차원을 확인합니다. 동적 차원에 같은 이름을 지정했다면 실제 크기도 같아야 합니다.
2. 모델이 요구하는 전처리를 수행하고 `np.savez("in.npz", **{"input_name": array})`로 저장합니다. 이름과 자료형은 정확히 맞춰야 합니다. 고정 가중치는 입력에서 제외합니다.
3. 위 명령에서 모델과 입력 경로를 변경하고 새 출력 파일명을 지정합니다. `np.load("out.npz", allow_pickle=False)`에서 모델의 출력 이름으로 결과 배열을 읽습니다.
4. 작은 그래프에서는 `--verify`로 ONNX ReferenceEvaluator 결과를 비교할 수 있습니다. 부동소수점의 기본 허용 오차는 `--atol 0.001 --rtol 0.001`입니다. 정수 결과는 일치해야 합니다. 참조 실행에 추가 시간과 메모리가 필요합니다. 오차가 허용치를 넘으면 출력 파일을 저장하지 않습니다.

기본값은 `--device k200`입니다. K200 연산이 한 번도 실행되지 않으면 오류로 종료합니다. 작은 연산도 가속 대상으로 시험하려면 `--min-macs 0`을 사용하세요. CPU 단독 실행은 `./run -- python`을 `.venv/bin/python`으로 바꾸고 `--device cpu`를 추가합니다. `--repeat`는 변환된 모듈과 캐시를 유지하면서 같은 입력으로 추론을 반복합니다. `inference_s`는 각 순전파 시간입니다. 모델 변환, 참조 검증, 파일 입출력은 제외합니다.

숫자와 불리언 텐서만 지원합니다. 문자열, 시퀀스, 사전, 사용자 정의 실행 연산에는 별도 변환이 필요합니다. 현재 경로는 ONNX Runtime에서 제공하는 실행 공급자가 아닙니다. CPU 단위 테스트는 `.venv/bin/python -m unittest -v onnx_backend.test_onnx`로 실행합니다.

## K200 상주형 ONNX 경로

입력을 매번 바꾸면서 준비된 가중치와 패킹을 유지하려면 [K200 Python InferenceSession](SESSION.md)을 사용합니다. `session.run(output_names, input_feed)`로 토큰, 마스크, 이미지 등을 교체할 수 있습니다.

`onnx_backend.resident`는 FP32 가중치와 입력을 장치에 한 번 올리고 그래프 노드를 직접 실행합니다. 반복 추론 중 호스트 전송이 발생하거나 장치 커널을 실행하지 않으면 실패합니다. 마지막 출력만 NPZ로 저장하며 CPU 대체 경로는 없습니다. `--verify`를 명시한 경우에만 장치 실행을 끝낸 뒤 ONNX ReferenceEvaluator로 별도로 대조합니다.

```bash
.venv/bin/python -m onnx_backend.example demo-solo
.venv/bin/python -m onnx_backend.resident --model demo-solo/model.onnx --inspect
OPENBLAS_NUM_THREADS=1 ./run -- python -m onnx_backend.resident \
  --model demo-solo/model.onnx --inputs demo-solo/in.npz \
  --output demo-solo/out.npz --repeat 3 --pack --verify
.venv/bin/python -m unittest -v onnx_backend.test_resident
```

### 상주형 모델 검토와 실행

`--inspect`는 모델의 입출력과 연산 목록을 검사합니다. `--inputs`도 주면 입력의 이름·자료형·크기, 기호 차원의 일관성, 출력 크기와 지원하는 속성을 확인합니다. 카드에 접근하지 않고 `setup_ops`, `resident_ops`, `rewrites`를 출력합니다. 이 단계에서 실제 HBM 여유나 SDK 커널의 실행 성공까지 보장할 수는 없습니다.

```bash
.venv/bin/python -B -m onnx_backend.workloads decoder demo-decoder
.venv/bin/python -B -m onnx_backend.resident --inspect --pack \
    --model demo-decoder/model.onnx --inputs demo-decoder/in.npz
./k200ctl solo onnx --device 0 --pack --repeat 3 --verify \
    --model demo-decoder/model.onnx --inputs demo-decoder/in.npz --output demo-decoder/out.npz
```

- `--device 0`과 `--device 1`은 각각 한 PD를 선택합니다. `--pack`은 고정 행렬과 합성곱 가중치를 장치에서 한 번 INT16으로 준비합니다. 같은 가중치의 전치와 패킹은 공유합니다. 패킹을 꺼도 XDNN의 행렬곱·합성곱 내부 정밀도 때문에 FP32 기준값과 오차가 생길 수 있습니다.
- `--repeat N`은 **같은 입력과 같은 가중치**를 HBM에 유지한 채 N번 추론합니다. 최종 시행의 출력만 읽습니다. `setup_s`에는 장치 입력 전송과 가중치 준비, `inference_s`와 `median_inference_s`에는 연산 제출과 완료 동기화가 들어갑니다. 모델 읽기, 그래프 계획, 결과 복사와 별도 참조 검증은 추론 시간에 포함되지 않습니다. 여기에 기록한 시간은 고정 입력에서 측정한 값이며 새 파일을 열어 실행하는 전체 지연과 다릅니다.
- 호스트가 정수 차원과 축 정보로 블록의 모양을 결정합니다. 모델의 중간 FP32 값은 호스트로 읽지 않습니다. 매 시행마다 커널 1회 이상, 호스트 전송과 PD 간 복사 모두 0바이트가 요구됩니다. `--verify`를 켜면 모든 이름의 출력과 ONNX 기준값을 별도로 비교합니다.

### 합성곱과 배치 정규화 통합

`--fold-bn`을 켜면 2차원 `Conv` 바로 뒤의 추론용 `BatchNormalization`을 합성곱에 합칩니다. 두 노드의 매개변수가 모두 고정되어 있고 중간값을 다른 연산이나 그래프 출력이 사용하지 않는 경우에 적용됩니다. 그룹 합성곱, 편향이 없는 합성곱에도 적용할 수 있습니다. 조건을 만족하지 않는 구간은 기존 장치 연산을 사용합니다.

장치에서 처음에 한 번 합성곱의 출력 채널별로 가중치와 편향을 조정합니다. 같은 가중치와 계수를 쓰는 층은 조정한 가중치를 공유합니다. `--pack`을 켜면 조정한 가중치를 패킹합니다. `--inspect --inputs` 또는 실행 결과의 `rewrites.conv_batchnorm`으로 적용 횟수를 확인합니다. 생략되면 통합한 구간이 없습니다.

이 옵션의 기본값은 꺼져 있습니다. 반올림과 INT16 양자화 오차가 달라지고, 편향과 평균의 차가 매우 크면 FP32 중간값이 넘칠 수 있습니다. 새 모델에 적용할 때는 대표 입력과 `--verify`로 원소별 오차를 확인하고 범위를 벗어나면 이 옵션을 끕니다.

```sh
taskset -c 3 ./run -- python -B -m onnx_backend.bench_bn --pd 0 --repeat 31
taskset -c 3 ./run -- python -B -m onnx_backend.bench_bn --pd 1 --repeat 31 --raw
```

아래 수치는 같은 조건에서 통합을 끄고, 켜고, 켜고, 끄는 순서로 측정했습니다. 각 시행에서 첫 호출을 제외한 30회의 중앙값을 구하고 같은 설정 두 시행의 중앙값을 표시했습니다. 입력과 가중치는 HBM에 있고 최초 준비 시간은 제외했습니다.

| 모델 | PD0 패킹 전 → 후 | PD1 비패킹 전 → 후 |
|---|---:|---:|
| 합성곱·정규화·풀링을 포함한 vision | 177.9 → 144.9 µs | 183.2 → 144.8 µs |
| 32채널 48×48 합성곱과 정규화 | 142.2 → 76.4 µs | 145.0 → 77.0 µs |
| 32채널 32×32 그룹 합성곱과 정규화 | 80.4 → 49.2 µs | 81.3 → 50.2 µs |

두 PD에서 모든 원소가 `atol=rtol=0.001` 조건을 충족했고 최대 절대오차는 0.000326 미만이었습니다.

### FP16 모델을 FP32로 실행

상주형 경로의 `--promote`는 FP16으로 저장한 모델을 기존 FP32 연산으로 실행합니다. 먼저 원본 그래프의 ONNX 자료형과 차원을 검사합니다. 그 뒤 호스트에서 FP16 가중치, `Constant`와 `ConstantOfShape`의 FP16 값, FP16 텐서 선언과 실제 입력을 FP32로 한 번 변환합니다. 원본 파일은 유지하며 그래프 계산은 위와 같은 K200 경로를 사용합니다.

다음 명령은 고정 시드로 만든 작은 이미지 모델과 디코더를 새 폴더에 저장하고 카드 없이 검사합니다. 예제 이름에는 `encoder`, `boolean`, `cached`, `broadcast`도 쓸 수 있습니다.

```bash
for case_name in vision decoder; do
    folder="demo-fp16-$case_name"
    .venv/bin/python -B -m onnx_backend.fp16_examples "$case_name" "$folder" || break
    .venv/bin/python -B -m onnx_backend.resident --inspect --promote --pack \
        --model "$folder/model.onnx" --inputs "$folder/in.npz" || break
done
OMP_NUM_THREADS=1 .venv/bin/python -B -m unittest -v onnx_backend.test_operators.Promotion
```

실기에서는 위에서 만든 입력과 새 출력 경로를 지정합니다.

```bash
for case_name in vision decoder; do
    folder="demo-fp16-$case_name"
    ./run --timeout 90 -- python -B -m onnx_backend.resident --promote \
        --model "$folder/model.onnx" --inputs "$folder/in.npz" --output "$folder/pd0.npz" \
        --device 0 --pack --repeat 3 --verify || break
done
```

- NPZ의 이름·차원·자료형은 **각 원본 입력 선언**과 일치해야 합니다. FP16은 FP16으로, 기존 FP32는 FP32로 제공합니다. 토큰 ID와 축의 INT32·INT64, 불리언 마스크는 유지합니다. 호환되는 분기만 혼용할 수 있습니다. 예를 들어 `Cast(to=FLOAT)`로 올린 FP16을 FP32에 더할 수 있지만 서로 다른 자료형을 직접 더하는 잘못된 원본은 거절합니다.
- `--inspect`의 `inputs`는 원본 NPZ에 필요한 입력, `outputs`는 저장할 FP32 결과입니다. `promotion`에서 원본과 실제 실행 시의 입출력, 변환한 입력 이름과 가중치·상수 개수를 확인할 수 있습니다. 명시적인 `Cast(to=FLOAT16)`은 반올림 의미를 지키기 위해 거절합니다. 실수에서 정수로 바꾸거나 INT64를 INT32로 줄이는 `Cast`도 거절합니다. 아래 연산별 제한이 계속 적용됩니다.
- **결과와 검증 기준은 모두 FP32입니다.** 중간값을 연산마다 FP16으로 반올림하지 않으므로 원래 FP16 실행과 결과가 달라질 수 있습니다. `--verify`는 K200 실행 후 승격한 그래프와 입력을 ONNX ReferenceEvaluator로 따로 계산합니다. 모든 출력의 모양과 자료형이 같고 유한한 각 값의 절대 오차가 기본적으로 `0.001 + 0.001 × abs(참조값)` 이하여야 합니다. 같은 부호의 무한대는 허용하며 NaN은 실패합니다. `--pack`과 장치 내부 정밀도에 따른 오차가 있을 수 있습니다.
- 승격을 켜면 `--inspect`만 사용해도 외부 가중치를 읽습니다. FP16 데이터의 FP32 저장 공간은 두 배이며 변환 중 호스트에 원본과 사본이 함께 필요합니다. 변환된 모델은 ONNX 메모리 내 protobuf 크기 한도인 약 2 GiB, 단일 FP32 텐서는 1 GiB 한도를 지켜야 합니다.

[실기 입력 예제](fp16_examples.py) 6종을 칩마다 3회씩 실행했습니다. PD0에서는 패킹을 켜고 PD1에서는 껐습니다. vision에만 `--fold-bn`을 추가했습니다. 전체 결과의 `extra_graphs`에서 이름이 `day-promote-`로 시작하는 12개 시행의 최대 절대오차는 0.000222 미만입니다. 기준은 승격한 FP32 그래프입니다.

### 지원 범위

기본 ONNX 도메인의 opset 13~24 중 해당 버전에서 정의된 연산을 처리합니다. 입력과 출력은 FP32가 기본입니다. `--promote`를 생략하면 FP16 입력·상수는 명시적인 `Cast`로 FP32로 바꿔야 합니다. 장치에 올릴 단일 FP32 텐서는 비어 있지 않아야 하며 최대 1 GiB입니다. 전체 모델, 활성값과 작업 공간이 선택한 한 PD의 예산에 들어야 합니다.

| 용도 | 연산과 조건 |
|---|---|
| 행렬·원소 연산 | `Gemm`, `MatMul`, `Einsum`, `Add`, `Sub`, `Mul`, `Div`, `Sum`, `Mean`, `Neg`, `Abs`, `Reciprocal`, `Pow`의 FP32 스칼라 상수 지수 2·0.5·−0.5·−1, `Sqrt`, `Exp`, `Log`, `Sin`, `Cos`, `Erf`. 벡터 내적과 다차원 배치 브로드캐스트를 지원합니다. |
| 활성화 | `Relu`, `LeakyRelu`, `PRelu`, `Elu`, `Softplus`, `Softsign`, `Mish`, `Sigmoid`, `Tanh`, `Gelu`, `Swish`, `HardSigmoid`, `HardSwish`, `Clip`의 상수 경곗값, 임의 한 축의 `Softmax`와 `LogSoftmax`. `Softmax`에서 -∞로 전부 가린 행은 0을 반환합니다. |
| 구조 | `Constant`, `Cast`, `Identity`, `Transpose`, `Flatten`, `Reshape`, `Squeeze`, `Unsqueeze`, `Shape`, `Size`, `Expand`, `Tile`, `Concat`, `Split`, `Slice`와 `Pad`. FP32 데이터는 음수 간격으로 뒤집거나 간격을 두고 잘라도 됩니다. 정수 뷰는 간격 1을 요구합니다. 패딩은 상수·반사·가장자리·순환 모드로 처리합니다. `ConstantOfShape`은 FP32 채우기 또는 작은 정수 차원 수식에 적용합니다. `Equal`과 `Where`는 차원 계산에서만 허용합니다. 정수 차원 수식에는 INT32·INT64 스칼라와 길이 64 이하인 벡터를 씁니다. |
| 축소·정규화 | `ReduceMean`, `ReduceSum`, `ReduceMax`, `ReduceMin`, `ReduceSumSquare`, `ReduceL1`, `ReduceL2`, `ReduceLogSum`, `ReduceLogSumExp`, `LayerNormalization`, `RMSNormalization`, `InstanceNormalization`, 추론용 `BatchNormalization`, opset 21 이상의 `GroupNormalization`. |
| 이미지·영상·음성 | 1D·2D·3D `Conv`, `ConvTranspose`, `MaxPool`, `AveragePool`과 `GlobalAveragePool`, `GlobalMaxPool`. 그룹과 깊이별 합성곱을 지원합니다. 풀링은 팽창 1만 가능하며 인덱스 출력은 생략해야 합니다. 평균 풀링에서 패딩을 제외하면 비대칭·불완전한 창의 유효 원소 수로 보정합니다. 보정 표는 축마다 최대 1,048,576개입니다. |
| 해상도 변경 | `Resize`는 NCW·NCHW·NCDHW의 공간 축에 최근접·선형 보간을 적용합니다. FP32 상수 배율 또는 INT64 출력 크기를 지정합니다. `DepthToSpace`의 DCR·CRD와 `SpaceToDepth`는 NCHW를 사용합니다. |
| 언어 모델 | `Gather`는 정수 차원 조회와 FP32 텐서의 임의 한 축 조회를 처리합니다. FP32 조회에 쓰는 고정 인덱스는 음수도 가능합니다. 실행 중 입력하는 토큰·위치 ID는 음이 아닌 정수이며 최대 1,048,576개입니다. 순서를 바꾸지 않는 ID 모양 변경도 허용합니다. opset 23부터 `RotaryEmbedding`과 `Attention`을 지원합니다. |

`Attention`은 3D·4D Q/K/V, MHA·MQA·GQA, 인과 마스크와 선택적 과거·현재 KV 쌍을 지원합니다. GQA는 여러 쿼리 헤드를 행렬의 행으로 묶어 키와 값을 복제하지 않습니다. FP32 가산형 마스크나 직접 전달한 불리언 마스크를 쓸 수 있으며 참인 위치가 허용됩니다. 훈련 모드, 임의 정수 데이터 계산, 사용자 정의 함수, 희소 가중치와 제어 흐름은 지원하지 않습니다.

### 외부 KV 캐시가 있는 Attention

opset 24에서 이미 키와 값을 보관하는 모델은 `Attention`의 일곱 번째 입력 `nonpad_kv_seqlen`으로 배치별 유효 길이를 전달할 수 있습니다. 예를 들어 `["q", "k", "v", "", "", "", "lengths"]`에서 `lengths`는 배치 크기와 같은 길이의 INT64 벡터입니다. 각 값은 0부터 캐시 폭까지 허용하며 배치는 최대 64개입니다. 이때 `past_key`·`past_value` 입력과 `present_key`·`present_value` 출력은 비워 둡니다.

- 호스트는 길이 벡터를 정수 차원 정보로 사용합니다. K200은 K/V의 유효 범위를 자르고 마스크 생성, 두 행렬곱과 소프트맥스를 처리합니다. 인과 마스크는 쿼리 길이 `L`, 유효 키 수 `n`일 때 0부터 센 쿼리 `i`에 대해 키 `j ≤ i + n − L`을 허용합니다. 볼 수 있는 키가 하나도 없으면 해당 출력 행과 소프트맥스 확률이 모두 0입니다.
- opset 23에서는 마스크의 마지막 축이 과거 키를 포함한 전체 키 길이와 같아야 합니다. opset 24에서는 짧은 마스크도 받습니다. 길이 벡터가 있으면 마스크가 배치의 최장 유효 구간까지는 포함해야 합니다. 부족한 뒤쪽 열은 가려집니다.
- 기본 출력 `Y`만 요청하면 배치에서 가장 긴 유효 길이까지만 계산합니다. 모든 길이가 0이면 빈 텐서 생성을 피하기 위해 가려진 한 열을 사용합니다. `rewrites.attention_skipped_scores`는 생략한 점수 원소 수입니다. 노드의 네 번째 출력 이름을 지정하면 전체 점수 폭을 유지합니다. [세션](SESSION.md)은 길이 값까지 일치할 때 계획을 재사용합니다.

다음 명령은 고정 시드로 생성한 단일 연산 그래프 7개를 각 PD에서 독립적으로 9회씩 실행합니다. 각 그래프의 마지막 출력과 ONNX 참조 계산을 별도로 대조합니다.

```bash
OMP_NUM_THREADS=1 .venv/bin/python -B -m unittest onnx_backend.test_external
taskset -c 3 ./run --timeout 240 -- python -B -m onnx_backend.bench_external --device 0 --repeat 9
taskset -c 3 ./run --timeout 240 -- python -B -m onnx_backend.bench_external --device 1 --repeat 9
```

| 칩별 추론 시간 중앙값 | 전체 512열 | 유효 구간 128열 | 속도비 |
| --- | ---: | ---: | ---: |
| PD0 | 0.77550 ms | 0.27253 ms | 2.85배 |
| PD1 | 0.77568 ms | 0.26982 ms | 2.87배 |

표는 GQA 한 노드에서 쿼리 헤드 8개, KV 헤드 2개, 쿼리 32개, 배치별 유효 길이 96과 128을 사용한 결과입니다. 전체 폭을 유지하는 비교군에만 네 번째 출력 이름을 지정하고 양쪽 모두 `Y`만 읽었습니다. 초기 입력 전송량은 각 1,179,648바이트로 같고 점수 원소는 262,144개에서 65,536개로 줄었습니다. 7개 그래프 모두 추론 중 호스트·PD 간 전송은 0바이트였으며, 칩마다 비교한 출력 68,896개에서 최대 절대 오차는 0.000047 미만이었습니다. 이 시험에는 설치된 LLM의 모델 로딩이나 토큰 생성이 포함되지 않습니다.

### 디퓨전 모델의 연산과 메모리

- `MatMul → Softmax → MatMul` 중 마지막 축에 Softmax를 적용하고 중간 결과를 다른 노드에서 사용하지 않는 패턴을 찾습니다. 각 행렬곱은 `bhqd,bhkd->bhqk`와 `bhqk,bhkv->bhqv`처럼 배치 축과 출력 축 순서가 같은 `Einsum`으로 나타낼 수도 있습니다. 첫 행렬곱 뒤에 `Mul`이나 `Div`로 배율을 조정하고 `Add`로 마스크를 더할 수도 있습니다. 쿼리별 배율과 마스크는 쿼리와 함께 나눕니다. 점수 버퍼 하나가 약 32 MiB가 되도록 쿼리 방향으로 나눕니다. 한 행이 이보다 크면 적어도 한 행씩 처리합니다. 블록은 최대 1,024개입니다. 실제 임시 메모리에는 Softmax 버퍼와 결과 등도 들어갑니다.
- 직접 지정한 `Attention`도 같은 방식으로 나눕니다. 네 번째 출력으로 내부 점수나 확률 행렬을 요청하면 전체를 보관합니다. `rewrites.attention_tiles`가 생성된 블록 수입니다. 예를 들어 배치 1, 헤드 8, 길이 16,384의 정사각형 점수 행렬은 FP32 8 GiB입니다. 오프라인 계획 검사는 이 경우 32 MiB 블록 256개를 확인합니다. 이는 메모리 계획 검증이며 해당 길이의 실기 속도 측정과는 별개입니다.
- PyTorch가 GroupNorm을 `Reshape → InstanceNormalization → Reshape → Mul → Add`로 내보낸 경우, 내부 배율이 모두 1이고 편향이 모두 0이며 바깥 배율·편향이 채널별 고정값이면 장치 GroupNorm 한 번으로 처리합니다. 정해진 헤드 폭의 스케일 계산은 준비할 때 장치에서 한 번 실행합니다.
- `Resize`는 `half_pixel`, `pytorch_half_pixel`, `half_pixel_symmetric`, `asymmetric`, `align_corners` 좌표계를 처리합니다. 크기에서 계산한 조회 인덱스와 보간 계수를 준비한 다음 장치에서 픽셀을 읽고 보간합니다. 최근접 2배 확대는 좌표가 정확히 대응할 때 장치 내 복제 연산을 사용합니다. 안티앨리어싱, 영역 자르기, 종횡비 정책, 3차 보간은 지원하지 않습니다.
- `ConvTranspose`는 입력 사이에 0을 채우고 커널을 뒤집은 뒤 일반 합성곱을 수행합니다. 고정 커널의 축 교환과 뒤집기는 장치에서 한 번 준비합니다. 중간에 확대한 데이터도 1 GiB 한도를 지켜야 합니다.
- `Range`와 `Less`는 동적 CLIP 인과 마스크를 만들 때만 지원합니다. 위치 0부터 길이 직전까지의 정수에서 열 번호가 행 번호 + 1보다 작은 위치를 허용하고 나머지는 고정 음수로 채우는 `Where` 패턴을 장치에서 직접 생성합니다. 위치 상수 표에서는 연속 범위를 잘라 `Gather`에 사용할 수 있습니다.

### 행렬곱과 영상·음성 처리

- `MatMul`에서 오른쪽 행렬을 공유하는 연속된 마지막 배치 축들을 왼쪽 행렬의 행으로 묶습니다. 예를 들어 쿼리가 `[2,8,16,64]`, K와 V가 각각 `[2,1,128,64]`인 MQA에서는 배치마다 쿼리 128행이 같은 K와 V를 읽습니다. 명시적인 `Expand` 없이도 브로드캐스트할 수 있습니다. `rewrites.shared_bmm_rhs`가 이 방식으로 처리한 행렬곱 수입니다.
- `Einsum`은 최대 16개 입력의 축 이름, 같은 길이의 말줄임표, 대각선 조회와 암시적 출력 순서를 처리합니다. 크기가 1인 공유 축은 필요할 때만 확장합니다. `btd,hdf->bthf`처럼 가중치가 고정된 투영은 준비 단계에서 축을 바꾸고 `--pack`으로 패킹할 수 있습니다. 입력이 셋 이상이면 중간 결과가 작은 쌍부터 처리합니다. 각 텐서의 1 GiB 제한은 중간 결과에도 적용합니다.
- NCDHW 합성곱은 시간축의 창을 장치에서 모아 2D 합성곱의 채널로 묶습니다. 시간 방향의 패치가 겹치지 않고 입력에 딱 맞으면 프레임 조회를 건너뜁니다. 겹치는 창은 FP32 기준 약 128 MiB씩 최대 1,024개 묶음으로 처리합니다. 한 창이 128 MiB보다 크면 한 번에 한 창을 사용합니다. 3D 풀링은 공간축과 시간축을 차례로 처리합니다.
- `Pad`의 `reflect`는 해당 축을 자른 뒤 남은 길이보다 각 패딩 폭이 작아야 합니다. `wrap`은 opset 19 이상에서 지원합니다. 비상수 패딩, 간격이 1이 아닌 `Slice`, 대각선과 시간축 조회에는 한 번에 최대 1,048,576개 인덱스를 사용합니다. 호스트는 차원과 정수 제어값으로 인덱스 표를 준비하며 실제 데이터 조회와 계산은 K200에서 수행합니다.

[소형 검사](bench_extensions.py)는 같은 입력의 명시적 K/V 복제, 공유 MQA, `Einsum` MQA를 서로 대조합니다. 가중치 투영, 영상 합성곱·패치·역합성곱·풀링, 음성 구간 처리와 활성화도 포함합니다. `--repeat` 동안 입력과 준비된 가중치를 재사용합니다. 추론이 끝난 뒤에만 ONNX 기준 구현을 별도로 실행하며 모든 출력에 절대·상대 허용 오차 0.001을 적용합니다. 장치에 접근하지 않고 소형 그래프 10개를 생성하려면 `--save`에 새 디렉터리를 지정합니다. 각 사례의 `model.onnx`와 `in.npz`는 상주형 CLI에서 그대로 사용할 수 있습니다.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -B -m unittest onnx_backend.test_extensions
.venv/bin/python -B -m onnx_backend.bench_extensions --save demo-extensions
.venv/bin/python -B -m onnx_backend.resident --inspect --pack \
  --model demo-extensions/shared_mqa/model.onnx --inputs demo-extensions/shared_mqa/in.npz
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 3 ./run --timeout 180 -- python -B -m onnx_backend.bench_extensions --device 0 --repeat 7
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 3 ./run --timeout 180 -- python -B -m onnx_backend.bench_extensions --device 1 --repeat 7
```

PD0 기록과 PD1 기록에서 각각 10개 그래프를 패킹을 켜고 7회씩 실행했습니다. 아래는 준비와 출력 복사를 제외한 추론 시간 중앙값입니다. 두 PD 모두 마지막 시행의 출력 65,024개를 ONNX 기준값과 비교했으며 최대 절대 오차는 0.000072 미만이었습니다. 각 그래프의 반복 추론 중 호스트 전송과 PD 간 복사는 0바이트였습니다.

| 그래프 | PD0 (ms) | PD1 (ms) | 1회당 장치 호출 |
|---|---:|---:|---:|
| MQA, 명시적 K/V 확장 | 0.180381 | 0.194023 | 12 |
| MQA, K/V 공유 | 0.161450 | 0.160568 | 10 |
| MQA, `Einsum` | 0.164923 | 0.160759 | 10 |
| `Einsum` 투영 | 0.028854 | 0.029701 | 1 |
| 3D 합성곱 | 0.112359 | 0.105159 | 7 |
| 영상 패치 투영 | 0.055427 | 0.057107 | 3 |
| 3D 역합성곱 | 0.133671 | 0.127160 | 8 |
| 3D 최대·평균 풀링 | 0.066556 | 0.059205 | 4 |
| 음성 구간 패딩·역순 추출·채널 조회 | 0.117066 | 0.107432 | 9 |
| 활성화·축소 조합 | 0.422683 | 0.406206 | 46 |

위 MQA 세 그래프는 각각 204,804바이트를 처음에 전송했습니다. `MatMul`의 K/V 공유로 명시적 확장 두 번을 생략해 추론 시간이 PD0에서 약 10.5%, PD1에서 약 17.2% 줄었습니다. 이 결과는 쿼리 길이 16, 키 길이 128인 단일 어텐션 구간에 해당합니다. 전체 27B 모델의 토큰 생성 속도나 영상 생성 시간을 측정하려면 해당 모델을 따로 실행해야 합니다.

### 실기와 재현

```bash
OMP_NUM_THREADS=1 .venv/bin/python -B -m unittest onnx_backend.test_resident onnx_backend.test_operators
taskset -c 3 ./run --timeout 240 -- python -B -m onnx_backend.workloads --check
taskset -c 3 ./run --timeout 240 -- python -B -m onnx_backend.workloads --check --device 1 --no-pack
taskset -c 3 ./run --timeout 240 -- python -B -m onnx_backend.exports --check
taskset -c 3 ./run --timeout 240 -- python -B -m onnx_backend.exports --check --device 1
```

PD0 패킹과 PD1 비패킹에서 각각 인코더, 디코더, 과거 KV와 두 가지 마스크, 시각 모델, 수학 연산, 브로드캐스트 등 7종을 3회씩 대조했습니다. 입력을 준비한 뒤 추론 중 전송량은 모두 0바이트였습니다. 최대 절대 오차는 0.000248 미만이었습니다.

PyTorch에서 변환한 모형의 PD0 기록과 PD1 기록은 고정 시드로 초기화한 모델을 PyTorch 원본과 비교합니다. Transformer 입력은 2×13×128, 영상 모델은 1×3×64×64입니다. 가중치를 별도로 다운로드하지 않으며 분류 정확도나 학습된 모델의 품질은 측정하지 않습니다.

| 변환 모델 | ONNX 노드 | PD0 추론 3회 중앙값 | PD0 최대 절대 오차 |
|---|---:|---:|---:|
| Transformer | 48 | 0.685 ms | 4.94e-5 |
| ResNet18 | 65 | 2.228 ms | 2.59e-4 |
| MobileNetV3 Small | 159 | 4.919 ms | 1.92e-13 |
| ShuffleNetV2 x0.5 | 426 | 4.333 ms | 2.33e-9 |
| SqueezeNet 1.1 | 83 | 2.887 ms | 6.74e-5 |

MobileNet과 ShuffleNet의 초기화된 출력값이 작아 절대 오차도 작습니다. 상대 L2 오차는 각각 약 0.000165와 5.02e-8로 기록됐습니다.

### 이미지·영상 구성요소 대조

[미디어 의존성](../media/requirements.txt)도 설치된 환경에서 아래 검사를 실행합니다. 사전 학습 가중치를 가져오지 않습니다. `--save`는 새 폴더에 모델마다 `model.onnx`, `in.npz`, `reference.npz`를 만듭니다. 예를 들어 생성된 `unet` 폴더를 위 상주형 CLI에 그대로 지정할 수 있습니다.

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -B -m unittest \
  onnx_backend.test_diffusion onnx_backend.test_resident onnx_backend.test_operators
HF_HUB_OFFLINE=1 .venv/bin/python -B -m onnx_backend.diffusion --save demo-diffusion
HF_HUB_OFFLINE=1 ./run --timeout 300 -- python -B -m onnx_backend.diffusion --check
HF_HUB_OFFLINE=1 ./run --timeout 300 -- python -B -m onnx_backend.diffusion --check --device 1 --no-pack
HF_HUB_OFFLINE=1 ./run --timeout 300 -- python -B -m onnx_backend.diffusion --check extras
```

`--check`는 PyTorch 원본을 별도로 한 번 실행하고 K200의 마지막 출력과 비교합니다. 절대 허용 오차 0.003, 상대 허용 오차 0.002의 원소별 비교와 상대 L2 오차 0.002 이하를 모두 요구합니다. 인수 없이 실행하면 아래 기본 6건을 검사합니다.

| 이름 | 시험 구성 |
|---|---|
| `vae_decoder` | AutoencoderKL의 4채널 8×8 잠재값을 3채널 16×16으로 복원 |
| `unet` | 텍스트 조건과 시간 입력을 받는 UNet2DConditionModel |
| `motion` | MotionAdapter와 UNetMotionModel로 2프레임의 시간축·공간축 어텐션 처리 |
| `text` | 9개 토큰 두 묶음에서 CLIPTextModel의 마지막 은닉 상태 계산 |
| `resample` | 최근접 2배 확대 후 23×31 크기로 양선형 보간 |
| `tiled` | 4개 헤드와 길이 2,048의 어텐션을 쿼리 블록 2개로 계산 |

`extras`는 다음 4건입니다. 각 이름을 직접 지정하면 한 건만 실행합니다.

| 이름 | 시험 구성 |
|---|---|
| `upsampler` | 전치 합성곱, SiLU, 픽셀 셔플과 합성곱을 연결한 4배 확대 |
| `text_dynamic` | 동적 CLIP의 배치와 문장 길이를 내보낼 때의 2×9에서 실행 시 3×6으로 변경 |
| `vae_dynamic` | 잠재값을 1×4×8×8에서 2×4×6×10으로 변경 |
| `unet_dynamic` | 잠재값을 2×4×8×8에서 1×4×10×12로, 텍스트 길이를 9에서 13으로 변경 |

각 모델은 고정 시드로 초기화한 소형 모형입니다. 이 검사는 개별 네트워크의 그래프 호환성과 수치 정확도를 평가합니다. 학습된 가중치로 텍스트에서 이미지나 영상을 만드는 전체 실행 절차는 [상주형 미디어 실행기](../resident_media/README.md)에 있습니다.

### 미디어 구성요소의 실기 기록

PD0 기본, PD0 추가, PD1 기본, PD1 추가에서 10종 모두 두 가지 설정으로 각각 3회 실행했습니다. 모든 시행의 입력 준비 이후 추론 구간에서 호스트 송수신 및 PD 간 복사는 0바이트였습니다. 장치별 시간은 같은 입력에 대한 3회의 중앙값이고, 오차는 두 설정에서 큰 쪽을 표기했습니다.

| 시험 | PD0 패킹 ms | PD1 비패킹 ms | 최대 절대 오차 | 상대 L2 오차 |
|---|---:|---:|---:|---:|
| vae_decoder | 1.695 | 1.749 | 0.000325 | 0.000236 |
| unet | 5.403 | 5.544 | 0.000214 | 0.000190 |
| motion | 11.071 | 11.509 | 0.000217 | 0.000228 |
| text | 0.886 | 0.850 | 0.000494 | 0.000119 |
| resample | 0.207 | 0.212 | 5.25e-6 | 6.09e-7 |
| tiled | 36.939 | 36.594 | 0.000158 | 0.000759 |
| upsampler | 0.228 | 0.228 | 6.65e-5 | 0.000336 |
| text_dynamic | 0.819 | 0.828 | 0.000420 | 0.000102 |
| vae_dynamic | 1.982 | 2.098 | 0.000390 | 0.000274 |
| unet_dynamic | 6.591 | 6.858 | 0.000333 | 0.000207 |

동적 그래프는 표에 명시한 입력 조건으로 검사했습니다. PyTorch 내보내기에서 일부 조건 분기가 추적 시점에 고정될 수 있어 새로운 모양은 같은 원본 모델과 별도로 대조하는 편이 좋습니다.
