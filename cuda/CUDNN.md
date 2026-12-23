# K200용 cuDNN C 추론 API

[C11 예제](example_dnn.c)는 16채널 입력에 1×1 합성곱으로 32개 출력을 만든 뒤 채널 편향과 ReLU를 적용한다. [공개 헤더](include/cudnn.h)로 호스트 소스를 다시 컴파일하고 `libk200_cuda.so`에 링크한다. 시스템 CUDA·cuDNN 설치나 교체는 필요 없다. NVIDIA 바이너리 ABI, cuDNN 프런트엔드 그래프, 임의 커널, 학습과 필터·편향 기울기 계산은 지원하지 않는다. 이미지 디코더의 전치 합성곱에는 `cudnnConvolutionBackwardData`를 쓸 수 있다.

## 빌드 및 실행

프로젝트 최상위에서 카드 없이 모의 장치를 시험한다. C11 호출, C++ 수치 비교, 기존 CUDA 테스트도 포함한다.

```sh
make -C cuda check
make -C cuda sanitize
./cuda/build/test_cpu_dnn --pd 1 --bench
./cuda/build/test_cpu_decoder
```

실제 카드용 빌드와 실행은 로컬 K200 SDK를 사용한다. `./run`은 카드 상태를 감시한다. 아래 실행 명령은 차례로 수행한다.

```sh
./build
make -C cuda all
taskset -c 3 ./run --timeout 90 -- cuda/build/example_cuda_dnn
taskset -c 3 ./run --timeout 180 -- cuda/build/test_cuda_dnn --pd 0 --diagnose --bench
taskset -c 3 ./run --timeout 180 -- cuda/build/test_cuda_dnn --pd 1 --diagnose --bench
taskset -c 3 ./run --timeout 180 -- cuda/build/test_cuda_ops --pd 0
taskset -c 3 ./run --timeout 180 -- cuda/build/test_cuda_ops --pd 1
taskset -c 3 ./run --timeout 180 -- cuda/build/test_cuda_decoder
taskset -c 3 ./run --timeout 180 -- cuda/build/test_cuda_decoder --boundary
```

기존 `k200/_resident.so` 빌드가 있는 작업 공간에서는 `make -C cuda audit`으로 카드 접근 없이 심볼과 링크를 대조할 수 있다. 12월 22일 검사에서 CUDA 호스트 계층 전체의 공개 헤더와 공유 라이브러리에 C 함수 180개가 일치했다. 모의 실행부 분리 여부와 기존 상주 실행기에서도 참조하는 K200 SDK 심볼 39개를 확인했다. 이 정적 검사는 개별 입력 형상의 실기 검증과 별개다.

호스트 프로그램의 컴파일 예시는 다음과 같다.

```sh
source scripts/sdk-env.sh
cc -std=c11 -O2 -Icuda/include cuda/example_dnn.c -Lcuda/build -lk200_cuda -lm \
    -Wl,-rpath,"$PWD/cuda/build" -o cuda/build/my_inference
./run -- cuda/build/my_inference
```

## 실행과 데이터 이동

- `cudaMalloc`으로 얻은 영역은 256바이트 정렬 호스트 스테이징 버퍼다. `cudaMemcpy`로 입력과 필터를 채운다. 출력과 텐서 인자에는 해당 영역 안의 유효 범위만 받는다. 각 원소 크기에 맞춰 정렬된 내부 포인터도 허용한다. `alpha`, `beta`, `cudnnSetTensor`의 값은 호출자가 수명을 보장하는 호스트 FP32 변수의 주소로 전달한다.
- 실행은 동기식이다. 한 핸들은 PD 하나를 선택한다. `cudnnSetStream`에는 기본 스트림이나 로컬 CUDA 스트림을 지정한다. 모든 스트림이 전송 및 제출 잠금을 공유하므로 동시에 실행되지 않는다.
- 호스트는 포인터 범위와 유한값을 검사하고, NHWC와 NCHW 사이의 배치 변경 및 FP16·BF16과 FP32 사이의 저장형 변환을 담당한다. K200에서는 FP32 버퍼를 사용한다. 합성곱의 내부 곱은 KL1 XDNN의 INT16 경로를 쓴다. FP32 입출력에도 근사 오차가 생길 수 있다. 합성곱, 스칼라 곱, 합산, 편향, 활성화, 풀링, 소프트맥스, 정규화와 텐서 축소 계산은 [K200 실행부](dnn_device.cpp)에서 수행한다.
- 호출마다 필요한 입력을 HBM으로 옮기고 마지막 결과만 내려받는다. `cudnnConvolutionBiasActivationForward`는 한 번의 API 호출 안에서 여러 XDNN 연산을 실행하며 중간 결과를 HBM에 둔다. 서로 다른 API 호출 사이에는 스테이징 버퍼로 돌아온다. FP16·BF16 출력은 최종 저장할 때 반올림하므로 여러 호출로 나눈 경우와 값이 다를 수 있다.
- 각 텐서는 FP32 변환 후 최대 512 MiB다. 핸들이 입력 및 중간 버퍼를 용도별로 확보하고 더 큰 크기가 필요할 때 확장한다. 예약한 HBM은 `cudnnDestroy` 때 해제한다. 호출자 작업 공간이 0바이트여도 이 내부 버퍼와 SDK 메모리가 필요하다.

## 지원 범위

텐서 차원은 항상 `N,C,H,W`, 필터 차원은 `K,C/groups,KH,KW` 순서로 지정한다. `CUDNN_TENSOR_NCHW`는 NCHW·OIHW, `CUDNN_TENSOR_NHWC`는 NHWC·OHWI 연속 저장을 뜻한다. `SetTensor4dDescriptorEx`와 `SetTensorNdDescriptor`의 원소 간격은 둘 중 하나와 정확히 일치해야 한다. Nd 텐서와 필터는 4차원, Nd 합성곱과 풀링의 공간 차원은 2개를 지원한다. 임의 피치나 음수 간격은 받지 않는다.

| 호출 | 동작과 제약 |
|---|---|
| `cudnnConvolutionForward` | `y = alpha * conv(x,w) + beta * y`. 입력·필터는 동일한 FP32, FP16 또는 BF16. 출력은 입력과 동일한 형식 또는 FP32 |
| `cudnnConvolutionBackwardData` | `dx = alpha * conv_transpose(dy,w) + beta * dx`. 저장형 규칙은 합성곱과 같으며 원하는 출력 크기를 dx 서술자로 지정 |
| `cudnnConvolutionBiasActivationForward` | `y = act(alpha1 * conv(x,w) + alpha2 * z + bias)`. 편향은 `1,K,1,1`이며 출력형 또는 FP32. 잔차 z는 출력 크기·자료형과 같아야 하고 출력과 같은 버퍼도 가능. `alpha2=0`이면 z와 서술자 생략 가능 |
| `cudnnAddTensor` | `y = alpha * x + beta * y`. 입력 각 차원은 1 또는 출력과 같아야 하며, 입력형은 출력형 또는 FP32 |
| `cudnnOpTensor` | `C = op(alpha1 * A, alpha2 * B) + beta * C`. ADD와 MUL을 지원한다. A와 C의 모양은 같고, B의 각 차원은 1 또는 C와 같아야 한다 |
| `cudnnReduceTensor` | `C = alpha * reduce(A) + beta * C`. C에서 크기 1인 축을 줄인다. ADD·AVG·MIN·MAX·AMAX·NORM1·NORM2를 지원한다 |
| `cudnnTransformTensor` | 동일 논리 모양의 저장형·배치 변환과 alpha·beta 적용 |
| `cudnnScaleTensor`, `cudnnSetTensor` | 제자리 배율 적용, FP32 텐서 상수 채우기 |
| `cudnnActivationForward` | ReLU, 양의 상한을 둔 clipped ReLU, sigmoid, tanh, identity, ELU와 Swish. ELU의 음수 구간은 `coef * (exp(x) - 1)`, Swish는 `x * sigmoid(b * x)` |
| `cudnnPoolingForward` | 2D 최대와 패딩 포함·제외 평균. `CUDNN_POOLING_MAX_DETERMINISTIC`의 순전파는 MAX와 같은 값 반환. 각 창 크기와 간격은 1~65,535, 창 면적은 INT_MAX 이하, 패딩은 0부터 해당 창 크기의 절반 이하 |
| `cudnnSoftmaxForward` | FAST·ACCURATE 모두 같은 XDNN 연산. LOG는 최댓값을 먼저 빼는 로그 소프트맥스. INSTANCE는 각 배치 항목의 C×H×W 축, CHANNEL은 각 위치의 C 축. 채널 축 이동은 카드에서 처리 |
| `cudnnDeriveBNTensorDescriptor`, `cudnnBatchNormalizationForwardInference` | SPATIAL은 `1,C,1,1`, PER_ACTIVATION은 `1,C,H,W` 크기의 FP32 배율·편향·평균·분산 사용. 분산은 0 이상, epsilon은 `1e-5` 이상인 FP32 표현 범위. 기존 XDNN 사칙연산과 역제곱근을 조합 |

활성화·풀링·소프트맥스·배치 정규화는 입력과 출력 자료형이 같아야 하고 결과에 alpha·beta를 적용한다. `beta=0`이면 이전 출력을 읽지 않는다. 활성화·소프트맥스·배치 정규화·변환·덧셈은 모양·자료형·배치가 같은 입력과 출력에 동일한 포인터를 쓸 수 있다. 항등 함수를 제외한 활성화와 소프트맥스·배치 정규화가 제자리에서 실행되고 `beta`가 0이 아니면 입력을 HBM에 한 번만 올려 이전 출력으로도 사용한다. 연산에 참여하는 입력과 출력의 부분 중첩, 합성곱이나 풀링의 입력을 덮는 출력은 거절한다.

Swish의 `b`는 활성화 서술자를 설정할 때 1로 초기화한다. `cudnnSetActivationDescriptorSwishBeta`로 바꾸고 `cudnnGetActivationDescriptorSwishBeta`로 확인한다. Swish의 `b`와 ELU의 `coef`는 0 또는 FP32로 변환해도 양수인 유한값이어야 한다. ELU는 양수 입력에 지수 함수를 적용하지 않는다.

`CUDNN_SOFTMAX_LOG`는 각 축에서 `u = x - max(x)`를 구하고 `u - log(sum(exp(u)))`를 반환한다. 소프트맥스 확률이 0으로 반올림되는 범위에서도 로그값을 구할 수 있다. 원소 한 개짜리 축의 로그값은 0이다. 축소 결과가 32개 미만이면 그 벡터를 HBM에서 한 번의 브로드캐스트로 32~62개까지 반복하고 로그를 계산한 뒤 첫 묶음만 사용한다. 이는 기존 ONNX 실기 기록의 `activations`에서 확인한 로그 입력 크기 32개를 기준으로 정한 실행 방식이다. 중간 계산이 FP32 범위를 넘을 정도로 큰 입력 차이는 피한다.

### 원소별 연산과 축소

[NVIDIA의 cuDNN Ops C API](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-ops-library.html#cudnnoptensor)에 맞춰 기존 추론 소스가 쓰는 서술자 생성·설정·조회·파기와 실행 함수를 제공한다. [C11 호출 예](test_dnn_header.inc)의 `channel_gate`는 각 채널의 공간 평균을 구해 입력에 곱한다.

- 두 연산 모두 계산형은 FP32다. 저장형은 A와 C가 같거나 둘 중 하나가 FP32여야 하며, B는 A와 같은 자료형으로 지정한다. FP16과 BF16 간 직접 변환은 받지 않는다. 입력이 유한해야 하며, 절대값이 큰 원소의 합·곱·제곱은 FP32 범위를 넘을 수 있다.
- `cudnnOpTensor`에서 C가 A나 B와 같은 포인터이면 모양·배치·자료형도 같아야 한다. 이 경우 원본을 카드에 한 번만 올려 `beta` 항에도 쓴다. B가 브로드캐스트되는 축은 K200에서 확장한다. MIN·MAX·SQRT·NOT은 지원하지 않는다.
- `cudnnReduceTensor`의 C는 A와 겹치면 안 된다. 출력 축의 크기는 입력과 같거나 1이어야 한다. AMAX는 절댓값의 최댓값, NORM1은 절댓값의 합, NORM2는 제곱합의 제곱근이다. 곱 축소와 최댓값·최솟값의 위치 반환은 지원하지 않는다.
- 축소 서술자에는 `CUDNN_REDUCE_TENSOR_NO_INDICES`와 `CUDNN_32BIT_INDICES`를 쓴다. `cudnnGetReductionIndicesSize`와 `cudnnGetReductionWorkspaceSize`는 유효한 요청에 0바이트를 반환한다. 인덱스는 `NULL, 0`으로 지정한다. 작업 공간은 생략할 수 있다. 양수 크기를 지정하면 256바이트 정렬과 할당 범위 및 중첩을 검사한다.
- 연속된 축은 하나로 합쳐 네 축을 최대 두 번의 XDNN 축소로 처리한다. 절댓값, 제곱, 제곱근이나 배율·기존 출력 반영은 추가 연산이다. 중간값은 같은 PD의 HBM에 남고 한 호출당 최종 결과만 다운로드한다. 서로 다른 API 호출 사이에는 호스트의 스테이징을 거친다.

### 합성곱 선택

- `CUDNN_CROSS_CORRELATION`, 계산형 `CUDNN_DATA_FLOAT`를 사용한다. 입력·출력 채널 수는 그룹 수로 나누어떨어져야 한다. 각 축의 stride·dilation 범위는 1~63이고 대칭 패딩은 0~65,535이며 유효 커널 크기보다 작아야 한다. 축마다 값이 달라도 된다.
- 출력 크기는 `cudnnGetConvolution2dForwardOutputDim` 또는 Nd 버전으로 조회한다. `cudnnGetConvolutionForwardAlgorithm`과 `_v7`은 지원 형상에 한해 `CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM` 식별자 하나를 반환한다. 이는 로컬 XDNN 경로다. `_v7` 결과의 시간 0은 미측정을 의미하며 결정론은 보장하지 않는다. `DEFAULT_MATH`와 `TENSOR_OP_MATH_ALLOW_CONVERSION`은 동일한 경로로 연결된다.
- `cudnnGetConvolutionForwardWorkspaceSize`가 0을 반환하므로 `NULL, 0`으로 호출할 수 있다. 크기가 양수이면 스테이징 범위·256바이트 정렬·다른 인자와의 중첩을 검사한다.

### 디코더의 2D 전치 합성곱

[C11 예제](test_dnn_header.inc)의 `decode`는 `cudnnGetConvolutionBackwardDataAlgorithm_v7`으로 알고리즘을 조회하고 `cudnnConvolutionBackwardData`를 실행한다. `cudnnGetConvolutionBackwardDataAlgorithmMaxCount`는 1, 일반 조회와 `_v7`은 `CUDNN_CONVOLUTION_BWD_DATA_ALGO_0`을 반환한다. `cudnnGetConvolutionBackwardDataWorkspaceSize`는 0을 반환한다. 작업 공간 검사 기준은 순전파와 같다.

- 입력 dy는 `N,K,H,W`, 필터 w는 `K,C/groups,KH,KW`, 출력 dx는 `N,C,OH,OW`다. dx에 같은 서술자로 순전파 합성곱을 적용한 결과 크기가 dy와 같아야 한다. dx는 입력이나 필터와 겹칠 수 없다.
- 축별 기본 출력 길이는 `(입력 길이 - 1) * stride - 2 * pad + dilation * (커널 길이 - 1) + 1`이다. 여기에 0부터 `stride - 1` 사이의 추가 길이를 더해 dx를 지정한다. 예를 들어 입력 8, 커널 4, stride 2, pad 1, dilation 1이면 출력 길이 16 또는 17이 가능하다.
- 호스트는 필터를 올릴 때 그룹별 입출력 채널 순서와 공간축 순서를 뒤집어 배치한다. [전치 합성곱 구현](dnn_backward.inc)은 K200에서 stride에 맞춰 입력 사이에 0을 넣고 경계를 조정한 뒤 간격 1의 XDNN 합성곱을 실행한다. 팽창률과 그룹 수는 유지한다. 높이와 너비의 0 삽입 및 경계 보정에 동일한 0 버퍼를 재사용한다. 중간 텐서도 각각 512 MiB 이하여야 하며 변환 후 대칭 패딩은 축마다 65,535 이하여야 한다.

## 필터 재사용과 오류

[선택 확장](include/k200_cudnn.h)의 `k200CudnnSetDevice(handle, pd)`로 첫 연산 전에 PD0 또는 PD1을 지정한다. 기본값은 PD0이다. CUDA의 논리 장치 번호와 별도로 적용된다.

`K200_CUDA_CACHE_MIB` 또는 첫 연산 전 `k200CudnnSetWeightCache(handle, mib)`로 필터 한 개의 재사용 예산을 0~512 MiB 안에서 지정한다. 기본값 0은 끔이다. 직전 합성곱 필터의 FP32 크기가 예산 안에 들고 모양·자료형·배치와 원본 바이트가 모두 같아야 업로드를 생략한다. 순전파와 전치 합성곱의 필터는 구분하며, 전치 합성곱은 그룹 수도 같아야 한다. 호스트에도 비교용 원본 사본이 남는다. 필터를 덮어쓰면 다음 호출에서 내용을 다시 확인한다.

`k200CudnnGetStats`는 성공한 요청·합성곱·XDNN 연산 수, HBM 업로드·다운로드 바이트, 필터 적중 수와 현재 유효한 필터 크기, SDK 자체 할당을 제외한 버퍼 예약량을 반환한다. 캐시를 꺼도 재사용할 작업 버퍼는 예약될 수 있다.

- `CUDNN_STATUS_BAD_PARAM`은 포인터, 잘못된 크기, 수명, 중첩 및 비유한값 오류다. NaN 전파 설정에 관계없이 NaN·무한대 입력은 거절한다. 이 제약은 음의 무한대 마스크를 쓰는 소프트맥스에도 적용한다.
- `CUDNN_STATUS_NOT_SUPPORTED`는 선언은 있으나 지원하지 않는 방식·형식·범위에 사용한다. 예를 들면 `CUDNN_CONVOLUTION` 모드, FFT 알고리즘, 3D 풀링, 지속형 공간 배치 정규화다. 헤더에 선언하지 않은 API는 빌드할 수 없다.
- `CUDNN_STATUS_NOT_INITIALIZED`는 잘못된 핸들 또는 감시 환경 누락을 나타낸다. 호스트 임시 메모리 확보 실패는 `CUDNN_STATUS_ALLOC_FAILED`로 반환한다.
- 카드 호출이 실패하면 `CUDNN_STATUS_EXECUTION_FAILED`를 반환한다. 같은 스레드에서 즉시 `k200CudnnLastError()`로 세부 정보를 읽고 핸들을 폐기한다. 최종 다운로드 성공 전까지 출력은 갱신하지 않는다. CPU 모의 실행부는 검사 프로그램에만 링크하며 카드 실패 시 CPU 연산으로 전환하지 않는다.

## 검증 방법

[테스트](test_dnn.cpp)는 입력 원소를 출력 위치로 누적하는 배정밀도 CPU 기준과 비교한다. 기본 검사에는 합성곱 10개 구성과 NHWC 그룹 합성곱, 필터 변경, 변환·브로드캐스트, 활성화 6종, 풀링 3종, 소프트맥스와 배치 정규화 각각 2종이 있다. CPU 전용 추가 검사는 3개 저장형과 입력·필터·출력의 독립적인 배치 조합을 포함한 192개 형상, 강제 실패 뒤 출력 보존과 핸들 재사용 거절을 확인한다.

`--diagnose`를 붙이면 활성화 단독 결과와 `0.75 * act(x) - 0.5 * x`를 같은 입력에서 따로 비교한다. 활성화·소프트맥스·배치 정규화·풀링별 상대 L2, 최대 절대 오차와 해당 원소의 위치·출력·기준을 표시한다. 유한한 값의 상대오차 초과만 끝까지 모아 실패로 반환하며 비유한값이나 장치 오류에는 즉시 중단한다.

`--bench`는 FP32 NCHW `2×16×16×24` 입력, 출력 16채널, 3×3 필터, 패딩·간격 1에서 합성곱·편향·ReLU를 비교한다. 필터 캐시는 양쪽 모두 예열하고 측정 쌍마다 입력을 변경한다. 실행 순서를 바꿔 가며 11쌍을 측정하고 각각 중앙값을 보고한다. 전송량은 API 내부의 FP32 업로드와 다운로드만 센다. 측정 시간에는 호출 내부 전송과 동기화가 포함되고 테스트용 입력 복사와 기준 계산은 빠진다. CPU 모의 시간은 카드 성능 자료로 사용할 수 없다.

[텐서 연산 검사](test_tensor_ops.cpp)는 16가지 축 조합, 일곱 가지 입출력 저장형 조합, NCHW·NHWC 변환과 제자리 곱셈을 다룬다. 각 PD에서 성공 경로 1,157회와 결과 87,680개를 독립적인 좌표별 기준과 비교하고, 커널 수와 업로드·다운로드 바이트를 검사한다. `abs(출력 - 기준) / (1 + abs(기준))` 허용치는 FP32에서 `3e-5`, FP16에서 `0.0011`, BF16에서 `0.008`이다. 오류 검사에는 만료된 서술자, 범위 초과, 비유한 입력, 작업 공간 중첩과 지원하지 않는 연산이 포함된다. 이 검사는 기존 합성곱 벤치마크와 따로 실행한다.

[디코더 검사](test_decoder.cpp)는 전치 합성곱의 각 입력을 기여하는 모든 출력에 직접 누적한 배정밀도 기준과 비교한다. CPU 모의 실행은 별도로 전치 합성곱 483회와 원소 519,573개를 검사한다. 실제 카드에서 실행할 때에는 PD0과 PD1을 차례로 사용한다. 각 PD에 대해 그룹·깊이별 합성곱과 추가 출력 길이, 필터의 재사용·변경·방향 전환, ELU, Swish, 로그 소프트맥스와 Nd 풀링을 시험한다. `fp32_relative_l2` 등은 출력 저장형별 최대 상대 L2 오차다. FP32는 합성곱 0.0015, 그 외 연산 0.00003, FP16과 BF16은 각각 0.002와 0.006을 적용한다. 합성곱 외 연산의 원소별 오차도 텐서 연산 검사와 같은 기준을 적용한다.

디코더의 `--boundary`는 FP32 입력 2,048개로 제자리 INSTANCE 로그 소프트맥스의 배치 크기 32, 2, 1을 각각 실행한다. 세 호출 모두 로그 연산의 입력 크기는 32개다. CPU 전용 검사에서는 31, 33 등 홀수 배치 및 원소 한 개짜리 축도 다룬다.

## 실기 결과

### 디코더와 로그 소프트맥스

디코더 1차 검사와 개선 후 검사에서 PD마다 33회 호출하고 출력 원소 156,672개를 확인했다. 전치 합성곱 19회, 필터 방향을 바꿔 캐시가 무효화되는지 확인하는 순전파 1회, 로그 소프트맥스 6회, ELU와 Swish 각 3회, 풀링 1회다. 두 PD에서 같은 수치가 나왔다.

| PD당 누적 수치 | 1차 | 개선 후 |
|---|---:|---:|
| XDNN 연산 호출 수 | 186 | 174 |
| 감시 기록의 장치 제출 수 `tasks_issued` | 248 | 236 |
| 필터 캐시 6회 적중으로 생략한 업로드 | 185,152바이트 | 185,152바이트 |
| 제자리 활성화 6회에서 생략한 중복 업로드 | 0바이트 | 49,152바이트 |

전치 합성곱에서 0 버퍼를 공유해 XDNN 연산 9회를, ELU에서 곱과 상수 덧셈을 묶어 3회를 줄였다. 전체 XDNN 연산 수가 6.45% 줄었다. 장치 제출 수는 XDNN 연산 호출 수와 별도로 수집한다. 이 검사에서는 전체 모델의 처리 시간이나 토큰 생성 속도를 측정하지 않았다.

개선 전후 모두 저장형별 최대 상대 L2 오차는 FP32 0.00006760, FP16 0.00021769, BF16 0.00164353 미만이었다. 합성곱을 제외한 FP32 최대 원소별 정규화 오차는 0.00000819 미만이었다. 제자리 로그 소프트맥스 경계 검사는 각 PD에서 FP32 결과 6,144개를 확인했다. 최대 상대 L2 오차는 5.46×10⁻⁹ 미만이었다.

### 순전파 합성곱과 텐서 연산

텐서 연산은 PD0과 PD1에서 각각 1,157회 모두 통과했다. 두 실행 모두 3,721개 커널을 제출했고 최대 정규화 오차는 0.00331843955였다. 각 실행의 누적 전송량은 업로드 1,189,040바이트와 다운로드 350,720바이트였다. 이 값은 세 저장형을 함께 검사한 결과이며, 오차 판정에는 위의 저장형별 허용치를 각각 적용했다.

C11 예제와 두 PD의 수치 검사가 통과했다. 아래 표는 같은 카드에서 각 PD를 따로 실행한 결과다.

| 실기 기록 | 세 번의 API 호출 | 한 번의 통합 호출 | 중앙값 감소율 |
|---|---:|---:|---:|
| PD0 | 264.487 µs | 123.430 µs | 53.3% |
| PD1 | 263.543 µs | 120.007 µs | 54.5% |

두 방식 모두 XDNN 연산 3개를 실행했다. 중간 출력을 HBM에 유지해 회당 업로드가 147,520바이트에서 49,216바이트로, 다운로드가 147,456바이트에서 49,152바이트로 줄었다. 합계 66.7% 감소다. 이 수치는 위 입력과 예열된 필터 하나의 측정치이며 전체 이미지·영상 모델이나 27B 언어 모델 성능에는 적용할 수 없다.

두 PD에서 기록한 합성곱의 최대 상대 L2 오차는 FP32 출력 0.00004878, FP16 출력 0.00021163, BF16 출력 0.00165631 이하였다. NHWC 그룹 합성곱과 배치 변환은 0.00002143 이하였다. 배치 정규화와 풀링은 각각 0.000000058, 0.000000027 이하였다.

첫 진단에서 단일 XDNN Swish의 오차가 잔차 결합 후 커져 `0.75 * swish(x) - 0.5 * x`의 상대 L2가 0.00077485로 기준 0.0005를 넘었다. 시그모이드와 곱셈 두 연산으로 변경한 뒤 동일 입력에서 0.00002177로 낮아졌다. 추가로 합성곱·잔차·편향·Swish 통합 경로의 상대 L2는 0.00004877이었다.
