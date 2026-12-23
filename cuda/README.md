# K200용 CUDA 호스트 API 부분 호환

C 또는 C++ 추론 프로그램을 이 디렉터리의 헤더와 `libk200_cuda.so`로 다시 빌드한다. 시스템의 CUDA 라이브러리는 변경하지 않는다. cuBLAS·cuBLASLt 행렬곱과 [cuDNN 추론 일부](CUDNN.md)를 KL1 XDNN에 연결한다. 기존 CUDA 바이너리, PTX, `__global__` 커널, CUDA Graph, 학습용 역전파는 지원하지 않는다.

## 빌드와 검증

프로젝트 최상위에서 실행한다.

```sh
./build
make -C cuda all check
make -C cuda sanitize
taskset -c 3 ./run --timeout 240 -- cuda/build/test_cuda
taskset -c 3 ./run --timeout 240 -- cuda/build/test_cuda_ex --bench
taskset -c 3 ./run --timeout 240 -- cuda/build/test_cuda_lt
taskset -c 3 ./run --timeout 180 -- cuda/build/test_cuda_gemv --bench
taskset -c 3 ./run --timeout 180 -- cuda/build/test_cuda_grouped --bench
taskset -c 3 ./run --timeout 180 -- cuda/build/test_cuda_mixed --bench
taskset -c 3 ./run --timeout 180 -- cuda/build/test_cuda_scaled
taskset -c 3 ./run --timeout 180 -- cuda/build/test_cuda_dnn --pd 0 --bench
taskset -c 3 ./run --timeout 180 -- cuda/build/test_cuda_dnn --pd 1 --bench
taskset -c 3 ./run --timeout 180 -- cuda/build/test_cuda_ops --pd 0
taskset -c 3 ./run --timeout 180 -- cuda/build/test_cuda_ops --pd 1
taskset -c 3 ./run --timeout 180 -- cuda/build/test_cuda_decoder
taskset -c 3 ./run --timeout 180 -- cuda/build/test_cuda_decoder --boundary
```

- 카드나 K200 SDK가 없는 환경에서는 `make -C cuda check`와 `make -C cuda sanitize`를 개별 실행한다. `check`는 C11 헤더 구문과 CPU 모의 계산을 확인한다. [이름 충돌 검사](test_header_aliases.inc)는 애플리케이션이 `half`와 `nv_bfloat16`을 먼저 정의한 경우를 C11과 C++17로 각각 컴파일한다. `sanitize`는 같은 모의 시험을 ASan과 UBSan으로 검사한다.
- 기존 `k200/_resident.so` 빌드가 있으면 `make -C cuda audit`로 카드 접근 없이 헤더의 공개 함수와 라이브러리가 내보낸 함수를 대조한다. 모의 시험에 장치 의존성이 섞이지 않았는지, 상주 실행기가 사용하지 않는 SDK 호출이 생겼는지도 확인한다.
- `./run` 명령은 카드에서 기존 API, 확장 API, cuBLASLt, 배치 GEMV, 그룹별 GEMM, 교차 출력, FP8 저장형과 두 PD의 추론 연산을 차례로 확인한다. `--bench`는 확장 API에서 가중치 재사용, GEMV와 GEMM에서 배치 처리, 추론에서 합성곱·편향·ReLU의 통합 호출 효과를 측정한다. 카드 상태 감시를 위해 실제 실행은 `./run`으로 시작한다.
- [기본 예제](test.cpp), [혼합 정밀도와 캐시 예제](test_extensions.cpp), [cuBLASLt 예제](test_lt.cpp), [C11 합성곱 예제](example_dnn.c)를 참고한다. 사용자가 작성한 호스트 코드는 다음과 같이 빌드할 수 있다.

```sh
source scripts/sdk-env.sh
g++ -std=c++17 -O3 -Icuda/include cuda/test.cpp -Lcuda/build -lk200_cuda \
    -Wl,-rpath,"$PWD/cuda/build" -o cuda/build/example
./run -- cuda/build/example
```

## cuDNN 추론

[cudnn.h](include/cudnn.h)는 NCHW·NHWC 2D 합성곱과 전치 합성곱, 그룹·깊이별·팽창 합성곱, 편향, ELU와 계수를 지정하는 Swish 등 활성화, 풀링, 소프트맥스와 로그 소프트맥스, 배치 정규화 추론, 브로드캐스트 덧셈·곱셈과 축별 합계·평균·극값·노름을 제공한다. FP32·FP16·BF16 저장형을 받으며 호스트에서 연속 NCHW FP32로 준비한다. 핸들마다 선택한 PD 하나에서 연산한다. 합성곱과 편향·활성화를 한 번에 호출하면 중간값은 HBM에 유지한다. [디코더 예제](test_dnn_header.inc)의 `decode`는 `cudnnConvolutionBackwardData`를 이용해 해상도를 높인다. 사용법과 지원 범위, 오류, 전송량은 [추론 안내](CUDNN.md)에 정리했다. 디코더 실기 검사에서 PD마다 33회 호출해 결과 156,672개를 대조했다. 0 버퍼 재사용과 ELU 계산 통합으로 1차 검사 대비 XDNN 호출이 186회에서 174회로 줄었다.

## cuBLAS와 cuBLASLt의 연산 경로와 정밀도

실제 행렬곱은 K200의 KL1 XDNN으로 보낸다. B의 열과 A의 행을 연속된 FP32 버퍼로 준비하고 두 PD에 나눠 제출한다. XDNN 내부 곱에는 INT16 정밀도가 사용된다. `CUBLAS_COMPUTE_32F`는 이 계층에서 FP32 스칼라 및 결과 인터페이스를 지정한다. 완전한 IEEE FP32 내적이나 NVIDIA와 비트 단위 일치가 필요한 프로그램에는 적합하지 않다.

입출력 배치 변경, FP8·FP16·BF16·INT8과 FP32 사이 변환, alpha·beta 반영, 편향과 활성화는 호스트에서 처리한다. 16비트 출력은 마지막에 가장 가까운 값으로 반올림하며 동점이면 짝수를 택한다. K 또는 스칼라 alpha가 0이면 곱을 생략하고 CPU에서 출력만 갱신한다. 감시 환경이 없는 실제 곱은 `CUBLAS_STATUS_NOT_INITIALIZED`, KL1 실행 실패는 `CUBLAS_STATUS_EXECUTION_FAILED`로 반환한다. 계산 실패 시 CPU 행렬곱으로 자동 전환하지 않는다.

### cuBLAS

헤더 [cublas_v2.h](include/cublas_v2.h)에 공개 함수를 선언했다. [cuBLAS 행렬곱 호출 규약](https://docs.nvidia.com/cuda/cublas/index.html#cublasgemmex)에 맞춰 열 우선 행렬과 N·T·C 전치, 패딩을 지원한다. 실수에서 C는 T와 같다.

`cublas_v2.h`는 GEMM과 GEMV의 포인터 인수에 쓰는 `__half`, `__nv_bfloat16`만 전방 선언한다. `half`나 `nv_bfloat16` 별칭, 값 저장 또는 변환 함수가 필요하면 [cuda_fp16.h](include/cuda_fp16.h) 또는 [cuda_bf16.h](include/cuda_bf16.h)를 명시적으로 포함한다.

| API | 지원 범위 |
|---|---|
| `cublasSgemm`, `cublasSgemv` | FP32. GEMV 증분은 0을 제외한 정수이며 음수이면 버퍼 뒤쪽부터 순회 |
| `cublas<t>gemvBatched`, `cublas<t>gemvStridedBatched` | FP32·FP16·BF16 행렬과 벡터의 포인터 배열 또는 원소 간격 배치. [배치 GEMV](#배치-gemv)의 다섯 함수군 |
| `cublasSgemmBatched`, `cublasSgemmStridedBatched` | FP32 포인터 배열 또는 원소 간격 배치 |
| `cublasHgemm`, `cublasHgemmBatched`, `cublasHgemmStridedBatched` | 행렬과 alpha·beta 모두 FP16. 단일 곱, 포인터 배열과 원소 간격 배치 |
| `cublasSgemmGroupedBatched`, `cublasGemmGroupedBatchedEx` | [그룹별 GEMM](#그룹별-gemm)으로 서로 다른 크기의 행렬곱을 한 API 호출로 요청 |
| `cublasSgemmEx`, `cublasGemmEx`, `cublasGemmBatchedEx`, `cublasGemmStridedBatchedEx` | 아래 표의 자료형과 `CUBLAS_COMPUTE_32F`. 구형 C++의 `CUDA_R_32F` 계산 인자도 허용 |
| `cublasSetPointerMode`, `cublasGetPointerMode` | 기본 호스트 포인터 또는 `cudaMalloc`으로 잡은 스테이징 포인터. 그룹별 GEMM은 호스트 전용. Hgemm 세 함수의 스칼라는 FP16, 나머지는 FP32 |
| `cublasSetStream`, `cublasGetStream` | 유효한 로컬 스트림 또는 기본 스트림 |
| `cublasSetMatrix`, `cublasGetMatrix`, `cublasSetVector`, `cublasGetVector` 및 Async | 열 우선 및 양의 증분 전송. 크기 인자는 원소당 바이트 수 |
| `cublasGetStatusName`, `cublasGetStatusString` | 오류 코드 이름과 설명 |

| A와 B의 자료형 | C의 저장 자료형 |
|---|---|
| `CUDA_R_32F` | `CUDA_R_32F` |
| `CUDA_R_16F` | `CUDA_R_16F` 또는 `CUDA_R_32F` |
| `CUDA_R_16BF` | `CUDA_R_16BF` 또는 `CUDA_R_32F` |
| `CUDA_R_8I` | `CUDA_R_32F` |
| 한쪽은 FP8, 다른 쪽은 FP8·FP16·BF16·FP32 | FP16·BF16·FP32. [FP8 저장형](#fp8-저장형과-스케일)의 K200 확장 |

FP8을 포함하지 않는 조합은 A와 B의 자료형이 같아야 한다. `CUBLAS_GEMM_DEFAULT`와 `CUBLAS_GEMM_DEFAULT_TENSOR_OP`는 동일한 KL1 경로를 선택한다. Tensor Core, PEDANTIC, TF32, 정수 누적, 명시적인 NVIDIA 알고리즘 번호 및 표 밖 조합은 제공하지 않는다. [cuda_fp16.h](include/cuda_fp16.h)와 [cuda_bf16.h](include/cuda_bf16.h)는 호스트 저장형과 변환 함수 일부를 제공한다.

배치 포인터 배열도 `cudaMalloc`으로 할당하고 `cudaMemcpy`로 채운다. 간격은 각 행렬의 해당 자료형 원소 수로 표시하며 음수는 거절한다. 배치 전체의 범위와 출력을 제출 전에 검사한다. 각 논리 행렬은 FP32 변환 후 최대 512 MiB다.

- A의 주소가 모두 같으면 B의 열을 이어 붙여 한 번의 GEMM으로 처리한다. A가 다르고 B의 주소가 모두 같으면 열 수가 2 이상인 GEMM에서 A의 행을 이어 붙이고 B를 공통 가중치로 쓴다. 같은 값을 다른 주소에 둔 경우에는 일반 배치 경로인 `kl1_bmm`으로 묶는다.
- 일반 배치 GEMM과 Lt에서 서로 다른 출력은 실제로 쓰는 원소가 겹치지 않으면 패딩을 공유할 수 있다. [C11 예제](test_header.inc)의 `shared_projection`은 `ldc=256`과 `strideC=64`를 지정해 한 열에 네 헤드의 64개짜리 출력을 나란히 쓴다. 입력, 스칼라 및 포인터 배열과의 충돌은 패딩까지 포함해 검사한다. 그룹별 GEMM에서는 서로 다른 출력 사이에도 패딩 공유를 허용하지 않는다.
- 호스트에서 입력을 재배열할 때 같은 할당 안에 연속된 FP32 데이터는 가능한 경우 직접 읽는다. AVX2와 F16C가 있는 x86-64 환경에서는 FP32·FP16·BF16·FP8·INT8을 8×8 단위로 FP32로 변환하며 전치한다. 벡터로 처리할 수 없는 끝부분과 그 외 환경에서는 같은 변환을 일반 코드로 처리한다.
- 묶은 버퍼 중 하나라도 FP32 기준 512 MiB를 넘으면 같은 핸들로 개별 곱을 차례대로 제출한다. 형상 오류는 첫 제출 전에 검사하지만, 하드웨어 실행 중 실패한 배치의 앞선 출력은 되돌리지 않는다. 여러 곱을 묶으면 XDNN 내부 정밀도에 따라 개별 실행과 반올림이 달라질 수 있다.

### 그룹별 GEMM

예를 들어 토큰 수가 다른 여러 전문가의 투영을 같은 모양끼리 모아 제출할 수 있다. [NVIDIA의 그룹별 GEMM](https://docs.nvidia.com/cuda/cublas/index.html#cublas-t-gemmgroupedbatched)과 [자료형 지정형](https://docs.nvidia.com/cuda/cublas/index.html#cublasgemmgroupedbatchedex)의 인자 순서를 따른다. [C11 호출 예제](test_header.inc)의 `grouped_projections`에서는 첫 네 쌍이 64×64 출력, 다음 두 쌍이 128×32 출력을 만든다. 두 그룹의 곱을 차례로 K200에 제출한다.

- 호스트에는 그룹 수만큼 `m, n, k`, `lda, ldb, ldc`, 전치 방식, alpha·beta, `group_size`를 준비한다. 행렬 주소는 그룹 순으로 연결한 길이 `sum(group_size)`의 배열 세 개에 넣고, `cudaMalloc`과 `cudaMemcpy`로 각 포인터 배열도 스테이징한다. 그룹 수와 총 행렬곱 수 모두 32비트 부호 있는 정수 범위여야 한다.
- `cublasSgemmGroupedBatched`는 FP32 행렬을 받는다. `cublasGemmGroupedBatchedEx`에서는 A와 B에 같은 자료형을 사용하며 FP32, FP16, BF16을 지원한다. C는 입력과 같은 자료형으로 저장할 수 있고, K200 확장으로 FP16·BF16 입력을 FP32로 출력할 수도 있다. 계산 인자는 `CUBLAS_COMPUTE_32F`, 두 함수의 스칼라는 호스트 FP32다. `CUBLAS_POINTER_MODE_DEVICE`는 지원하지 않는다.
- 16비트 행렬 A·B·C의 첫 주소는 K가 8의 배수이면 16바이트, 그 외 짝수이면 4바이트, 홀수이면 2바이트 정렬이 필요하다. 입력은 여러 그룹에서 공유할 수 있다. 출력은 그룹 경계를 넘어 다른 출력, 사용 중인 입력 또는 포인터 배열과도 겹칠 수 없다.
- [검사 코드](test_grouped.cpp)는 빈 그룹을 포함한 다섯 그룹에 열 개의 곱을 분배한다. 한 그룹은 A를 공유하고 두 그룹은 별개의 A를 사용하며 한 그룹은 곱이 하나다. FP32 일반형과 FP32·FP16·BF16 지정형 각각에서 네이티브 GEMM 2회, BMM 2회를 확인한다. 별도로 Hgemm 세 함수에서 두 스칼라 모드, 전치, 패딩, 가중치 공유를 조합해 40건을 비교한다. CPU 모의 검사에는 홀수 크기와 빈 행, 강제 실행 실패 후 상태 확인을 포함한다.
- `test_cuda_grouped --bench`는 64×64×128 네 쌍과 128×32×64 네 쌍을 FP32로 실행한다. 가중치 캐시는 끄고 예열한 다음 개별 API 호출 8회와 두 그룹을 포함한 호출 1회를 교대로 11번 측정한다. 각 경로에서 출력과 패딩 보존을 검사한다. 타이밍은 스테이징 배열 준비와 결과 검사를 제외한 API 호출 구간의 중앙값이다.

12월 22일 K200 실기 결과에서 네 가지 그룹별 시험은 각각 출력 61,440개를 대조했다. 행렬별 최대 상대 L2 오차는 FP32에서 0.00002213, FP16에서 0.00021173, BF16에서 0.00169237 이하였다. Hgemm 40건의 최대 상대 L2 오차는 0.00021620 이하였다.

| 그룹 안의 가중치 | 개별 호출 8회 | 그룹별 호출 1회 | 속도 배율 | 개별 업로드 | 그룹별 업로드 |
|---|---:|---:|---:|---:|---:|
| 같은 A 공유 | 934.381 µs | 397.310 µs | 2.35배 | 688,128바이트 | 294,912바이트 |
| 서로 다른 A | 937.663 µs | 459.926 µs | 2.04배 | 688,128바이트 | 425,984바이트 |

개별 곱은 두 칩에 A를 각각 올린다. 같은 A를 공유한 그룹은 각 칩에 그룹당 한 번만 올린다. 서로 다른 A를 쓴 그룹은 각 칩이 담당하는 행렬만 보낸다. 표는 위 두 크기의 행렬곱에 해당하며, 27B 모델의 전체 토큰 처리 속도는 별도로 측정한다.

기존 GEMM, GemmEx, cuBLASLt, GEMV 실기 시험도 통과했다. GemmEx에서 FP16 전치·패딩 배치와 BF16 포인터 배열 배치는 각각 네 곱을 `kl1_bmm` 한 번에 처리했다.

### 배치 GEMV

[cuBLAS의 배치 행렬·벡터 곱](https://docs.nvidia.com/cuda/cublas/index.html#cublas-t-gemvbatched)과 같은 인자 순서로 `y = alpha * op(A) * x + beta * y`를 계산한다. alpha와 beta는 모든 조합에서 FP32다. [C11 예제](test_header.inc)의 `multi_projection`은 FP16 행렬 하나에 벡터 네 개를 곱해 FP32로 저장한다.

| 함수 이름의 `<t>` | A와 x | y |
|---|---|---|
| S | FP32 | FP32 |
| HSH | FP16 | FP16 |
| HSS | FP16 | FP32 |
| TST | BF16 | BF16 |
| TSS | BF16 | FP32 |

- `incx`와 `incy`는 벡터 내부 증분이다. 0을 제외한 정수를 받으며 음수이면 각 벡터의 마지막 원소부터 읽거나 쓴다. 전달하는 포인터는 버퍼의 낮은 주소다. `strideA`, `stridex`, `stridey`는 배치 사이의 원소 간격이며 음수는 지원하지 않는다. 행렬이나 입력 벡터는 0 간격으로 공유할 수 있다.
- 모든 A가 같은 주소이면 가중치를 한 번 준비해 여러 벡터를 한 GEMM으로 계산한다. 서로 다른 행렬은 한 BMM으로 묶는다. 전치·패딩·역방향 증분·흩어진 포인터 배열은 필요할 때 호스트에서 재배열한다. 묶은 입력이나 출력 버퍼 하나가 FP32 기준 512 MiB를 넘으면 기존 KL1 실행기에 개별 제출한다.
- 포인터 배열과 간격 배치 모두 여러 출력 벡터의 원소를 한 버퍼에 교차 저장할 수 있다. 길이 4인 벡터 두 개에 `incy=2, stridey=1`을 주면 각각 0·2·4·6번과 1·3·5·7번 원소를 쓴다. `incy=-2`이면 각 벡터를 역순으로 쓴다. 여기서 `stridey=4`로 바꾸면 4번과 6번 원소가 겹치므로 제출 전에 `CUBLAS_STATUS_INVALID_VALUE`를 반환한다.
- 출력끼리는 실제 원소의 중복을 검사한다. 입력, 스칼라, 포인터 배열에 대해서는 출력 벡터의 빈 칸도 중첩 검사에 포함한다. `beta=0`일 때 이전 y를 읽지 않는다. 단일 행렬과 같은 가중치 캐시 설정 및 호스트 스칼라 처리 규칙을 적용한다.
- [배치 검사](test_gemv.cpp)는 64×128 행렬 네 개, 형식별 14가지 조합으로 전치·패딩·두 스칼라 포인터 방식·입출력 증분·가중치 공유·교차 저장을 확인한다. 출력의 상대 L2 허용치는 FP32에서 0.0003, FP16에서 0.0011, BF16에서 0.008이다. `make -C cuda check`의 CPU 모의 검사에는 7×13, 1×9, 17×1도 포함한다. 별도로 길이 4인 벡터 세 개의 시작 위치와 증분을 바꿔 가며 4,272건의 실제 쓰기 위치를 열거한다. 중복이 없으면 지정한 원소만 바뀌고, 중복이 있으면 전체 버퍼가 원래대로 남는지 검사한다.
- 12월 21일 저녁 설치본에서 교차 저장을 포함한 70건이 통과했다. FP32 벡터 8개를 묶은 추가 측정에서 같은 행렬을 공유하면 5.18배, 개별 행렬을 쓰면 2.08배 빨랐다. 두 결과 모두 순차 호출 8회와 배치 1회를 같은 데이터로 비교했다.
- `test_cuda_gemv --bench`는 256×256 FP32 행렬에 벡터 여덟 개를 곱한다. 캐시 용량은 0으로 두고 예열 후 여덟 번의 `cublasSgemv`와 한 번의 `cublasSgemvStridedBatched`를 번갈아 11쌍 실행한다. 개별 중앙값, 두 중앙값의 비와 HBM 업로드량을 보고한다. 결과 비교와 최초 입력 준비는 시간 측정에서 제외한다.

K200 실기 기록에서 교차 저장 추가 전 64×128 행렬을 사용한 50건이 모두 통과했다. 최대 상대 L2 오차는 FP32 출력에서 0.00002369, FP16 출력에서 0.00023205, BF16 출력에서 0.00184713 이하였다.

| 256×256 FP32 가중치 | 개별 8회 중앙값 | 배치 1회 중앙값 | 속도 배율 | 개별 8회 업로드 | 배치 1회 업로드 |
|---|---:|---:|---:|---:|---:|
| 같은 행렬 공유 | 1,738.369 µs | 331.230 µs | 5.25배 | 2,105,344바이트 | 532,480바이트 |
| 서로 다른 행렬 | 1,753.040 µs | 836.630 µs | 2.10배 | 2,105,344바이트 | 2,105,344바이트 |

공유 가중치는 두 PD에 한 번씩 올려 전체 업로드가 74.7% 줄었다. 서로 다른 행렬은 업로드량이 같은 조건에서 실행 시간이 52.3% 줄었다. 이 결과의 적용 범위는 위의 배치 연산이며, 이미 가중치를 카드에 상주시킨 27B 실행기의 생성 속도는 별도 측정이 필요하다.

### cuBLASLt

[cublasLt.h](include/cublasLt.h)의 `cublasLtMatmul`은 [cuBLASLt 연산자](https://docs.nvidia.com/cuda/cublas/index.html#cublasltmatmul) 중 다음 범위를 지원한다.

- 각 행렬은 `CUBLASLT_ORDER_COL` 또는 `CUBLASLT_ORDER_ROW` 순서와 양수 차원, 패딩, 음수가 아닌 배치 간격을 사용한다. A·B·C는 배치 수가 D와 같거나 1이어야 한다. 배치 수 1이면 간격 값과 무관하게 첫 행렬을 반복한다. 간격 0으로도 입력을 공유할 수 있다. D가 행 우선이면 A와 B의 순서를 바꿔 곱한다.
- A와 B는 각각 전치할 수 있다. 별도 C는 선행 차원 0으로 행이나 열을 반복할 수 있다. C 서술자를 생략하면 D 서술자를 사용한다. beta가 0이면 C를 읽지 않는다. 같은 주소의 C와 D는 자료형, 순서, 차원, 선행 차원, 배치 수와 간격이 같아야 하며 C 전치는 허용하지 않는다.
- K200 확장으로 별도 C와 D에 서로 다른 순서와 자료형을 지정할 수 있다. C와 D 각각에 위 GEMM의 C 자료형 표를 적용한다. 예를 들어 BF16 입력에 FP32 잔차를 더해 BF16으로 저장할 수 있다. [NVIDIA의 TRANSC 설명](https://docs.nvidia.com/cuda/cublas/index.html#cublasltmatmuldescattributes-t)은 N만 지원한다. 이 계층은 별도 C에 T와 C도 허용한다. 전치를 적용한 C의 모양은 D와 같아야 한다.
- 호스트 또는 스테이징 포인터 스칼라, FP32 계산·스케일, 기본 출력, BIAS, ReLU, ReLU+BIAS, tanh 근사 GELU, GELU+BIAS를 지원한다. 편향 길이는 D의 논리적 행 수다. 기본 자료형은 D와 같다. FP8 출력에서는 아래 규칙을 따른다. FP16·BF16·FP32를 개별 지정할 수 있고 배치 간격 0이면 같은 편향을 쓴다.
- 행렬의 자료형, 행·열 개수, 저장 순서, 선행 차원, 배치 수와 간격을 생성 후에도 갱신할 수 있다. `cublasLtMatmulAlgoGetHeuristic`은 호출자 작업 공간이 0바이트인 로컬 알고리즘 하나를 반환한다. [`cublasLtMatmulAlgoCheck`](https://docs.nvidia.com/cuda/cublas/index.html#cublasltmatmulalgocheck)는 선택한 알고리즘과 현재 서술자를 확인하고 결과의 `algo` 필드는 유지한다. 두 함수는 `ForStream` 변형에서 스트림 유효성도 확인한다. [C11 예제](test_header.inc)의 `select_algorithm`을 참조한다. 실제 주소·정렬·겹침 검사는 실행 시점에 한다.
- `cublasLtMatmul`은 `algo=nullptr`도 허용한다. 작업 공간을 전달하면 256바이트 정렬과 범위를 검사한다. NVIDIA 알고리즘 직렬화 데이터, 타일 전용 메모리 배치와 CUDA 실행 단위 수 추정은 지원하지 않는다. `wavesCount`는 0으로 반환한다.

### FP8 저장형과 스케일

[cuda_fp8.h](include/cuda_fp8.h)는 [E4M3](https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/struct____nv__fp8__e4m3.html)와 [E5M2](https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/struct____nv__fp8__e5m2.html)에 해당하는 1바이트 저장형 `__nv_fp8_e4m3`, `__nv_fp8_e5m2`와 FP32 변환을 제공한다. 자료형 인자는 `CUDA_R_8F_E4M3`, `CUDA_R_8F_E5M2`다. C11에서는 `__nv_cvt_float_to_fp8`을 호출할 수 있다. C++의 float 생성자와 Lt의 FP8 출력은 가장 가까운 값으로 반올림하고 동점이면 짝수를 택한다. 유한 범위를 넘으면 각 형식의 최댓값인 ±448과 ±57,344로 제한한다.

- `cublasGemmEx`, `cublasSgemmEx`, `cublasGemmBatchedEx`, `cublasGemmStridedBatchedEx`와 Lt에서 두 입력의 FP8 형식을 독립적으로 선택할 수 있다. 한쪽만 FP8을 사용하는 경우 [C11 예제](test_header.inc)의 `weight_only_projection`처럼 FP16 입력과 FP8 가중치를 함께 전달한다. 일반 GemmEx에서는 입력 스케일을 alpha에 포함한다. 그룹별 GEMM, GEMV와 cuDNN에는 FP8 지원을 추가하지 않았다.
- Lt에서는 A나 B에 FP8을 쓰면 C와 D에도 개별적으로 FP8을 지정할 수 있다. [cuBLASLt의 텐서별 스케일](https://docs.nvidia.com/cuda/cublas/index.html#cublasltmatmul)을 적용한다. `CUBLASLT_MATMUL_DESC_A_SCALE_POINTER`와 같은 B·C·D 속성에는 해당 행렬이 FP8일 때만 스테이징된 FP32 값 하나의 주소를 설정한다. 생략한 스케일은 1이다. 곱에 `alpha × scaleA × scaleB`, 잔차에 `beta × scaleC`를 적용해 더하고 편향과 활성화를 처리한다. 마지막으로 `scaleD`를 곱한 뒤 D로 변환한다.
- FP8 출력에 편향 자료형을 생략하면 C와 같은 자료형을 적용한다. C도 FP8이면 편향은 FP32다. 출력 주소 재사용, 혼합 저장형과 전치 조합 중에는 이 계층에서 추가로 지원하는 범위가 있다. 블록 단위 스케일, 배치별 스케일 포인터 배열과 `AMAX` 산출은 지원하지 않는다.
- FP8은 애플리케이션과 스테이징에 필요한 저장 용량을 줄인다. 변환 시 256개 비트 패턴의 조회표를 사용한다. KL1에는 FP32 버퍼를 보내므로 HBM의 계산 버퍼와 전송량은 FP32 기준이다. 27B 실행기의 양자화 형식과 별개다.

[Lt 포인터 모드](https://docs.nvidia.com/cuda/cublas/index.html#cublasltpointermode-t)에서 스칼라 외에도 논리적 출력 행별 계수를 쓸 수 있다. 벡터는 길이가 D의 행 수와 같은 연속 FP32 배열이다. D가 행 우선이거나 연산 순서를 교환해도 이 기준을 유지한다. 모든 계수는 출력과 별도 메모리에 둔다.

| `CUBLASLT_POINTER_MODE_` 뒤의 이름 | alpha | beta |
|---|---|---|
| `HOST` | 호스트 스칼라 | 호스트 스칼라 |
| `DEVICE` | 스테이징 스칼라 | 스테이징 스칼라 |
| `DEVICE_VECTOR` | 스테이징 벡터 | 스테이징 벡터 |
| `ALPHA_DEVICE_VECTOR_BETA_ZERO` | 스테이징 벡터 | 0으로 고정, 포인터 생략 가능 |
| `ALPHA_DEVICE_VECTOR_BETA_HOST` | 스테이징 벡터 | 호스트 스칼라 |

`CUBLASLT_MATMUL_DESC_ALPHA_VECTOR_BATCH_STRIDE`는 마지막 모드에서만 양수로 지정할 수 있다. 단위는 FP32 원소 수다. 0이면 모든 배치가 같은 벡터를 읽는다. `DEVICE_VECTOR`에서 C와 beta 벡터는 유효해야 하며, beta가 0인 행의 잔차는 읽지 않는다. 행별 계수 모드에서는 A와 B를 모두 준비한다.

[검사 코드](test_scaled.cpp)는 두 형식의 256개 비트 패턴과 부호별 반올림 경계, 포화·특수값, 서로 다른 입력 폭과 배치 간격, 계수 및 스케일 포인터의 범위와 겹침을 확인한다. `test_cpu_scaled`는 일반 GEMM 465건, Lt 215건과 FP8 출력 4건을 대조한다. `test_cuda_scaled`는 64×96×128 크기로 일반 GEMM 15건, Lt 15건과 FP8 출력 4건을 실행한다. FP8 출력 오차는 반올림 전 기준값과 비교하므로 저장 시 양자화 오차를 포함한다.

12월 22일 K200 FP8 측정에서 위 34건을 통과했다. 다음 표는 저장된 입력으로 계산한 참조값 대비 행렬별 최대 상대 L2 오차의 상한이다. 가중치를 FP8로 변환하는 과정에서 생기는 원본 모델과의 차이는 포함하지 않는다.

| 검사 | FP32 출력 | FP16 출력 | BF16 출력 |
|---|---:|---:|---:|
| FP8 혼합 GEMM | 0.00002209 | 0.00021408 | 0.00169070 |
| Lt 스케일·행별 계수·편향 | 0.00001099 | 0.00021200 | 0.00168396 |

별도 GELU 시험에서 최종 출력을 FP8로 저장했을 때 반올림 전 값에 대한 최대 상대 L2 오차는 E4M3에서 약 2.69%, E5M2에서 약 5.33%였다. 이 수치는 해당 시험 입력에 한정된다.

### 교차 출력과 혼합 정밀도 검증

[혼합 검사](test_mixed.cpp)에서 FP16·BF16 입력과 FP32 출력의 그룹별 GEMM은 공통 B 그룹과 일반 그룹을 조합한다. 여섯 곱에 대해 KL1 GEMM과 BMM을 각각 한 번 호출하는지 확인한다. 별도 배치 검사에서는 전치, 배치 간격, 포인터 순서, 교차 출력 및 패딩 보존을 비교한다. Lt에서는 별도 잔차의 순서와 자료형, 전치, 브로드캐스트, 편향과 ReLU를 함께 점검한다.

`test_cpu_mixed`는 출력 주소 조합 69,120건을 원소별 충돌 검사와 대조한다. 추가로 교차 행렬 120건, Lt 잔차 200건, 공통 B의 내용 변경과 캐시 재사용, 강제 실행 오류를 검사한다. 호스트 변환은 두 16비트 자료형의 전체 비트 패턴을 포함해 일반 변환 결과와 비트 단위로 비교한다.

`test_cuda_mixed --bench`는 K200에서 64×64×128 곱 여덟 개를 계산한다. 같은 B를 여덟 주소에 복제한 경로와 하나의 주소를 공유한 경로에서 캐시를 끄고 각각 한 번 예열한 뒤 11번 교대로 측정한다. 출력은 모두 FP32이며 참조 내적과의 상대 L2 오차를 행렬별로 검사한다. 중앙 실행 시간에는 API 내부의 변환과 장치 전송이 포함된다.

12월 22일 K200 측정에서 두 경우 모두 호출당 업로드가 524,288바이트에서 327,680바이트로 37.5% 감소했다. 아래 수치는 이 배치 행렬곱에 해당한다. 27B 모델의 토큰 생성 속도는 모델 실행기에서 따로 확인해야 한다.

| 입력과 A 전치 | B 복제 | B 공유 | 속도 배율 | 최대 상대 L2 오차 |
|---|---:|---:|---:|---:|
| FP32, N | 286.66 µs | 257.82 µs | 1.112배 | 0.00002239 |
| BF16, T | 329.79 µs | 253.62 µs | 1.300배 | 0.00002260 |

같은 실행에서 그룹별 혼합 출력 두 조합과 교차 배치 12건, Lt 혼합 잔차 8건을 통과했다. 최대 상대 L2 오차는 그룹별 FP32 출력에서 0.00002260, 교차 배치 BF16 출력에서 0.00166938, Lt 잔차 시험에서 0.00167421 이하였다.

## cuBLAS와 cuBLASLt의 가중치 캐시

같은 행렬을 반복해서 곱할 때 다음처럼 핸들당 PD별 캐시 예산을 MiB로 지정한다.

```sh
K200_CUDA_CACHE_MIB=32 ./run -- cuda/build/example
```

기본값은 0으로 꺼져 있다. 0~512의 정수를 허용한다. 일반 cuBLAS 핸들은 첫 곱 전에 [k200_cuda.h](include/k200_cuda.h)의 `k200CudaSetWeightCache(handle, 32)`로 재설정할 수 있다. `k200CudaGetStats`는 핸들의 GEMM·BMM 호출 수, 업로드·다운로드 바이트 합계, PD별 적중 수의 합계와 현재 캐시 바이트 수를 반환한다.

단일 GEMM에서 직전 가중치의 자료형·모양·전치·선행 차원과 원본 바이트가 모두 같을 때만 재사용한다. 같은 주소를 새 내용으로 덮어쓰거나 해제 후 재할당해도 내용이 다르면 새 키를 쓴다. 비교에는 패딩도 포함한다. 기본 대상은 일반 cuBLAS의 A 또는 행 우선 D를 사용하는 cuBLASLt의 B다. 한쪽 행렬을 공유해 배치 전체를 한 GEMM으로 묶을 때는 공유한 행렬을 캐시한다. 원본 저장 범위와 FP32 변환 크기가 각각 예산 이하여야 한다. 호스트에는 직전 원본과 필요 시 FP32 변환본이 추가로 남는다. `kl1_bmm` 경로는 이 캐시를 사용하지 않는다.

## 메모리, 동기화, 오류

- `cudaMalloc`은 호스트에 256바이트 정렬 스테이징 메모리를 확보한다. HBM의 실제 작업 공간은 KL1 엔진이 관리한다. 할당 내부 포인터는 유효 범위에서 쓸 수 있다. 호스트 포인터는 호출자가 수명과 크기를 보장한다. 겹친 복사는 거절한다.
- `cudaMallocPitch`, 1D·2D 복사 및 채우기, Async 변형, `cudaMallocAsync`, `cudaFreeAsync`를 지원한다. 피치와 폭의 단위는 바이트다. `cudaMallocHost`와 `cudaHostAlloc`은 Linux의 `mlock`으로 페이지를 잠근다. 잠금 한도를 넘으면 실패한다. `cudaFreeHost`로 해제한다. 매핑 및 write-combined 옵션은 지원하지 않는다.
- 모든 호출은 동기식으로 완료된다. 스트림은 논리 식별자이며 여러 스트림을 사용해도 실행이 겹치지 않는다. 이벤트 시간은 호스트 단조 시계에서 측정한 두 기록 호출 사이 경과 시간이다. 비동기 중첩, 카드 타임스탬프, 프로세스 간 이벤트는 지원하지 않는다.
- `cudaGetDeviceCount`, `cudaGetDevice`, `cudaSetDevice`는 감시 환경에서 논리 장치 0 하나를 제공한다. CUDA 스레드별 마지막 오류는 `cudaPeekAtLastError`로 조회하며 `cudaGetLastError`는 조회 후 지운다. cuBLAS와 cuDNN 반환 상태는 이 값과 별개다.

## 확인 결과

- [cuDNN 추론 검사](CUDNN.md#실기-결과)는 PD0과 PD1에서 모두 통과했다. 예열된 필터로 `2×16×16×24` 입력의 합성곱·편향·ReLU를 통합 호출하면 세 번의 호출에 비해 회당 HBM 전송량이 66.7% 감소했고 중앙 실행 시간이 PD0에서 53.3%, PD1에서 54.5% 단축됐다.
- 혼합 정밀도 실기 시험은 64×64×128 크기, 전치와 패딩, 단일·4개 배치 및 스칼라 포인터 모드 등을 조합한 11건에서 CPU 기준 대비 최대 상대 L2 오차 0.00001366 이하였다. 규칙적으로 만든 입력에 대한 결과다.
- 같은 시험에서 FP16 가중치, FP32 출력, M=2,048, N=8, K=2,048의 한 행렬을 예열 뒤 6회 반복했다. 캐시를 껐을 때 회당 평균 12.9124ms와 33,619,968바이트 업로드를 측정했다. PD당 32MiB를 허용했을 때 0.9919ms와 65,536바이트였다. 이 수치는 같은 가중치를 계속 쓰는 한 연산의 측정값이다. 다른 행렬로 자주 교체하거나 이미 모델을 HBM에 상주시킨 27B 실행기의 속도는 이 수치로 예측할 수 없다.
- CPU 모의 검사에서는 16비트 저장형의 부호·특수값·반올림 경계, 오류 상태, 잘못된 범위와 배치 중첩 거절을 확인했다. cuBLASLt는 M=17, N=23, K=37, 패딩 3, 배치 3에서 A·B·출력의 저장 순서 8종과 A·B의 전치 4종을 조합한 32건을 검사했다. 기본 시나리오 7건도 포함해 ASan과 UBSan 검사를 통과했다. 실제 카드 비교는 별도의 `test_cuda_lt`로 실행한다.
