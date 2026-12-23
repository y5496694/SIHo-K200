# Qwen3.8 27B GGUF를 K200에서 사용하기

`convert_gguf.py`는 로컬 GGUF에서 K200용 Q4_0 모델을 한 번 만든다. 변환에는 CPU와 로컬 `libggml-base.so`를 사용한다. 추론은 기존 `k200ctl solo 27b` 경로로 실행한다. 사용자 모델과 기존 설치본은 덮어쓰지 않는다. 변환 결과는 별도 경로에 보관한다.

## 준비

저장소 루트에서 `K200_HOME`을 지정한다. 기본값은 `$HOME/k200`이다. 두 변환기 모두 NumPy와 GGUF·GGML 양자화 심볼을 내보내는 `$K200_HOME/dual/build/llama/bin/libggml-base.so`가 필요하다. 다른 위치에 설치한 경우 `--library /절대/경로/libggml-base.so`를 사용한다. 모델, GGML 라이브러리와 초안 파일은 배포에 포함되지 않는다. 변환 후 [27B 실행기](../dense27/README.md)를 별도로 빌드해야 한다.

## 입력 형식

- GGUF v3 단일 파일, 정렬 32바이트, `qwen35` 64층, 임베딩 폭 5,120, FFN 폭 17,408, 어휘 248,320개를 지원한다.
- K200에서 검증한 모델의 `qwen35.*` 필드, `tokenizer.*` 필드 전체를 자료형과 함께 검사한다. 토큰 문자열·병합 규칙·특수 토큰 ID·채팅 템플릿이 다르면 거부한다. 키 순서, 모델 설명, 기존 양자화 방식은 달라도 된다.
- 755개 텐서의 이름과 차원을 하나씩 확인한다. GDN 층은 `attn_qkv_gate.weight`와 `ssm_beta_alpha.weight`가 각각 결합되어 있어야 한다. 일반 어텐션 층은 Q·K·V가 분리되어 있어야 한다. 별도 MTP 가중치, 분할 GGUF, MoE 및 다른 모델 구조는 이 변환기에 넣지 않는다.
- 행렬 402개는 Q4_0·Q5_0·Q8_0·Q4_K·Q5_K·Q6_K·F16·BF16·F32를 읽는다. 이미 Q4_0인 행렬은 그대로 복사하고 나머지는 FP32로 풀어 `quantize_row_q4_0_ref`를 한 번 적용한다. 정규화·합성곱 등 353개 텐서는 F32를 유지하거나 F16·BF16을 F32로 확장한다.
- 양자화되지 않은 GGUF에 버전 필드가 없으면 `general.quantization_version=2`를 추가한다. 출력은 `general.file_type=2`다. 다른 메타데이터를 보존하고 GGML이 계산한 각 텐서의 형식, 크기, 위치를 다시 확인한다.

## 변환 및 실행

프로젝트 루트에서 아래 명령을 사용한다. 첫 명령은 파일과 헤더를 검사하고 예상 출력 크기를 표시한다. 변수 `dst`는 아직 존재하지 않는 경로를 지정한다. 예시 모델은 약 15.15GB의 여유 저장 공간이 필요하다.

```bash
export K200_HOME="${K200_HOME:-$HOME/k200}"
mkdir -p dense_quantize/models
src="$K200_HOME/models/deployment-validation/Qwen3.8-27B-Q4_K_M.gguf"
dst="$PWD/dense_quantize/models/my-q4_0.gguf"
.venv/bin/python -B dense_quantize/convert_gguf.py --source "$src" --inspect
.venv/bin/python -B dense_quantize/convert_gguf.py --source "$src" --destination "$dst"
.venv/bin/python -B dense_quantize/convert_gguf.py --source "$src" --verify-only "$dst"
./k200ctl solo 27b --model "$dst" --chat --mtp 0
```

변환기는 1회에 최대 1,048,576개 값씩 행 단위로 읽는다. 작업 스레드는 기본 4개이며 `--workers 1`부터 `--workers 8`까지 선택할 수 있다. 변환 후 임시 파일을 동기화하고 전체 SHA-256을 다시 확인한 뒤 같은 디렉터리에 새 경로를 만든다. 중간에 다른 파일이 생겨도 교체하지 않는다. `--verify-only`는 새 모델을 만들지 않고 원본의 모든 행을 다시 변환하여 헤더와 데이터 전부를 바이트 단위로 비교한다.

```bash
.venv/bin/python -B dense_quantize/test_gguf.py -v
.venv/bin/python -B dense_quantize/compare_heads.py "$src" dense_quantize/models/Qwen3.8-27B-K200-Q4_0.gguf "$dst"
```

두 번째 명령은 설치본과 새 파일의 `output.weight`를 원본의 출력 행렬에 각각 대조한다. 나머지 754개 텐서는 설치본과 새 파일 간 바이트 일치 여부를 확인한다.

## Q4_K_M 실파일 비교

로컬 `Qwen3.8-27B-Q4_K_M.gguf`에서 Q4_K 행렬 193개와 Q8_0 행렬 209개를 변환했다. F32 텐서 353개는 그대로 복사했다. 변환 전 19,403,678,976바이트에서 변환 후 15,149,081,856바이트로 줄었다. GGUF 헤더는 설치본과 모든 바이트가 일치했다. 작성 후 다시 읽어 SHA-256을 확인하고, 별도 실행에서 원본의 755개 텐서를 모두 재처리해 결과 파일 전체와 바이트 단위로 대조했다. 두 검사 모두 통과했다. 기본 모델을 유지하고 새 파일로 대조했다.

원본 Q4_K_M의 `output.weight`는 Q8_0이다. 이 1,271,398,400개 가중치를 FP32로 풀어 각 결과와 비교했다.

| 원본 Q8_0 대비 지표 | 기존 설치본 | 직접 변환본 |
| --- | ---: | ---: |
| 출력 행렬 RMSE | 0.001256657 | 0.001212324 |
| 출력 행렬 상대 L2 오차 | 9.14146% | 8.81897% |

설치본과 직접 변환본의 나머지 754개 텐서는 바이트 단위로 모두 일치했다. 직접 변환한 출력 행렬의 상대 L2 오차는 기존 대비 약 3.53% 감소했다. 이 결과는 수치 오차 측정이다. 언어 품질과 생성 속도는 별개로 평가해야 한다. 아래 기존 설치본 항목은 Q6_K 출력 행렬을 기준으로 오차를 계산했으므로 기준이 다르다.

- 원본 Q4_K_M SHA-256은 `53c76c79094c8f908c185c12a7b341454be014f18bf43f140c4589890657c8cb`다.
- 직접 변환본 SHA-256은 `68ce2b24f9831981dc3e29056d3caa82685da3ac7ed55cb4dd2f24d626d0b83c`다.

## 기존 설치본의 Q6_K 출력 행렬 변환

결과 파일은 `dense_quantize/models/Qwen3.8-27B-K200-Q4_0.gguf`다.
원본 `~/k200/models/deployment-validation/Qwen3.8-27B-Q4_0-experiment.gguf`는 읽기 전용으로 열었다.
원본에 남아 있던 `output.weight` 하나만 Q6_K에서 Q4_0으로 변환했다.
임베딩, 출력 정규화 가중치와 64개 블록을 포함한 나머지 754개 텐서는 원본과 모든 바이트가 일치한다.
정규화 등 원래 부동소수점인 텐서도 그대로다.

| 항목 | 원본 | 결과 |
| --- | ---: | ---: |
| GGUF 크기 (바이트) | 15,476,864,256 | 15,149,081,856 |
| 출력 행렬 크기 (바이트) | 1,042,944,000 | 715,161,600 |
| 출력 행렬 크기 (MiB) | 994.63 | 682.03 |
| 출력 행렬의 행당 바이트 | 4,200 | 2,880 |

GGUF v3 메타데이터 43개 항목을 유지했다. 모델명은 `Qwen3.8-27B`, 아키텍처는 `qwen35`, `general.file_type`은 원본부터 2다. 데이터 시작 위치는 10,988,800바이트다. 텐서 목록에서 첫 번째 텐서의 자료형과 후속 텐서들의 상대 위치만 바뀌었다. 파일 크기 감소분은 312.60 MiB다. 실제 장치 메모리 사용량에는 실행기의 배열 배치와 추가 버퍼가 영향을 준다.

### 변환과 오차 측정

로컬 llama.cpp의 `~/k200/dual/build/llama/bin/libggml-base.so.0.27.0`을 사용했다.
CPU에서 256행 단위로 `dequantize_row_q6_K`, `quantize_row_q4_0_ref`, `dequantize_row_q4_0`을 호출했다.
원본과 결과를 각각 FP32로 복원하여 248,320행 × 5,120열 전체를 비교했다.

| 측정 항목 | 값 |
| --- | ---: |
| 가중치 수 | 1,271,398,400 |
| 평균 제곱 오차의 제곱근(RMSE) | 0.001233765 |
| 상대 L2 오차 | 8.97093% |
| 최대 절대 오차 | 0.020751953125 |
| 코사인 유사도 | 0.995985857 |

이 수치는 출력 가중치의 변화만 나타낸다. 토큰 순위와 생성 문장이 달라질 수 있다.
이 변환 작업에서 한국어 응답 품질, 퍼플렉서티, K200 처리 속도는 측정하지 않았다.

### 검증과 재생성

프로젝트 루트에서 실행한다. 첫 번째 명령은 독립적으로 작성한 블록 해석 검사, 잘못된 입력과 덮어쓰기 방지 검사, 실제 모델의 일부 행 검사를 수행한다. 두 번째는 원본의 모든 출력 행을 다시 변환해 결과 파일과 비교하고, 나머지 영역을 전부 바이트 단위로 비교한다. 둘 다 K200을 열지 않는다.

```bash
.venv/bin/python dense_quantize/test_requantize.py -v
.venv/bin/python dense_quantize/requantize.py --verify-only
sha256sum -c dense_quantize/SHA256SUMS
```

새 파일을 만들려면 아래와 같이 빈 출력 경로를 지정한다. 기존 파일이 있으면 덮어쓰지 않고 중단한다. 임시 파일에 약 15.15 GB가 필요하다.

```bash
.venv/bin/python dense_quantize/requantize.py --destination dense_quantize/models/new.gguf
```

원본 SHA-256은 `ebc42420f7c419bcb9f8aebf34669c20c6665b3cb86776fb19d173035c9df469`이다.
