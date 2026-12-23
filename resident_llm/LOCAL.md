# 로컬 Hugging Face 언어 모델을 K200에서 실행하기

새 실행기는 `python -m resident_llm.local`입니다. 모델을 내려받거나 Hugging Face 모델 코드, PyTorch 피클, 원격 토크나이저를 불러오지 않습니다. 기존 [소형 모델 실행기](README.md)는 그대로 쓸 수 있습니다.

## 준비와 실행

프로젝트 루트에서 실행합니다. `--model`은 신뢰할 수 있는 **로컬 디렉터리**를 지정합니다. 생략하면 `resident_llm/model`을 사용합니다.

- `config.json`과 `model.safetensors`가 필요합니다. 샤드를 쓸 때는 `model.safetensors.index.json`과 그 안의 `weight_map`에 기록된 파일을 같은 폴더에 놓습니다. FP32, FP16, BF16 가중치를 읽습니다.
- 질문에는 `tokenizer.json`이 필요합니다. 채팅 형식은 `chat_template.jinja` 또는 `tokenizer_config.json`의 기본 템플릿을 사용합니다. 두 파일이 있으면 Jinja 파일을 우선합니다. 특수 토큰 이름은 `tokenizer_config.json`에서 읽습니다.
- `--inspect`는 카드와 토크나이저 없이 설정, 샤드 인덱스, 텐서 이름·자료형·크기와 메모리 계획을 점검합니다. 가중치 본문 전체의 무결성을 검증하지는 않습니다.
- `--dry-run`은 질문도 토큰화하여 입력 길이와 필요한 문맥을 확인합니다. 아래 두 점검 명령은 카드에 접근하지 않습니다.

```bash
.venv/bin/python -B -m resident_llm.local --model resident_llm/model --inspect --context 2048
.venv/bin/python -B -m resident_llm.local --dry-run --tokens 16 \
  --system '한국어로 간결하게 답하세요.' '대한민국의 수도는 어디인가요?'

OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false ./run --timeout 360 -- python -B -m resident_llm.local \
  --devices 0 --tokens 16 --system '한국어로 간결하게 답하세요.' '대한민국의 수도는 어디인가요?' \
  --json --repeats 3
```

`--json`을 빼면 답만 출력합니다. `--stream`은 토큰을 선택할 때마다 완성된 문자열 조각을 출력합니다. `--raw`는 질문에 채팅 서식을 적용하지 않고 `tokenizer.json`의 기본 특수 토큰 처리를 사용합니다. 질문 여러 개로 구성된 대화는 다음 형식의 UTF-8 JSON 파일을 `--messages dialog.json`으로 넘깁니다.

```json
[
  {"role":"system","content":"한국어로 간결하게 답하세요."},
  {"role":"user","content":"서울과 부산은 어느 나라 도시인가요?"},
  {"role":"assistant","content":"대한민국입니다."},
  {"role":"user","content":"두 도시 중 수도는 어디인가요?"}
]
```

시스템 지시문은 `--system`이나 대화 파일에 명시할 수 있습니다. 명시하지 않은 지시문은 모델 템플릿이 결정합니다. 템플릿에서 `enable_thinking`을 지원하면 `--thinking` 또는 `--no-thinking`을 전달할 수 있습니다.

## 모델과 메모리 조건

| `model_type` | 지원하는 구조 |
|---|---|
| `qwen2` | Qwen2.5 포함, Q/K/V 편향, 편향 없는 출력 투영, 전체·슬라이딩 혼합 어텐션 |
| `qwen3` | 헤드별 Q/K RMSNorm, 은닉 크기와 서로 다른 어텐션 폭, 선택적 어텐션 편향, 전체·슬라이딩 혼합 어텐션 |
| `llama` | 선택적 어텐션·MLP 편향, 기본·선형·Llama 3 방식의 RoPE |
| `mistral` | 편향 없는 투영, 전체 또는 고정 폭 슬라이딩 어텐션 |
| `phi` | Phi-1/2 형식, 병렬 어텐션·MLP, LayerNorm, 선택적 Q/K LayerNorm, 부분 RoPE 및 출력 편향 |
| `phi3` | 결합된 `qkv_proj`·`gate_up_proj`, 부분 RoPE, LongRoPE, 전체 또는 고정 폭 슬라이딩 어텐션 |
| `gemma` | 임베딩 배율, 단위값에 오프셋을 더하는 RMSNorm, GELU 게이트 |
| `gemma2` | 전체·슬라이딩 혼합 어텐션, 어텐션과 피드포워드 출력 정규화, 어텐션·최종 점수의 tanh 상한 |
| `gemma3_text` | 텍스트 전용 Gemma 3, 전역·지역별 RoPE 주파수, Q/K 정규화, 혼합 어텐션 |
| `starcoder2` | LayerNorm, 일반 GELU MLP, 선택적 투영 편향 및 슬라이딩 어텐션 |
| `granite` | 밀집형, 임베딩·어텐션·잔차·출력 점수별 배율, 선택적 투영 편향 |

배치 1에서 MHA·GQA·MQA, 가중치를 공유하거나 분리한 입력 임베딩과 출력층을 지원합니다. 회전 위치 임베딩은 두 절반을 회전하는 기본·선형·Llama 3 방식과 아래 장문 설정을 지원합니다. Phi 계열은 회전할 차원 수가 양의 짝수인 경우 부분 회전도 처리합니다.

모델 이름이 같아도 설정과 가중치 구조에 따라 실행 가능 여부가 달라집니다. 동적 NTK 방식, `rope_parameters` 형식, 양방향 어텐션, MoE, 멀티모달 모델, GGUF·GPTQ·AWQ 등 사전 양자화 형식, 어댑터 또는 사용자 코드가 필요한 모델은 지원하지 않습니다. 이 경로는 27B 저비트 실행기와 별개입니다.

### 장문 위치 인코딩

`config.json`에 있는 `rope_theta`와 `rope_scaling`을 읽습니다. `--inspect --context N`으로 설정과 메모리를 점검할 수 있습니다. `N`의 상한은 모델의 `max_position_embeddings`이며 배율을 한 번 더 곱해 늘리지 않습니다.

- **정적 YaRN**은 Qwen2·Qwen3 등에서 `rope_type` 또는 `type`이 `yarn`이고 `factor`가 1 이상인 설정에 적용합니다. `original_max_position_embeddings`는 `rope_scaling` 안에서 읽고 생략 시 모델의 최대 길이를 사용합니다. `beta_fast`, `beta_slow`, `truncate`로 주파수 전환 구간을 정합니다. `attention_factor`가 명시되면 이를 우선하고, 그 밖에는 `mscale`과 `mscale_all_dim` 또는 기본 배율을 사용합니다. Gemma 3의 지역 어텐션은 기존 지역 주파수를 유지합니다.
- **Phi-3 LongRoPE**는 최상위 `original_max_position_embeddings`를 전환 기준으로 사용합니다. 생략 시 4,096입니다. `rope_scaling`에 있는 `short_factor`와 `long_factor`는 모두 회전 차원의 절반 길이인 양수 배열이어야 합니다. Phi-3에서 이 두 배열을 지정한 과거 `type` 값 `su`와 `yarn`도 LongRoPE로 해석합니다.
- 첫 입력부터 전환 기준을 넘으면 모든 청크에 장문 표를 사용합니다. 생성 중 처음 기준을 넘을 때만 앞서 확정한 ID를 한 번 더 보내고 K200에서 KV를 다시 계산합니다. 이때 대기 시간이 길어질 수 있습니다. `runs[].replayed_tokens`에 다시 계산한 개수를 표시하며, 전송량 검증에도 포함합니다. `--context`로 크게 예약해도 실제 입력 길이가 짧으면 단문 표를 씁니다.

### 장치 배치

- `--devices auto`는 먼저 PD0 한 곳에 배치하고, 추정치가 예산을 넘으면 PD0과 PD1로 나눕니다. `0`, `1`, `0,1`, `1,0`을 명시할 수도 있습니다. 두 PD를 쓰면 각 PD에 최소 한 층씩 배치합니다. 자동 분할은 둘 중 큰 메모리 추정치를 최소화합니다. `--split N`은 첫 PD에 앞 N개 층을 둡니다. 두 단계는 순서대로 실행합니다.
- 기본 `--pack`은 K200에서 선형 가중치를 한 번 INT16으로 변환합니다. 입력 임베딩과 KV는 FP32입니다. `--no-pack`은 가중치 패킹을 끄며 출력층은 `--pack-head`와 `--no-pack-head`로 따로 조절합니다. 패킹 여부와 관계없이 XDNN 연산의 내부 정밀도에 따라 기준값과 생성 결과가 달라질 수 있습니다.
- 단일 장치 텐서는 최대 1 GiB입니다. 큰 어휘 행렬은 입력 쪽은 열, 출력 쪽은 행으로 나누어 준비합니다. 입력 임베딩 전체가 첫 PD에 들어가야 합니다. 한 PD에서 비패킹 공유 출력층은 입력 임베딩을 재사용합니다.
- `--context`는 위치 수입니다. `--inspect`의 기본값은 모델 상한과 2048 중 작은 값입니다. 실제 생성과 `--dry-run`에서는 입력 길이 + `--tokens` − 1입니다. 마지막 생성 토큰은 다시 입력하지 않습니다. `--chunk`는 프롬프트 처리 단위로 1~128입니다.
- `layout.stages[].estimated_peak`는 가중치, 위치 표, KV, 준비·추론 작업 공간과 여유분을 합산한 추정치입니다. 각 PD의 네이티브 할당 한도 6,656 MiB를 넘으면 실행 전에 거부합니다. 실제 여유 메모리, 할당 단편화나 커널 제한까지 보장하지는 않습니다.

### 긴 입력과 KV 캐시

전체 어텐션 층은 장치에서 이전 KV에 새 블록을 이어 붙입니다. 슬라이딩 층은 모델 설정의 창 크기 W에 따라 다음 블록을 위해 과거 위치를 최대 W−1개만 보관합니다. 위치 인덱스는 전체 입력 기준으로 유지합니다. 창을 채운 뒤에는 같은 크기의 블록에 대해 장치에서 만든 마스크를 재사용합니다. 입력이 한 토큰이면 별도 마스크를 만들지 않습니다.

예를 들어 KV 헤드 8개, 헤드당 128차원, 문맥 32,768개일 때 한 층의 FP32 KV 예산은 전체 어텐션에서 256 MiB입니다. 창이 4,096인 층은 약 32 MiB를 보관합니다. 청크가 128이면 한 블록의 점수 계산에 사용하는 열은 최대 4,223개입니다. 이 값들은 수식으로 계산한 캐시와 점수 폭이며 실제 총 사용량에는 임시 버퍼와 위치 표 등이 추가됩니다.

`--inspect` 결과의 `config.sliding_layers`는 0부터 시작하는 층 번호입니다. `layout.stages`에서 각 PD의 슬라이딩 층 수(`sliding_layers`), 최대 어텐션 폭(`attention_columns`), KV 바이트(`kv`)를 확인할 수 있습니다. Qwen의 `use_sliding_window: false`는 설정 파일에 창 크기가 남아 있어도 전체 어텐션을 유지합니다. 모델에 없는 슬라이딩 창을 강제로 적용하지 않습니다.

## 추론과 측정

모델 파일 읽기, QKV와 게이트 가중치 결합, 회전 위치 표 준비, 토큰화와 문자열 복원은 호스트가 담당합니다. 임베딩 조회, 마스크 생성, 어텐션, 정규화, 피드포워드, 어휘 투영, 최대 점수 토큰 선택은 K200에서 수행합니다. 미지원 장치 연산은 오류로 종료합니다. 한 질문씩 최대 점수 토큰을 고릅니다. `generation_config.json`에서는 종료 토큰 ID만 우선 적용하며 샘플링, 반복 페널티, 빔 탐색은 적용하지 않습니다.

`--tokens`에는 종료 토큰도 포함됩니다. `--repeats N`은 준비한 가중치를 유지하고 매회 KV를 비워 같은 질문에 다시 답합니다. 출력 JSON의 `identical`은 반복 간 생성 ID와 종료 ID의 일치 여부입니다.

| 필드 | 의미 |
|---|---|
| `setup_s` | 장치 열기부터 가중치와 상수의 전송·준비 완료까지 |
| `runs[].first_token_s` | 준비된 입력 ID부터 첫 토큰 선택까지 |
| `runs[].post_first_tps` | 첫 답변 토큰 이후 마지막 답변 토큰까지 초당 선택한 토큰 수. 종료 ID 제외, 답변이 2토큰 미만이면 null |
| `median_first_token_s`, `median_post_first_tps` | 반복 중앙값. 처리량은 null인 시행을 제외 |
| `inference_transfers` | 장치 준비 후 호스트 전송이 입력 ID당 4바이트, 선택 ID당 8바이트인지 확인한 결과 |

두 PD 구성에서는 첫 PD에서 마지막 PD로 입력 ID당 은닉 크기 × 4바이트가 추가로 이동합니다. 마지막 PD에서 어휘 투영까지 마치므로 중간 은닉 값이 호스트로 돌아오지 않습니다. 전송량이 예상과 다르면 실패합니다.

## 다운로드 없는 검증

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -B -m unittest -v \
  resident_llm.test_local resident_llm.test_graph
```

테스트는 위 11가지 구조의 소형 모델을 고정 시드로 초기화하고 단일 파일과 샤드로 저장합니다. 한 단계와 두 단계, 분할 임베딩, 공유 출력층, KV 캐시를 모의 장치에서 확인합니다. 전체 입력과 분할 입력의 어휘 점수를 각각 Transformers의 전체·캐시 순전파와 대조합니다. 슬라이딩 창 경계, 한 토큰씩 생성할 때의 캐시 길이, 반복 입력의 마스크 재사용도 확인합니다. FP16·BF16 파일은 저장된 가중치의 값을 FP32로 확장해 비교합니다. 절대 및 상대 허용 오차는 각각 0.00002입니다. 모의 장치는 패킹에 따른 양자화 오차를 재현하지 않습니다.

`test_long_mistral_prefill`은 2층 Mistral에 1,024개 토큰을 32개씩 입력합니다. 창이 64일 때 각 블록에서 계산한 점수의 열 수는 32, 64, 이후 95로 유지됐습니다. 32개 블록을 처리하면서 삼각 마스크는 총 4회 만들었습니다. 모의 장치의 전체 어휘 점수와 Transformers 전체 입력 결과의 최대 절대 오차는 약 5.36×10⁻⁷이었습니다. 이 검사는 계산 범위와 수치 일치 여부를 확인하며 K200 지연 시간을 측정하지 않습니다.

### YaRN과 LongRoPE 재현

[장문용 기준 벡터](rope_reference.json)는 기존 11개 구조의 기준과 구분해 관리합니다. [재현 도구](rope_examples.py)는 Qwen2·Qwen3의 정적 YaRN과 Phi-3의 단문·경계 통과·장문을 검사합니다. 128위치로 축소한 무작위 모델의 전체 입력과 각 생성 시점에서 FP32 어휘 점수를 비교했습니다. 모의 장치와 Transformers 4.57.6의 전체 순전파 사이 최대 절대 오차는 1.55×10⁻⁶ 이내였습니다.

```bash
set -euo pipefail
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
mkdir -p resident_llm/build
out=$(mktemp -d resident_llm/build/rope-check-XXXXXX)
.venv/bin/python -B -m resident_llm.rope_examples prepare "$out/models" > "$out/cases.tsv"
for pd in 0 1; do
    while IFS=$'\t' read -r key family prompt; do
        taskset -c 3 ./run --timeout 120 -- python -B -m resident_llm.local \
            --model "$out/models/$family" --devices "$pd" --chunk 8 --context 128 \
            --tokens 8 --repeats 2 --json "$prompt" </dev/null > "$out/$key-$pd.json"
    done < "$out/cases.tsv"
done
.venv/bin/python -B -m resident_llm.rope_examples check --require-pd 0 --require-pd 1 "$out"/*.json
```

[위치표 준비 벤치마크](bench_rope.py)는 모델과 장치 없이 실행합니다. FP32 128차원에서 각 9회씩 번갈아 실행한 중앙값은 32,768위치에서 43.40→30.65ms, 131,072위치에서 187.74→123.50ms였습니다. 두 경우 모두 기존 표와 비트가 일치했습니다. 최종 표에 직접 쓰면서 각도와 코사인 계산의 임시 저장량을 합계 4MiB 이하로 제한했습니다. 이 수치는 시작 시 호스트의 상수 준비 시간만 측정합니다.

```bash
taskset -c 5 .venv/bin/python -B -m resident_llm.bench_rope
```

### 기존 11개 구조 재현

[고정 기준](local_reference.json)은 Transformers 4.57.6과 PyTorch 2.10.0+cpu의 전체 입력 순전파로 계산했습니다. 무작위 파라미터를 쓰는 시험이므로 생성 문장의 품질은 평가하지 않습니다. 실기에서 11개 구조를 순차 대조하려면 PD별로 새 디렉터리를 지정합니다. [검증 스크립트](check_local_examples.sh)가 기준을 재생성해 저장된 값과 비교한 뒤 각 장치 호출을 별도의 `./run`으로 실행합니다. 각 호출에서 8개 생성 ID와 종료 ID, 전송량을 검사합니다.

```bash
folder=$(mktemp -d)
bash resident_llm/check_local_examples.sh "$folder/first" 0
bash resident_llm/check_local_examples.sh "$folder/second" 1
.venv/bin/python -B -m resident_llm.local_check --require-pd 0 --require-pd 1 \
  "$folder/first"/*-pd0.json "$folder/second"/*-pd1.json
```

한 구조만 확인하거나 두 PD를 함께 쓸 때는 아래처럼 실행합니다. 처음 두 명령은 K200을 사용하지 않습니다.

```bash
folder="$(mktemp -d)/checkpoints"
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 .venv/bin/python -B -m resident_llm.local_examples "$folder" --families phi3
./run --timeout 120 -- python -B -m resident_llm.local --model "$folder/phi3" \
  '한국어 17 217 108 55 40 64 78 9 21 36 20' --devices 0,1 --chunk 6 --tokens 8 --json > "$folder/output.json"
.venv/bin/python -B -m resident_llm.local_check "$folder/output.json"
```

## K200 실기 결과

### YaRN과 LongRoPE 대조

2026년 12월 22일 K200 한 장에서 PD0과 PD1을 따로 선택해 다섯 사례를 각각 두 번 실행했습니다. 모든 사례에서 가중치와 위치표를 한 번 준비한 뒤 KV를 초기화해 반복했습니다. **20회에서 선택한 160개 ID가 모두 [Transformers 기준](rope_reference.json)과 일치**했습니다. 장치 기록에서도 각 실행에 지정한 PD만 작업했고, 종료 후 양쪽의 사용 메모리가 0MiB로 돌아왔으며 리셋 횟수는 변하지 않았습니다.

표의 시간은 각 PD에서 두 번 측정한 중앙값입니다. 첫 입력 ID를 보낸 뒤 8개 ID를 선택하고 동기화하기까지의 시간으로, 모델 준비는 제외했습니다. 전송량은 한 번 실행할 때 호스트가 보낸 입력 ID 기준입니다.

| 모델 및 조건 | 입력 토큰 | 다시 계산한 토큰 | 호스트 → 카드 | PD0 전체 시간 | PD1 전체 시간 |
|---|---:|---:|---:|---:|---:|
| Qwen2 YaRN | 69 | 0 | 304 B | 17.614 ms | 18.178 ms |
| Qwen3 YaRN | 69 | 0 | 304 B | 21.385 ms | 21.796 ms |
| Phi-3 LongRoPE 단문 | 9 | 0 | 64 B | 9.602 ms | 9.980 ms |
| Phi-3 LongRoPE 생성 중 경계 통과 | 15 | 18 | 160 B | 13.983 ms | 14.110 ms |
| Phi-3 LongRoPE 장문 | 69 | 0 | 304 B | 20.050 ms | 18.981 ms |

경계를 통과한 경우 입력 15개, 후속 입력 7개와 다시 계산한 18개를 합해 ID 40개를 보냈습니다. 69토큰 입력에는 첫 청크부터 장문 표를 사용해 재계산이 없었습니다. 20회의 추론 전송량은 호스트에서 카드로 4,544바이트, 카드에서 호스트로 1,280바이트였습니다. 두 PD 사이의 전송은 없었습니다. 이 결과는 은닉 크기 128, 3층, 최대 128위치, 청크 8, INT16 패킹을 사용한 소형 임의 가중치에서 얻었습니다. 실제 대형 모델의 장문 처리 시간과 품질은 별도 측정이 필요합니다.

```bash
.venv/bin/python -B -m resident_llm.rope_examples check --require-pd 0 --require-pd 1 results/pm-rope-*.jsonl
```

### 구조별 소형 모델 대조

2026년 12월 22일, 위 11종의 고정 시드 모델을 PD0과 PD1에서 각각 한 번씩 실행했습니다. 모든 모델은 은닉 크기 128, 3층, 어휘 256개인 시험용 모델입니다. 입력 15개, 청크 6, 선형층·출력층 INT16 패킹으로 실행한 **22건 모두**에서 생성한 8개 ID와 종료 여부가 [기준](local_reference.json)에 일치했습니다. 선택한 176개 토큰 중 불일치는 0개였습니다.

매번 입력 및 재입력 ID 22개를 전송한 88바이트와 선택 결과 8개를 받은 64바이트가 기록됐습니다. 각 실행은 하나의 PD만 사용했고 PD 간 전송은 없었습니다. 아래 수치는 1회 측정한 첫 토큰 시간입니다. 링크에서 원본 JSON을 확인할 수 있습니다. 모델 준비 시간은 제외했습니다. 대형 모델 성능과 생성 품질은 이 시험으로 판단할 수 없습니다.

| 모델 | PD0 첫 토큰 | PD1 첫 토큰 |
|---|---:|---:|
| Qwen2 | 4.36 ms | 4.49 ms |
| Qwen3 | 5.19 ms | 5.22 ms |
| Llama | 4.52 ms | 4.64 ms |
| Mistral | 4.80 ms | 4.98 ms |
| Phi | 4.67 ms | 4.75 ms |
| Phi-3 | 5.41 ms | 5.52 ms |
| Gemma | 4.48 ms | 4.46 ms |
| Gemma 2 | 5.51 ms | 5.50 ms |
| Gemma 3 텍스트 | 6.04 ms | 6.52 ms |
| StarCoder2 | 4.58 ms | 4.55 ms |
| Granite | 4.95 ms | 4.98 ms |

다음 명령으로 저장된 22건의 토큰과 전송량을 다시 검증할 수 있습니다.

```bash
.venv/bin/python -B -m resident_llm.local_check --require-pd 0 --require-pd 1 results/pm-local-*.jsonl
```

### Qwen2.5-0.5B-Instruct 한국어 질의응답

위의 한국어 수도 질문에 대해 로컬 Qwen2.5-0.5B-Instruct가 세 설정 모두 “대한민국의 수도는 서울입니다.”라고 답했습니다. 설정마다 3회 실행했으며 36개 입력 토큰에서 선택한 답변 ID 10개와 종료 ID 151645가 [기준 기록](cpu-check.json)과 모두 일치했습니다. 아래 첫 토큰 시간과 이후 처리량은 각 3회의 중앙값입니다. 입력 준비, 모델 로드 및 장치 초기화는 포함하지 않습니다.

| 설정 및 원본 기록 | 첫 토큰 | 이후 토큰/초 | 장치 버퍼 최대 사용량 |
|---|---:|---:|---:|
| PD0 패킹 | 27.47 ms | 63.67 | 1,486.73 MiB |
| PD0→PD1 패킹, 앞 16층 후 8층, 입력 13개씩 | 43.79 ms | 63.36 | 999.47 / 778.97 MiB |
| PD1 비패킹 | 45.28 ms | 30.30 | 1,892.93 MiB |

한 번당 입력 및 후속 ID 46개를 보낸 184바이트와 선택 ID 11개를 받은 88바이트가 측정됐습니다. 두 단계에서는 한 번당 PD 사이에 164,864바이트가 이동했습니다. 표의 메모리는 네이티브 할당기의 활성 버퍼 최고점 `peak_bytes`입니다. 재사용 대기 중인 할당까지 포함한 `peak_reserved_bytes`는 더 클 수 있습니다. 이 비교에는 PD 번호와 입력 분할 설정의 차이도 있습니다. 장문 또는 다른 모델에는 별도 측정이 필요합니다.

추가로 Qwen2 단일 파일, Qwen3 6개 샤드, Llama 5개 샤드의 무작위 소형 모델을 각각 두 PD에서 3회 실행했습니다. 세 모델 모두 `--chunk 6`에서 8개 생성 ID가 해당 PyTorch 기준과 매번 일치했습니다. 이 결과는 각 구조의 연산과 캐시를 검증한 것으로, 대형 모델의 속도나 대화 품질을 나타내지 않습니다.
