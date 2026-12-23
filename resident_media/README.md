# K200 HBM에 중간 텐서를 유지하는 이미지·영상 추론

이 경로의 신경망 연산은 K200에서 실행합니다. 기본 모델은 [DreamShaper 8](https://huggingface.co/Lykon/dreamshaper-8)이며 영상에는 [AnimateDiff-Lightning 4단계](https://huggingface.co/ByteDance/AnimateDiff-Lightning)를 추가합니다. 기본 모델 파일은 `media/`와 같은 로컬 캐시에서 읽습니다. 호환되는 구성 요소의 가중치를 직접 지정할 수도 있습니다.

프로젝트 최상위 폴더에서 드라이버를 로드하고 `native/build-resident`로 장치 모듈을 빌드한 뒤 실행하세요. 처음 모델을 내려받을 때는 `--offline`을 생략하세요.

```bash
./run -- python -m resident_media image --offline --pack \
  --prompt 'a red sailboat on a blue mountain lake, bold vintage poster' \
  --width 320 --height 320 --steps 16 --output results/resident-boat.png

./run -- python -m resident_media video --offline \
  --prompt 'Ocean waves breaking on a sunset beach, foamy white water' \
  --width 256 --height 256 --frames 6 --fps 6 --output results/resident-sea.mp4
```

- 가로와 세로는 64의 배수여야 합니다. 영상 길이는 2~32프레임입니다. 파일은 덮어쓰지 않습니다.
- 기본 해상도는 256×256입니다. 이미지의 기본값은 16스텝, 영상은 6프레임과 초당 6프레임입니다. CLIP과 기본 VAE 장치는 PD 0입니다. `--denoiser-device 1`만 추가하면 U-Net을 다른 PD로 옮겨 각 단계를 순차 실행합니다.
- **이미지 병렬 처리**는 가로·세로가 각각 320 이상, 스텝 수가 12 이상, 가이던스 강도가 1 초과이고 `--device`와 `--denoiser-device`를 모두 생략했을 때 자동으로 켜집니다. 다른 설정에서도 강도가 1을 넘으면 `--parallel-cfg`로 병렬 처리를 켤 수 있습니다. 끄려면 `--no-parallel-cfg`를 지정합니다.
- 이미지 병렬 처리 시 기본 장치 배치에서 PD 0은 네거티브 프롬프트, PD 1은 입력 프롬프트의 노이즈를 각각 예측합니다. 네거티브 프롬프트는 기본으로 빈 문자열입니다. 가중치는 장치 사이에서 한 번 복사합니다. 각 스텝마다 잠재 텐서와 노이즈 예측을 장치 사이에서 직접 교환합니다. 두 큐에 번갈아 연산을 제출하고 예측을 합칠 때 동기화합니다.
- **영상 디코딩**은 `--device`와 `--denoiser-device`를 모두 생략하면 기본적으로 두 PD에서 프레임을 두 장씩 복원합니다. 장치를 직접 지정하면 기본적으로 한 PD를 사용합니다. `--parallel-vae`와 `--no-parallel-vae`로 병렬 처리를 켜거나 끌 수 있습니다. 홀수 길이의 마지막 프레임은 첫 번째 PD가 처리합니다. 시간축 어텐션은 두 모드 모두 모든 프레임을 함께 계산합니다.
- 기본값 `--pack`은 합성곱과 선형 계층 가중치를 HBM에서 INT16으로 변환해 저장합니다. 저장 방식을 비교하려면 `--no-pack`을 지정합니다. `--score-mb 32`는 어텐션 점수 버퍼 하나의 목표 크기입니다. 큰 행렬은 쿼리 방향으로 나눕니다. 메모리가 부족하면 먼저 해상도와 프레임 수를 낮추세요.
- `--guidance`의 이미지 기본값은 7.5입니다. 1로 지정하면 프롬프트만 한 번 평가합니다. 영상에는 4단계 Euler 스케줄과 강도 1이 적용됩니다.
- 모델 생성 후 별도의 이미지 안전성 분류기를 실행하지 않습니다. 신경망 계산이나 장치 간 복사가 실패하면 CPU 대체 없이 중단합니다.

## 로컬 SD 1.5 가중치와 LoRA

이미지와 영상 모두 `--checkpoint`로 CompVis LDM 형식의 단일 `.safetensors` 파일을 지정할 수 있습니다. [단일 파일 로더](ldm.py)가 CLIP, 2D U-Net과 VAE 전체를 읽습니다. 별도 파일을 지정한 구성 요소는 단일 파일을 검증한 후 교체합니다. 마지막으로 LoRA를 적용합니다.

```bash
./k200ctl solo image --offline --width 320 --height 320 \
  --prompt 'A red sailboat at sunrise, snow-capped mountains, travel poster' \
  --checkpoint "$HOME/models/sd15.safetensors" \
  --lora "$HOME/models/poster.safetensors" --lora-scale 0.75 \
  --output lora-poster.png
```

- 가중치는 FP16, BF16 또는 FP32입니다. BF16 입력은 호스트에서 FP32로 변환해 전송합니다. `--pack`의 INT16 변환은 K200에서 수행합니다.
- U-Net의 입력 채널은 4개이고 CLIP 은닉 차원은 768입니다. 기본 모델의 구조, 토크나이저, 스케줄과 VAE 배율을 유지합니다. `--offline`에서는 해당 설정과 토크나이저, 지정하지 않은 구성 요소의 기본 가중치, 영상용 모션 어댑터가 로컬 캐시에 있어야 합니다.
- 단일 파일은 여분의 EMA 가중치를 제거한 SD 1.5 구조여야 합니다. 선택 항목으로 CLIP 위치 ID 0~76과 `model_ema.decay`, `model_ema.num_updates` 스칼라를 허용합니다. 가중치가 빠졌거나 예상하지 않은 텐서가 있으면 장치를 열기 전에 중단합니다. SDXL, SD 2, 9채널 인페인팅 모델, 분할 인덱스와 pickle 파일은 지원하지 않습니다. 메모리에 매핑된 원본 파일은 실행 중 바꾸지 마세요.

### 구성 요소별 파일

이미지와 영상 모두 `--unet-weights`, `--vae-weights`, `--text-weights` 중 필요한 옵션만 사용합니다. 로컬 캐시에 준비한 세 구성 요소를 직접 지정하려면 다음과 같이 실행합니다.

```bash
base="$HOME/.cache/huggingface/hub/models--Lykon--dreamshaper-8/snapshots/a7e52b98680b1ba8ff7bce97c7f9f2e2e5337917"
./k200ctl solo image --offline --width 320 --height 320 \
  --prompt 'A red sailboat at sunrise, snow-capped mountains, travel poster' \
  --unet-weights "$base/unet/diffusion_pytorch_model.fp16.safetensors" \
  --vae-weights "$base/vae/diffusion_pytorch_model.fp16.safetensors" \
  --text-weights "$base/text_encoder/model.fp16.safetensors" \
  --output local-poster.png
```

각 파일은 해당 구성 요소의 전체 가중치를 담은 Diffusers 형식의 `.safetensors`여야 합니다. [로더](checkpoint.py)가 장치를 열기 전에 모든 텐서의 이름, 크기와 자료형을 확인합니다. 영상도 2D U-Net 파일을 지정합니다. 로더가 2D 모델의 구성을 확인한 후 고정된 모션 어댑터를 추가합니다.

### LoRA 적용

`--lora`는 기본 모델에도 단독으로 쓸 수 있습니다. 여러 파일을 지정하면 입력 순서로 적용합니다. `--lora-scale`은 기본값이 1이고 한 번만 지정하면 전체 파일에 적용합니다. 파일마다 다른 값은 `--lora a.safetensors --lora b.safetensors --lora-scale 0.7 --lora-scale 0.3`처럼 순서대로 지정합니다. 0은 유효성 검사만 하고 병합을 생략합니다.

[LoRA 로더](lora.py)는 CLIP과 U-Net 공간 계층에 있는 선형 변환과 일반 합성곱을 지원합니다. 합성곱은 하향 투영의 커널이 원본과 같고 상향 투영이 1×1인 경우에 적용합니다.

| 형식 | 대상 계층의 이름 예시 | 하향·상향 투영 접미사 |
|---|---|---|
| Kohya | `lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q`, `lora_te_text_model_encoder_layers_0_self_attn_q_proj` | `.lora_down.weight`, `.lora_up.weight` |
| Diffusers·PEFT | `unet.down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q`, `text_encoder.text_model.encoder.layers.0.self_attn.q_proj` | `.lora_A.weight`, `.lora_B.weight` 또는 `.lora.down.weight`, `.lora.up.weight` |

K200이 가중치를 준비할 때 `W + s × (up @ down)`을 계산하고 결과를 한 번 패킹합니다. 계층의 `.alpha` 스칼라가 있으면 `s = scale × alpha / rank`를 사용합니다. 없으면 `s = scale`입니다. 별도 `adapter_config.json`은 읽지 않으므로 필요한 경우 `--lora-scale`에 학습 시 배율을 반영하세요. `--next`와 `--pack`을 함께 사용하면 병합한 가중치를 재사용합니다. 모션·VAE 계층, DoRA, 중간 행렬이 필요한 어댑터와 알 수 없는 키는 거절합니다.

결과 JSON에서 `local_checkpoint`는 단일 파일 사용 여부이고 `local_weights`는 별도 파일로 지정한 구성 요소 이름입니다. `lora`에는 파일별 배율, 계층 수와 최대 랭크를 기록합니다. `base`와 `base_revision`은 구조의 출처입니다. 모델 경로와 해시는 기록하지 않으므로 비교할 때 파일과 프롬프트가 일치하는지 확인하세요.

### 오프라인 재현

첫 번째 검사는 소형 모델로 수치와 예외 처리를 확인합니다. 두 번째 검사는 캐시된 DreamShaper 8의 텐서 1,130개를 설치된 Diffusers의 LDM 변환 결과와 대조합니다. 두 명령 모두 카드 없이 실행할 수 있습니다.

```bash
.venv/bin/python -B -m unittest -v resident_media.test_graph
.venv/bin/python -B -m resident_media.check_ldm
```

검사용 파일도 만들려면 다음처럼 새 경로를 지정하세요. `--fixture`는 약 2.13GB의 단일 파일을 만든 후 다시 로드해 원본과 바이트별로 비교합니다. `--adapter-fixture`는 CLIP과 U-Net 한 계층씩에 합성 난수 행렬을 넣은 랭크 64의 연산 검사용 파일을 만듭니다. 시각적 스타일을 학습한 파일은 별도로 준비하세요.

```bash
mkdir -p resident_media/build
tmp=$(mktemp -d "$PWD/resident_media/build/check.XXXXXX")
.venv/bin/python -B -m resident_media.check_ldm \
  --fixture "$tmp/sd15.safetensors" --adapter-fixture "$tmp/adapter.safetensors"
```

### 단일 파일 실측과 LoRA 대조 방법

오프라인 대조에서 CLIP 196개, U-Net 686개, VAE 248개가 전부 일치했습니다. 단일 파일 크기는 2,132,625,150바이트였습니다. K200에서 같은 프롬프트와 시드 42로 만든 기본 이미지와 단일 파일 이미지는 PNG의 SHA-256까지 일치했습니다. 전체 실행 시간은 각각 4.829초와 4.861초였습니다.

위에서 만든 파일로 K200 출력을 대조하려면 같은 셸에서 다음을 실행합니다. 검사용 어댑터는 두 행렬 쌍에 `alpha=32`를 지정합니다. 이 예시에서 `--lora-scale 1`을 적용하면 병합 배율은 0.5입니다.

K200에서 배율 0으로 실행한 PNG는 기본 출력과 바이트까지 일치했습니다. 배율 1에서는 PD 0에 선형 연산과 전치, 배율 적용, 덧셈이 각각 두 번 추가됐습니다. 노이즈 제거 중 호스트 전송과 읽기는 0회였습니다. 출력 RGB의 평균 절대 차이는 6.62였습니다. 이 비교는 합성 행렬의 적용 여부를 확인하며 특정 LoRA의 화질을 평가하지는 않습니다.

```bash
render_k200_sd15_test() (
  set -o noclobber
  local name="$1"
  shift
  ./k200ctl solo image --offline --width 320 --height 320 --seed 42 \
    --prompt 'A red sailboat at sunrise, snow-capped mountains, travel poster' \
    --output "$tmp/$name.png" "$@" > "$tmp/$name.json"
)
render_k200_sd15_test base
render_k200_sd15_test ldm --checkpoint "$tmp/sd15.safetensors"
render_k200_sd15_test lora --lora "$tmp/adapter.safetensors"
render_k200_sd15_test lora0 --lora "$tmp/adapter.safetensors" --lora-scale 0
.venv/bin/python -B -m resident_media.compare "$tmp/base.json" \
  "$tmp/ldm.json" "$tmp/lora.json" "$tmp/lora0.json"
```

## 영상 U-Net 병렬 처리와 이미지 옵션

```bash
./k200ctl solo video --offline --width 384 --height 256 --frames 12 --fps 6 \
  --prompt 'Ocean waves rolling onto a golden beach at sunset' \
  --parallel-video --head-tiles --output waves.mp4

./k200ctl solo image --offline --width 320 --height 320 --steps 16 \
  --prompt 'A red sailboat at sunrise, snow-capped mountains, travel poster' \
  --negative-prompt 'text, watermark' --output poster.png
```

- **영상 노이즈 제거**에서 `--parallel-video`를 켜면 두 PD에 U-Net 가중치를 보관합니다. 합성곱과 공간 어텐션은 프레임을 나눠 처리합니다. 모션 블록에서는 첫 PD가 모든 프레임에 걸쳐 정규화합니다. 이후 각 PD는 화면의 절반에 해당하는 위치에서 전체 시간축을 한 번에 처리합니다. 다음 공간 연산에 필요한 픽셀은 두 PD가 직접 교환합니다. 이때 호스트로 중간 텐서를 보내지 않습니다.
- **영상 텍스트 공유**는 `--shared-text`로 켭니다. 같은 프롬프트를 쓰는 프레임들이 각 PD에서 U-Net 교차 어텐션의 텍스트 키·값을 한 벌만 유지합니다. 각 픽셀의 쿼리는 원래의 모든 텍스트 토큰에 대해 독립적으로 정규화됩니다. `timings.loop_text_kv_bytes`는 노이즈 제거가 끝날 때 각 PD에 저장된 텍스트 키·값의 총 바이트 수입니다. 전체 HBM 최댓값은 `k200`의 PD별 `peak_bytes`와 `peak_reserved_bytes`에서 확인하세요.
- **홀수 프레임**은 두 번째 PD에서 마지막 프레임 한 장을 덧붙여 공간 연산의 크기를 맞춥니다. 이 여분은 시간축 정규화와 시간축 어텐션에 들어가기 전에 제거하고, 최종 디코딩에서도 제외합니다. 공간 위치가 홀수일 때는 시간축 정규화 후 마지막 위치 하나를 복제하고 모션 블록의 출력을 더하기 전에 잘라냅니다.
- 영상 병렬 처리에는 두 번째 PD의 가중치 저장 공간과 장치 간 전송 시간이 추가로 필요합니다. 짧은 클립에서는 속도 이득이 작을 수 있습니다. 두 PD를 직접 지정할 때는 `--device 0 --denoiser-device 1`처럼 서로 다른 번호를 사용하세요. 프레임 복원도 두 PD로 분산하려면 `--parallel-vae`를 따로 지정하세요. PD 번호를 생략하면 영상의 병렬 복원이 기본으로 켜집니다.
- **어텐션 점수 버퍼**를 줄이려면 `--score-mb`를 조절합니다. 이미지와 영상 모두 `--head-tiles`를 지정하면 큰 U-Net 자기 어텐션에서 256바이트 정렬 조건을 만족하는 헤드를 먼저 나눕니다. 한 헤드의 모든 키는 유지하며, 필요하면 쿼리 행도 나눕니다. `timings.loop_head_blocks`는 이 방식으로 계산한 블록 수입니다. 병렬 처리 시 양쪽이 함께 계산한 블록을 하나로 셉니다.
- **이미지 네거티브 프롬프트**는 `--guidance`가 1보다 클 때만 지정합니다. 예를 들어 `--negative-prompt 'text, watermark'`로 이미지의 글자와 워터마크가 나타날 가능성을 낮추도록 유도할 수 있습니다. `--next`를 쓰면 같은 네거티브 프롬프트를 공유합니다. JSON에는 사용 여부만 기록합니다.

`--parallel-video`, `--shared-text`와 `--head-tiles`는 기본으로 꺼져 있습니다. 이 옵션은 행렬 연산이 처리하는 묶음 크기를 바꿉니다. INT16 변환과 반올림 때문에 같은 시드에서도 픽셀 값이 달라질 수 있습니다.

JSON의 `parallel_video`, `parallel_vae`, `parallel_cfg`, `shared_text`, `head_tiles`, `negative_prompt`는 각 옵션의 적용 여부입니다. `score_mb`는 어텐션 점수 버퍼의 목표 크기입니다. 이전 실행 기록에는 일부 필드가 없습니다. 다음 명령으로 카드 없이 각 모드의 옵션을 확인할 수 있습니다.

```bash
.venv/bin/python -B -m resident_media image --help
.venv/bin/python -B -m resident_media video --help
```

### 12월 22일 실측

K200 한 장에서 위에 적은 장면과 시드 42를 사용해 설정당 한 번씩 생성했습니다. 비교용 이미지는 네거티브 프롬프트를 비웠습니다. 영상은 384×256, 12프레임, 이미지 크기는 320×320입니다. 전체 시간은 `timings.total_s`로, 모델 파일을 여는 시간과 최종 인코딩은 제외합니다. 이미지와 영상의 노이즈 제거 도중 호스트로 읽거나 전송한 횟수는 모두 0이었습니다.

| 설정 | 노이즈 제거 | 전체 | 기본 출력과의 RGB 평균 절대 차이 |
|---|---:|---:|---:|
| 영상 기본 | 8.999초 | 14.058초 | 기준 |
| 영상 헤드 분할 | 8.024초 | 13.096초 | 2.18 |
| 영상 U-Net 병렬 | 5.083초 | 11.057초 | 2.18 |
| 영상 U-Net 병렬과 헤드 분할 | 4.650초 | 10.644초 | 2.18 |
| 이미지 기본 | 2.842초 | 4.860초 | 기준 |
| 이미지 헤드 분할 | 2.769초 | 4.776초 | 1.68 |

영상에서 두 옵션을 함께 켜면 전체 시간이 24.3% 줄었습니다. 이때 노이즈 제거 중 PD 사이에 1,291,714,560바이트를 복사했습니다. U-Net 병렬 처리가 없는 영상의 이 구간에서는 장치 간 복사가 없었습니다. 네거티브 프롬프트 시험은 입력 조건이 달라 표에서 제외했습니다.

홀수 프레임 처리를 추가한 후 12프레임 시험을 반복해 10.631초를 측정했습니다. 위에서 두 옵션을 함께 사용한 MP4와 파일 바이트까지 일치했습니다. 320×320 홀수 시험의 출력은 서로 다른 프레임 5개로 구성된 1초 영상이었습니다. 후자의 처리 시간은 6.657초였고, 런타임의 최대 HBM 예약량은 PD 0에서 4,029MiB, PD 1에서 3,541MiB였습니다.

아래 명령으로 보관한 단일 요청의 JSON과 PNG·MP4를 검사합니다. 프롬프트 원문은 기록에 없으므로 같은 문장으로 생성한 파일끼리 비교하세요. RGB 평균 절대 차이는 디코딩한 0~255 값에서 계산합니다. 영상 수치에는 H.264 인코딩 차이도 포함됩니다. 이미지 헤드 분할의 최대 절대 차이는 103, 두 옵션을 함께 쓴 영상의 최대 차이는 32였습니다. 모든 픽셀이 같으면 `psnr_db`는 `null`로 표시합니다.

두 실행 모두 텍스트 캐시 크기를 기록한 경우 [비교 도구](compare.py)는 프레임 수, 병렬 처리와 텍스트 공유 여부에 맞게 복사된 양도 검증합니다. `text_kv_ratio`는 기준 실행의 바이트 수를 비교 대상 실행의 바이트 수로 나눈 값입니다. 병렬 영상의 홀수 프레임에 덧붙인 한 장도 계산에 포함됩니다.

```bash
.venv/bin/python -B -m resident_media.compare results/am-video.json \
  results/am-hvideo.json results/am-pvideo.json results/am-thvideo.json
.venv/bin/python -B -m resident_media.compare results/am-image.json results/am-himage.json
```

### 텍스트 공유 실측

동일한 384×256 영상에서 `--parallel-video --head-tiles`를 유지하고 `--shared-text`만 바꿨습니다. 영상은 12프레임, 6fps, 시드 42입니다. 네 실행 모두 노이즈 제거 구간에서 호스트 전송과 읽기는 각각 0회이고 PD 간 직접 복사는 1,291,714,560바이트입니다.

| 실행 | 텍스트 키·값 합계 | PD 0 최대 사용 | PD 1 최대 사용 | 노이즈 제거 | 전체 |
|---|---:|---:|---:|---:|---:|
| 프레임별 보관 | 92,252,160바이트 | 2,880.52MiB | 2,832.83MiB | 4.641초 | 11.264초 |
| PD별 공유 | 15,375,360바이트 | 2,833.87MiB | 2,785.93MiB | 4.624초 | 10.625초 |
| PD별 공유 반복 | 15,375,360바이트 | 2,833.87MiB | 2,785.93MiB | 4.610초 | 10.568초 |
| 프레임별 보관 반복 | 92,252,160바이트 | 2,880.52MiB | 2,832.83MiB | 4.643초 | 10.643초 |

U-Net 교차 어텐션 16곳에서 텍스트 키·값 한 벌은 7,687,680바이트입니다. PD당 여섯 벌을 한 벌로 줄여 키·값 저장량이 83.3% 줄었습니다. 런타임의 최대 예약량은 PD 0에서 4,360.98→4,317.03MiB, PD 1에서 3,954.06→3,914.77MiB로 줄었습니다.

첫 비교에서 전체 시간 차이 0.639초 중 0.628초가 U-Net 준비 시간에서 발생했습니다. 순서를 바꿔 반복했을 때 공유한 쪽의 전체 시간이 0.075초(0.7%) 짧았습니다. 같은 설정끼리는 두 번 모두 MP4가 바이트까지 일치했습니다. 측정 횟수가 적어 더 긴 영상에서도 같은 속도 차이가 날지는 확인하지 못했습니다.

텍스트를 공유한 MP4는 디코딩한 12프레임이 모두 달랐습니다. 프레임별로 보관한 영상과 비교해 RGB 평균 절대 차이는 2.37, 최대 차이는 33, PSNR은 37.94dB였습니다.

```bash
.venv/bin/python -B -m resident_media.compare results/pm-textbase.json results/pm-sharedvideo.json
.venv/bin/python -B -m resident_media.compare results/pm-warmbase.json results/pm-warmvideo.json
```

## 연산과 검증 범위

호스트에서 파일을 메모리에 매핑하고 토큰 ID, 고정 마스크, 시간 인덱스별 사인·코사인 상수, 초기 난수, 스케줄 계수를 준비합니다. 가중치를 단계별로 전송할 때 호스트가 저장 형식을 변환합니다. Python은 연산을 요청하고 동기화를 제어합니다. 결과로 받은 최종 RGB 값의 반올림과 PNG·MP4 인코딩도 호스트가 담당합니다.

K200에서 단어 임베딩과 CLIP 텍스트 인코더, U-Net 합성곱, 공간·시간 어텐션, 정규화, 활성화, 가이던스, 잠재 텐서 업데이트, VAE 디코더를 계산합니다. 프롬프트의 각 계층별 키와 값은 한 번 계산해 반복 사용합니다. 각 단계가 끝나면 해당 가중치 캐시를 해제합니다.

JSON의 `timings.loop_uploads`와 `timings.loop_readbacks`는 노이즈 제거 구간에서 측정합니다. 둘 중 하나라도 0이 아니면 결과를 저장하지 않습니다. 같은 구간에서 PD 간 직접 복사한 바이트 수는 `timings.loop_peer_bytes`에 기록됩니다. `k200` 아래의 PD별 통계는 모델 로드와 결과 전송을 포함한 전체 실행에서 측정합니다. 메모리 카운터는 런타임이 직접 관리하는 버퍼만 집계합니다.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest -v resident_media.test_graph
```

테스트는 작은 무작위 모델로 CLIP·U-Net·동작 모듈·VAE의 결과를 PyTorch 원본과 비교합니다. DEIS와 Euler 갱신식, 가중치 사전 전송 후 이미지·영상 루프도 따로 확인합니다. 홀수 프레임의 여분 행에 큰 값을 넣어 시간축 계산에 섞이지 않는지 검사합니다. 텍스트 공유 시 각 프레임의 출력과 키·값 크기를 비교하고, LoRA 적용 결과를 두 계층에 직접 행렬을 더해 만든 기준값과 대조합니다. 로컬 가중치의 키·모양·자료형·헤더 오류와 이미지·영상 명령의 옵션 전달, 출력 기록도 검증합니다. 이 단위 테스트에만 CPU 참조 구현을 사용합니다. 장치 검증은 위의 실제 생성 명령과 `guard-logs/`의 카운터로 확인하세요.

## 연속 생성과 가중치 재사용

같은 모델과 해상도로 여러 결과를 만들 때 첫 요청에 이어 `--next 프롬프트 시드 출력경로`를 반복 지정할 수 있습니다. 각 요청은 프롬프트와 시드만 바꾸고 장치·해상도·스텝·가이던스·프레임 설정을 공유합니다. 첫 요청의 기본 시드는 42입니다.

```bash
./run -- python -m resident_media image --offline --width 320 --height 320 \
  --prompt 'red sailboat on a lake' --seed 42 --output boat.png \
  --next 'pine trees on a snowy ridge' 57 ridge.png \
  --next 'morning light on the water' 81 morning.png
```

영상도 같은 형식으로 서로 다른 `.mp4` 경로를 지정합니다. 같은 출력 경로나 이미 존재하는 경로는 첫 요청 전에 거절합니다. 결과는 하나씩 인코딩해 저장합니다. 이후 요청이 실패하면 앞서 저장한 파일은 유지됩니다.

- 기본 저장 모드인 `--pack`에서 여러 요청을 지정하면 첫 실행에서 CLIP·U-Net·VAE의 고정 가중치를 준비해 같은 프로세스의 HBM에 보관합니다. 각 요청의 토큰·마스크·프롬프트 키와 값·난수·잠재 텐서는 다시 계산합니다. 모델 파일 읽기, 입력 준비, 마지막 RGB 변환과 파일 인코딩은 호스트가 담당합니다.
- 단일 요청이나 `--no-pack`에서는 단계별 가중치를 기존처럼 해제합니다. 연속 생성은 HBM을 더 사용합니다. 용량이 부족하면 먼저 별도 단일 요청으로 실행하세요. 카드 연산 실패 시 CPU 대체 계산은 하지 않습니다.
- Python에서 직접 사용할 때는 장치 컨텍스트 안에서 `with WeightCache() as cache:`를 열고 같은 `generate(..., cache=cache)`에 넘깁니다. `WeightCache`는 `resident_media.weights`에 있습니다. 같은 스레드, 동일한 장치와 불변 평가용 모델에만 사용합니다. 파라미터 교체, 저장소 이동과 PyTorch 수정 버전 변경은 거절합니다. 메모리 매핑 원본이나 `.data` 경유 쓰기는 감지할 수 없어 지원하지 않습니다.
- 요청마다 JSON 한 줄을 출력합니다. 여러 요청일 때 `request_index`는 0부터 시작하고 `weight_stages_reused`는 그대로 재사용한 모델 단계 수입니다. 두 번째부터 `load_s`는 0입니다. 전송량과 호출 수는 해당 요청의 값입니다. `peak_bytes`와 `peak_reserved_bytes`는 세션 누적 최댓값이고 `live_bytes`는 종료 직전 상주 가중치도 포함합니다.

첫 호출에서 길이가 64의 배수인 작은 편향·정규화 벡터를 묶어 전송합니다. 각 벡터는 장치에서 256바이트 정렬된 연속 영역을 참조합니다. 행렬과 합성곱 필터는 각각 기존 방식으로 양자화합니다.

## 12월 21일 연속 생성 측정

한 프로세스에서 첫 요청을 실행한 뒤 프롬프트와 시드를 바꾸고 마지막에 첫 요청을 반복했습니다. 아래 시간은 각 요청의 `timings.total_s`입니다. 새 프로세스를 시작하거나 파일에서 모델을 읽는 시간은 제외합니다.

| 실행 | 첫 요청 | 다른 요청 | 첫 요청 반복 |
|---|---:|---:|---:|
| 이미지 320×320, 16단계 | 4.738초 | 3.363초 | 3.364초 |
| 영상 384×256, 4단계, 12프레임 | 14.267초 | 12.882초 | 12.867초 |

두 번째와 세 번째 요청에서 세 단계의 가중치를 모두 재사용했습니다. 노이즈 제거 중 호스트 업로드와 읽기는 모두 0회였습니다. 프롬프트와 시드를 바꾸면 출력이 달라졌고 처음 설정으로 돌아가면 단독 PNG와 단독 MP4와 각각 파일 바이트까지 같았습니다. 영상은 초당 6프레임의 2초 H.264 파일이고 디코딩한 12프레임은 모두 다릅니다.
