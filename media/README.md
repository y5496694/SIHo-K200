# K200에서 이미지와 영상 생성

프로젝트 최상위 폴더에서 실행합니다. 먼저 가상 환경과 모델 캐시를 준비하세요. `--offline`을 지정하면 다운로드 없이 실행합니다. 저장할 파일이 이미 있으면 다른 파일명을 선택하세요.

```bash
./run -- python -m media image --offline \
  --prompt 'poster art of a solitary orange sailboat on a cobalt blue lake, snowy mountain under the sun in the background, stark colors, vintage vector illustration' \
  --width 320 --height 320 --steps 16 --output results/boat.png

./run -- python -m media video --offline \
  --prompt 'Blue ocean waves breaking on a sunset beach, foamy white water rushing ashore, dramatic golden sky, vibrant colors, cinematic, highly detailed' \
  --width 256 --height 256 --frames 6 --fps 6 --threads 3 --output results/beach.mp4
```

영어 프롬프트를 권장합니다. 크기는 8의 배수로 지정하고, 같은 구도에서 설정을 비교하려면 `--seed`를 고정하세요. 기본값은 42입니다. MP4는 H.264 무음 영상입니다. `--frames`는 한 번에 생성할 프레임 수로 2~32를 지원합니다. `--fps`는 재생 속도만 바꿉니다. 영상을 길게 만들거나 해상도를 높이면 메모리 사용량과 대기 시간이 함께 늘어납니다.

## 모델과 실행 방식

기본 모델은 [DreamShaper 8](https://huggingface.co/Lykon/dreamshaper-8)입니다. 영상은 [AnimateDiff-Lightning](https://huggingface.co/ByteDance/AnimateDiff-Lightning)의 4단계 시간축 어댑터를 추가해 여러 프레임을 함께 생성합니다. 모델 카드의 이용 조건을 확인하세요. `models.py`가 리비전을 고정합니다. 새 환경에서는 PyTorch를 설치한 후 `.venv/bin/python -m pip install -r media/requirements.txt`를 실행하고 첫 생성에서 `--offline`을 빼세요. 두 경로의 가중치와 설정을 합쳐 약 3.65 GB를 Hugging Face 캐시에 저장합니다. 모델 파일 자체는 이 프로젝트에 포함되지 않습니다.

`--base-dir /경로/모델`로 신뢰할 수 있는 로컬 SD 1.5 호환 모델을 지정할 수 있습니다. Diffusers 형식의 `model_index.json`과 구성요소별 safetensors가 필요합니다. 영상에서는 해당 모델과 어댑터의 블록 구조가 일치해야 합니다. 기본 이미지 모델의 안전성 검사기를 그대로 사용합니다. AnimateDiff 영상에는 같은 검사기가 없습니다.

기본 `--device k200`은 지원되는 행렬 곱과 2차원 합성곱을 K200에 보냅니다. 나머지 연산과 파일 인코딩은 CPU에서 실행합니다. K200 호출이 한 번도 성공하지 않으면 오류로 종료합니다. 결과 JSON의 `k200.calls`, `k200.ops`, `k200.cached_weight_hits`에서 호출 수와 캐시 사용량을 확인할 수 있습니다. `--min-macs`로 가속할 연산 규모를, `--cache-mb`로 각 PD의 가중치 캐시 크기를 바꿀 수 있습니다. CPU 단독 비교는 `./run -- python`을 `.venv/bin/python`으로 바꾸고 `--device cpu`를 추가하세요.

## 검증

`.venv/bin/python -m unittest -v media.test_media`는 모델을 불러오지 않고 인수 검증과 PNG·MP4 저장을 확인합니다. 실제 생성 명령은 출력 해상도와 프레임 수를 확인합니다. MP4를 다시 디코딩해 해상도, 프레임 수, 프레임 속도, 서로 다른 프레임 존재 여부도 검사합니다. 결과 JSON의 `inference_s`는 모델 로드와 파일 인코딩을 제외한 추론 경과 시간입니다. `frame_mae`는 인코딩 전 연속하는 프레임 사이의 평균 절대 픽셀 차이입니다.
