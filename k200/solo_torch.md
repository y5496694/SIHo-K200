# 상주형 PyTorch 추론

기존 스크립트에서 `eval()` 모델을 `.cuda()` 또는 `.to("vulkan")`로 표시한 뒤 `model(x)`로 실행한다. 런처가 첫 호출에서 모델을 PyTorch FX로 기호 추적하고, 매개변수를 K200에 올린다. 이후 같은 모델 호출에서는 가중치를 다시 쓰지 않는다. CUDA와 Vulkan 문자열은 이 런처에서만 인식하는 논리 장치 이름이다.

프로젝트 최상위에서 다음 명령으로 같은 예제를 확인할 수 있다.

```bash
./k200ctl solo torch examples/torch_inference.py cuda
./k200ctl solo torch --device 0 examples/torch_inference.py vulkan
./k200ctl solo torch --no-pack examples/torch_inference.py cuda
```

`--device`는 물리 PD 번호를 선택한다. 스크립트에서는 논리 인덱스 0만 지원한다. 기본 패킹은 선형 변환과 합성곱의 상수 가중치를 장치 INT16 형식으로 한 번 변환한다. 출력과 활성값 저장 형식은 FP32다.

실기 기록에서 두 예제 모두 입력 1,048,576바이트, 계산 중 커널 5회와 중간 전송 0바이트, 출력 524,288바이트가 측정됐다. 두 경로에서 출력 형상과 처음 세 값이 일치했다.

## 직접 호출

아래 코드를 스크립트로 저장해 `./run -- python script.py`로 실행한다. 직접 호출에서는 모델에 논리 장치를 지정할 필요가 없다.

```python
import torch
from k200.graph import compile_module
from k200.resident import Device

model = torch.nn.Sequential(
    torch.nn.Linear(1024, 768),
    torch.nn.GELU(),
    torch.nn.Linear(768, 512),
).eval()

with Device(0) as device:
    graph = compile_module(model, device, pack=True)
    output = graph(torch.randn(256, 1024))
    print(output.shape, graph.receipt)
    del graph
```

`graph.receipt`에 입력 바이트 수와 출력 바이트 수, 계산 시간, 커널 호출 수, 계산 구간의 네이티브 전송량을 남긴다. 입력 복사와 출력 복사 사이에 전송이 발생하거나 장치 커널을 하나도 실행하지 않으면 실패한다. 런처는 같은 정보를 스크립트 종료 시 표준 오류에 JSON으로 기록한다.

## FX 트랜스포머 디코더

`nn.TransformerDecoderLayer`, `nn.TransformerDecoder`, `nn.Transformer`를 단독 모델이나 FX로 추적할 수 있는 상위 모듈의 일부로 사용할 수 있다. 아래 예제는 길이 31의 인코더 출력에 길이 19의 타깃을 연결한다. 디코더 입력 순서는 `(tgt, memory)`이고 전체 트랜스포머 입력 순서는 `(src, tgt)`다.

```python
import torch
from torch import nn
from k200.graph import compile_module
from k200.resident import Device

layer = nn.TransformerDecoderLayer(128, 4, 256, batch_first=True, activation="gelu")
decoder = nn.TransformerDecoder(layer, 2, nn.LayerNorm(128)).eval()
tgt = torch.randn(2, 19, 128)
memory = torch.randn(2, 31, 128)
mask = torch.ones(19, 19, dtype=torch.bool).triu(1)
with Device(0) as device:
    graph = compile_module(decoder, device)
    output = graph(tgt, memory, tgt_mask=mask)
    print(output.shape, graph.receipt)
    del graph
```

- 자기 어텐션의 Q·K·V를 한 번에 투영하고 교차 어텐션은 타깃에서 Q, 인코더 출력에서 K·V를 구한다. 전체 트랜스포머의 인코더 출력과 중간값은 같은 칩에 둔다. 호출 사이에 과거 K·V를 저장하는 기능은 없다.
- 배치 없는 2차원 입력과 3차원 입력의 두 `batch_first` 설정, 두 `norm_first` 설정, 편향 생략, ReLU·GELU, 선택적 최종 LayerNorm을 지원한다. 인코더와 디코더는 표준 층으로 구성한 비어 있지 않은 스택이어야 한다. 학습이나 지원 범위 밖의 층은 거부한다.
- `tgt_mask`는 `(T, T)`, `memory_mask`는 `(T, S)`이다. 헤드별 마스크에는 앞에 배치 수와 헤드 수의 곱을 붙인다. `tgt_key_padding_mask`와 `memory_key_padding_mask`는 각각 `(N, T)`, `(N, S)`이고 배치가 없으면 첫 축을 생략한다. 불리언의 참은 차단이며 실수 마스크는 점수에 더한다. 같은 스택 안에서는 불리언 마스크를 한 번만 변환한다.
- `src_is_causal`, `tgt_is_causal`, `memory_is_causal`을 참으로 설정할 때는 대응하는 인과 마스크도 전달한다. 마스크 값이 힌트와 일치하는지는 호출자가 보장한다. 원본 입력에 패딩 마스크를 쓰려면 `nn.TransformerEncoder(..., enable_nested_tensor=False)`로 만든 표준 인코더를 `custom_encoder`에 지정할 수 있다.

[실기 검사](../tests/compat_decoder.py)에서 세 가지 모델과 CUDA·Vulkan 두 가지 별칭을 조합해 입력 두 종류를 네 번씩 실행했다. PD0 패킹과 PD1 비패킹을 합한 96회에서 FP32 참조 대비 상대 L2 오차는 0.000070 미만이었다. 모든 모델에서 추론 중 호스트 전송과 장치 간 전송이 없었고 시험 종료 후 추적된 장치 할당량은 0바이트였다.

## 정적 PyTorch 파일 실행

신뢰할 수 있는 로컬 `.pt2` 파일을 사용한다. `torch.export.export(model.eval(), args)`로 만든 프로그램을 `torch.export.save`로 저장한다. 입력은 내보낼 때의 텐서 순서대로 `arg0`, `arg1` 등의 이름으로 NPZ에 넣는다. 파일의 텐서 자료형, 크기, 스트라이드가 정적 프로그램과 일치해야 한다. 아래 명령은 임의 가중치로 만든 소형 디코더와 첫 입력을 사용한다.

```bash
tmp=$(mktemp -d)
.venv/bin/python -m tests.compat_export --fixture "$tmp"
./k200ctl solo pt2 --model "$tmp/decoder.pt2" --inputs "$tmp/in.npz" --output "$tmp/out.npz" --repeat 4
```

`out0`, `out1` 등으로 결과를 저장한다. `None`을 반환하는 위치는 건너뛴다. `--raw`로 INT16 패킹을 끌 수 있고 `--pd 1`로 다른 칩을 선택한다. Python에서는 `k200.torch_export.ExportRunner(program, device)`에 위치 인수와 키워드 인수의 원래 구조를 그대로 전달할 수 있다. 동적 크기, 학습, 입출력 변이, 지원 목록 밖의 ATen 연산은 거부한다.

## torch.compile

`./run -- python script.py`로 실행하는 예제다. `compile_inference`가 `torch.compile`을 `fullgraph=True, dynamic=False`로 호출한다. 전체 그래프를 넘기지 못하면 오류를 내며, CPU에서 모델의 일부만 실행한 결과를 추론 성공으로 기록하지 않는다.

```python
import torch
from k200.dynamo import compile_inference
from k200.resident import Device

m = torch.nn.Sequential(torch.nn.Linear(512, 1024), torch.nn.SiLU(),
                        torch.nn.Linear(1024, 512)).eval()
with Device(0) as d:
    run = compile_inference(m, d)
    try:
        for n in (16, 32, 16):
            y = run(torch.randn(n, 512))
            print(y.shape, run.backend.receipt)
    finally:
        run.close()
```

같은 캡처를 반복하면 가중치를 그대로 쓴다. 다른 입력 크기의 캡처로 전환하면 카드에 이전 가중치를 한 벌 더 쌓지 않도록 기존 실행 계획을 해제하고 전환한 크기로 가중치를 올린다. 크기가 자주 바뀌는 경우 PyTorch의 재컴파일 횟수 제한이 적용될 수 있다. FX에서는 한 그래프로 여러 크기를 처리할 수 있다. 세 경로가 허용하는 연산과 추적 방식은 서로 다르다.

## 연산 범위

- 선형층, `matmul`, `bmm`, 임베딩, 브로드캐스트 사칙연산, 일부 거듭제곱과 제곱근, 삼각함수, 활성화, 축별 합계·평균·최댓값·최솟값을 지원한다. 분할, 합치기, 축 교환, 양의 간격을 쓰는 일부 슬라이스도 가능하다.
- NCW와 NCHW 합성곱은 그룹, 깊이별 합성곱, 축별 보폭·패딩·팽창을 지원한다. 최대·평균 풀링, 적응형 평균 풀링, GroupNorm, 연속된 마지막 축들의 LayerNorm과 RMSNorm을 지원한다. 고정 통계의 BatchNorm2d가 단독으로 합성곱 출력을 소비하면 장치에서 가중치와 편향에 한 번 병합한다. `fold_bn=False`로 별도 계산을 비교할 수 있다.
- `scaled_dot_product_attention`은 드롭아웃이 0일 때 인과 마스크, 불리언·덧셈 마스크, 그룹 질의(GQA)를 지원한다. GQA는 KV 헤드를 복제하지 않는다. FX의 `MultiheadAttention`, `TransformerEncoderLayer`, `TransformerEncoder`는 표준 투영과 고정 평가 모드를 사용한다. 인과 처리는 명시적 마스크로 지정한다. 패딩된 인코더에는 `enable_nested_tensor=False`가 필요하다.
- `--promote` 또는 `promote=True`를 선택하면 FP16·BF16 가중치와 입력을 FP32로 승격한다. 일반 입력은 CPU FP32다. 추가로 32·64비트 정수 ID와 불리언 마스크를 받는다. 지원 장치 크기와 커널 제약, 반올림 오차가 적용된다. 불리언 마스크의 참은 SDPA에서 허용, MultiheadAttention에서 차단이다. 음의 무한대로 가린 행 전체의 확률을 0으로 처리하므로 일반 softmax에서 NaN을 사용하는 코드와 결과가 다를 수 있다.
- 호스트는 추적, 입력 준비, 형태·상수 관리, 호출과 최종 결과 복사를 맡는다. `.cuda()` 같은 표시를 쓰는 런처는 해당 최상위 모듈의 호출을 가로챈다. 모델 호출 외부의 임의 PyTorch 계산은 호스트에서 실행될 수 있다. 저장소를 공유하는 입력과 출력의 별칭이나 인플레이스 부작용 보존은 제공하지 않는다.
- `eval()`로 고정한 모델을 사용한다. CPU autocast와 후크는 끄고, 가중치는 `torch.inference_mode()` 밖에서 생성한다. 컴파일 후 가중치나 모델 구성을 바꾸려면 재컴파일한다. 원본 NumPy 뷰나 `.data`를 통한 수정은 변경 감지에서 누락될 수 있으므로 금지한다. 학습, 사용자 커널, 데이터에 따라 달라지는 Python 제어 흐름은 제외된다.

### 헤드 복제와 영상 텐서 변환

FX, 정적 `torch.export`, `compile_inference`에서 다음 FP32 변환을 공유한다. 지정된 경우 FP16·BF16을 장치 입력에서 FP32로 승격할 수 있다. 토큰 ID와 불리언 마스크에는 이 변환을 적용할 수 없다.

- `Tensor.repeat`, `tile`, `repeat_interleave`는 양의 정수 배수를 받는다. `repeat`에는 입력 축 개수 이상의 배수가 필요하다. `tile`은 앞쪽에 생략된 배수를 1로 채운다. `repeat_interleave`에서 `dim`을 생략하면 입력을 먼저 펼친다. 축별 원소마다 다른 반복 횟수 텐서는 지원하지 않는다. `output_size`는 반복 후 길이와 일치해야 한다.
- `movedim`과 `moveaxis`는 단일 축 또는 같은 길이의 두 축 목록을 받는다. `swapaxes`, `swapdims`, `permute`도 음수 축을 허용한다. 5차원 이상은 연속된 축을 묶어 4차원 이하로 전치한다. `unflatten`과 `nn.Unflatten`은 한 축의 크기를 `-1`로 추론할 수 있다. 정적 내보내기에서도 `expand_as`, `reshape_as`, `view_as`를 지원한다. `expand`는 기존 축에만 `-1`을 쓸 수 있고 크기 1인 축만 늘릴 수 있다.
- `x / y.expand_as(x)`처럼 4차원 이하에서 `expand_as(x)`의 결과를 같은 `x`와의 사칙연산 한 번에만 쓰면 장치의 브로드캐스트 사칙연산 커널이 확장도 함께 처리한다. `torch.export`가 분해한 `F.normalize`도 이 경우에 해당한다. 확장 결과를 다시 쓰거나 다른 텐서와 결합하면 원래 크기로 펼친다.
- `split_with_sizes`는 양의 분할 크기를 받는다. `tensor_split`은 구간 수 또는 정수 경계 목록으로 최대 4096개 구간을 나눈다. 나머지는 앞 구간부터 하나씩 배분한다. 음수 경계는 끝에서부터 센다. 빈 구간, 겹치는 구간, 텐서 경계 입력은 거절한다.
- `PixelShuffle`과 `PixelUnshuffle`은 함수와 모듈 모두 마지막 세 축을 채널·높이·너비로 본다. 앞에 배치와 프레임 축이 함께 와도 된다. 확대할 때 채널 수는 배율의 제곱으로, 축소할 때 높이와 너비는 각각 배율로 나누어떨어져야 한다.

### 이미지·영상 크기 변환

`F.interpolate`와 `nn.Upsample`에 `size` 또는 `scale_factor`를 지정한다. `nn.UpsamplingNearest2d`와 `nn.UpsamplingBilinear2d`도 지원한다.

| 입력 | 지원 모드 |
| --- | --- |
| NCW | `nearest`, `nearest-exact`, `linear`, `area` |
| NCHW | `nearest`, `nearest-exact`, `bilinear`, `bicubic`, `area` |
| NCDHW | `nearest`, `nearest-exact`, `trilinear`, `area` |

비정수 배율과 축소를 지원한다. 선형·쌍선형·삼선형·쌍삼차 보간에는 `align_corners`를, 쌍선형·쌍삼차 보간에는 `antialias=True`를 사용할 수 있다. 다음 코드는 서로 다른 이미지 두 장을 각각 19×27로 변환한다.

```python
import torch
from torch import nn
from torch.nn import functional as F
from k200.graph import compile_module
from k200.resident import Device

class Resize(nn.Module):
    def forward(self, image):
        return F.interpolate(image, size=(19, 27), mode="bilinear",
                             align_corners=False, antialias=True)

with Device(0) as device:
    graph = compile_module(Resize().eval(), device)
    for _ in range(2):
        result = graph(torch.randn(1, 3, 36, 48))
        print(result.shape, graph.receipt["grid_bytes"])
    del graph
```

호스트는 실제 픽셀을 읽지 않고 메타 텐서로 필요한 축 길이를 구한다. 첫 실행에서는 이 길이와 배율로 만든 인덱스·계수 표만 입력 준비 전에 추가 전송한다. 픽셀 조회·보간·축소는 카드에서 수행한다. `grid_bytes`는 표를 전송한 바이트 수이고 `prepared_grid`는 이번 요청에서 배치와 입력 크기·자료형·스칼라 인수에 맞게 계획을 새로 준비했는지 나타낸다. 같은 모양으로 다시 실행하면 기존 표를 사용한다. FX에서 모양을 바꾸면 이전 표를 해제한다.

- 축당 길이는 최대 1,048,576이다. 각 위치의 보간에 128개를 넘는 표본이 필요하거나 축 하나의 표에 4,194,304개를 넘는 인덱스가 필요하면 거부한다. 모든 중간 장치 텐서에도 1 GiB 한도가 적용된다.
- 각 축의 배율이 1~16인 최근접 정수배 확대는 표 전송을 생략한다. 2D에서는 브로드캐스트 한 번으로 두 축을 확대한다. 다른 최근접 변환도 출력 공간이 1,048,576개 이하이면 여러 축의 인덱스를 합쳐 한 번에 조회한다.
- 비정수 배율로 계산한 2D `nearest` 출력의 한 축이 우연히 입력과 같은 길이 또는 정확히 두 배가 되면 PyTorch의 실행 경로에 따라 픽셀 선택이 달라질 수 있다. 그때는 `size` 또는 `recompute_scale_factor=True`를 사용한다. 안티앨리어싱으로 너비를 1로 만들면서 높이를 1 이외의 다른 값으로 바꾸는 경우도 거절한다.
- 크기 계산에 쓰이는 선행 노드는 PyTorch 메타 텐서에서 실행할 수 있어야 한다. 선행 연산이 실제 데이터 값을 요구하면 준비 단계에서 실패한다.

### 합성곱과 패딩

- `nn.Conv1d`, `nn.Conv2d`, `nn.ConvTranspose1d`, `nn.ConvTranspose2d`와 대응하는 함수에서 배치 축을 생략할 수 있다. 일반 합성곱은 `padding="valid"`와 보폭 1의 `padding="same"`을 지원한다. 각 보폭과 팽창 계수는 1~63이다.
- 전치 합성곱에는 고정 가중치가 필요하다. 준비할 때 카드에서 그룹별 채널 순서를 바꾸고 공간축을 뒤집어 필터를 한 번 패킹한다. 추론 때 입력 사이를 0으로 채우고 일반 합성곱을 수행한다. 같은 가중치를 다른 종류의 연산과 공유하는 함수 그래프는 전용 필터를 준비할 수 없어 거절될 수 있다.
- `F.pad`는 상수 채우기와 `reflect`, `replicate`, `circular`를 지원한다. 음수 패딩은 상수 모드에서만 허용하며 축을 모두 잘라낼 수 없다. 반사는 한쪽당 최대 32칸이고 원래 길이보다 작아야 한다. 순환 패딩은 각 방향으로 한 번만 감쌀 수 있다.
- `F.glu`와 `nn.GLU`는 길이가 짝수인 축을 둘로 나눈다. `F.normalize`와 `torch.linalg.vector_norm`은 1·2·양의 무한대·음의 무한대 차수를 지원한다. 음성이나 영상의 GroupNorm은 채널 뒤의 축을 묶어서 처리한다. [모의 장치 시험](test_vision.py)에서 3·4·5차원 입력과 여러 축의 LayerNorm·RMSNorm을 확인했다.

### 어텐션의 메모리 재사용

아래처럼 K와 V의 `repeat_interleave` 결과가 각각 한 번씩 같은 기본 SDPA 호출에만 쓰이면 배치 모양과 헤드 비율을 확인해 기존 GQA 경로로 계산한다. 두 반복 결과의 별도 메모리와 브로드캐스트 두 번을 절약한다. 반복 결과가 다른 연산 또는 출력에도 필요하거나 일반 브로드캐스트가 필요하면 장치에서 그대로 복제한다. `unsqueeze → expand → reshape`와 `[:, :, None, :, :] → expand → flatten`도 헤드 바로 뒤에 생긴 축만 늘리고 원래 헤드 축과 합친 경우 같은 최적화를 적용한다. KV 헤드가 하나일 때는 직접 `expand`한 경우도 포함한다. 모양과 다른 소비자가 있는지를 확인하고 시간축이나 배치 축까지 늘리는 경우는 원래 순서로 복제한다.

`is_causal=True`인 SDPA는 질의와 키 길이의 곱이 1,048,576 이하일 때 삼각 마스크 한 장을 같은 그래프의 여러 층과 요청에서 재사용한다. 최대 4 MiB를 유지하며 길이가 바뀌면 새 크기로 교체한다. 사용자 입력의 키·값 텐서나 마스크를 다음 요청에 돌려쓰지 않는다.

```python
def forward(self, q, k, v):
    # q는 [B, 6, T, D], k와 v는 [B, 2, S, D] 형태다.
    k = k.repeat_interleave(3, dim=1)
    v = v.repeat_interleave(3, dim=1)
    return torch.nn.functional.scaled_dot_product_attention(q, k, v)
```

비어 있지 않은 1~64차원 입력을 사용한다. 장치 텐서 하나는 최대 1 GiB다. 모양만 바꾸고 실제 커널을 한 번도 호출하지 않는 그래프는 기존 상주 실행 검사에서 거절한다.

## 재현 시험

```bash
OMP_NUM_THREADS=1 .venv/bin/python -B -m unittest tests.test_graph_ops tests.test_solo_torch tests.test_export tests.test_dynamo tests.test_layout_ops k200.test_sampling k200.test_grouped k200.test_vision
taskset -c 3 ./run -- python -B -m k200.test_sampling --check --pd 0
taskset -c 3 ./run -- python -B -m k200.test_grouped --check --pd 0
taskset -c 3 ./run -- python -B -m k200.test_vision --check --pd 0 filters borders decode audio
taskset -c 3 ./run -- python -B -m k200.test_vision --check --pd 0 mixed
taskset -c 3 ./run -- python -B -m tests.test_layout_ops --check --pd 0 --repeat 2
taskset -c 3 ./run -- python -B -m tests.compat_torch --repeat 4
taskset -c 3 ./run -- python -B -m tests.compat_decoder --repeat 4
taskset -c 3 ./run -- python -B -m tests.compat_decoder --pd 1 --repeat 4 --raw
taskset -c 3 ./run -- python -B -m tests.compat_export --repeat 4
taskset -c 3 ./run -- python -B -m tests.torch_lifetime
```

[기본 보간 시험](test_sampling.py)은 1D 선형, 2D 쌍선형, 3D 삼선형, 3D 최근접 변환을 FX·정적 내보내기·컴파일 경로에서 확인한다. PD0과 PD1의 24개 조합에서 서로 다른 입력으로 두 번씩 실행했다. PyTorch FP32 대비 최대 절대 오차는 3.58×10⁻⁷ 미만이었고 최근접 변환은 원소별로 일치했다. 조합별 첫 좌표 표 전송은 516~1,032바이트였고 다음 실행은 0바이트였다. 모든 조합에서 계산 도중 호스트·카드 및 칩 간 전송은 없었다.

[어텐션 시험](test_grouped.py)은 질의 13개와 키 129개를 쓴다. PD0과 PD1의 세 실행 경로에서 4가지 그래프를 다섯 번씩 호출했다. 총 120회 중 최대 상대 L2 오차는 0.000193 미만이었다. 두 층이 인과 마스크를 함께 쓰는 `stacked`는 다섯 번의 요청에서 삼각 마스크를 한 번만 만들었다.

| 그래프 | 한 요청의 K·V 복제 횟수 | 추적한 최대 사용량 | 다섯 번의 계산 시간 중앙값 범위 |
| --- | ---: | ---: | ---: |
| `shared`, 어텐션과 펼친 K·V 반환 | 2 | 505,856바이트 | 0.224~0.253ms |
| `grouped`, 어텐션만 반환 | 0 | 307,712바이트 | 0.180~0.211ms |
| `mqa`, K·V 헤드 각각 하나 | 0 | 274,944바이트 | 0.142~0.150ms |

각 중앙값은 입력 복사 뒤부터 출력 복사 전까지 측정했다. `shared`와 `grouped`는 같은 입력과 수식으로 어텐션을 계산하며 반환 텐서 수가 다르다. 사용량은 네이티브 할당기가 추적한 `peak_bytes`다. 이 소형 그래프에서 나타난 차이를 전체 언어 모델의 처리 속도나 메모리 절감률에 적용할 수 없다.

[영상·음성 시험](test_vision.py)의 PD0과 PD1 기록은 4가지 그래프를 같은 세 경로로 두 번씩 실행한 결과다. 패딩은 원소별로 일치했고, 쌍삼차·안티앨리어싱·영역 보간의 최대 절대 오차는 1.55×10⁻⁶ 미만이었다. 이미지 디코더와 음성 합성곱은 필터 두 개를 한 번씩 INT16으로 패킹했다. 두 그래프의 최대 상대 L2 오차는 각각 0.000328과 0.000045 미만이었다. 이 48회와 앞선 어텐션 120회 모두 계산 중 호스트·카드 및 칩 간 전송이 없었고 그래프 해제 후 추적된 사용량은 0바이트였다.

`mixed`는 1×16×8×8 입력에 합성곱, GroupNorm, 여러 축의 RMSNorm, GQA, 전치 합성곱, GLU와 여러 축의 LayerNorm을 적용한다. 안티앨리어싱을 거친 쌍삼차 보간 출력과 정규화한 특징 벡터를 함께 반환한다. 기존 PD0과 기존 PD1에서 정적 내보내기 경로는 정규화 분모의 확장과 나눗셈을 따로 실행했다. 최적화한 PD0과 최적화한 PD1에서는 두 연산을 결합해 이 경로의 요청당 네이티브 호출이 67회에서 66회로 줄었다. FX와 컴파일 경로도 66회였다. 최적화 후 12회 모두 계산 중 전송이 없었고 최대 상대 L2 오차는 0.000112 미만이었다. 좌표 표 전송량은 첫 요청 640바이트, 다음 요청 0바이트였다.

`tests.test_layout_ops --check`는 `kv_heads`, `grouped_kv`, `tile_split`, `video_pixels`, `patch_axes`, `video_resize`를 세 경로에서 검사한다. `--frontend fx`, `--frontend export`, `--frontend compile`과 모델 이름으로 범위를 좁힐 수 있다. 호출마다 같은 크기의 새 난수 입력을 사용한다. 어텐션 출력은 상대 L2 오차 0.02 미만, 나머지는 원소별 일치를 요구한다. 중간 전송량, 입력·출력 복사 횟수, K/V 복제 유무, 영상 전치 횟수, 종료 시 사용 중인 장치 메모리도 검사한다. 상수 가중치를 사용하지 않으므로 패킹 옵션은 없다.

고정 난수로 초기화한 모델과 입력을 사용한다. 비교용 PyTorch 참조값은 카드의 추론 시간 측정 밖에서 계산한다. `tests.compat_decoder`에는 `--pd 1 --raw`를 추가해 다른 칩에서 상수 패킹을 끄고 비교할 수 있다. 세 가지 입력 크기를 바꿔 가며 실행한 기록은 PD0과 PD1에서 확인할 수 있다. 각 모델의 여섯 호출에서 실제 사용 중인 가중치 메모리는 2,103,808바이트로 일정했고 종료 후 모두 반환됐다.

`tests.compat_decoder`는 별도의 FX 실기 검사다. `decoder_layer`, `transformer_decoder`, `transformer` 각각 두 입력을 CUDA·Vulkan 논리 장치로 검사한다. `--target cuda` 또는 `--target vulkan`으로 선택할 수 있다. 통과 조건은 참조 대비 상대 L2 오차 0.02 미만, 계산 중 전송 0바이트, 호출당 출력 복사 한 번, 모델 해제 후 사용 중인 메모리 0바이트다. 모델 순서대로 호출당 BMM 4·8·10회와 선형 변환 8·16·20회, 패킹 사용 시 가중치당 최초 한 번의 패킹도 확인한다.


## K200 설치본의 레이아웃 검증

PD0와 PD1에서 헤드 복제, 그룹 쿼리, 분할, 영상 픽셀 재배열, 패치 축 변경, 최근접 확대를 각각 FX, 내보내기, 컴파일 경로로 실행했다. 조합마다 입력을 바꿔 두 번씩 실행한 36개 조합에서 상대 L2 오차는 최대 0.000084 미만이었다. 연산 중 호스트와 카드 사이 전송은 0바이트였다. 그룹 쿼리 시험에서 키·값의 명시적인 복제도 생략했다. [검사 코드](../tests/test_layout_ops.py)에 재현할 수 있는 작은 모델이 들어 있다.
