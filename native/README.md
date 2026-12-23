# K200에 텐서를 유지하는 Python API

`native/build-resident`로 이 프로젝트의 Python 3.12용 확장 모듈을 만든다. 빌드에는 Python 3.12 개발 헤더가 필요하다. `~/k200/env.sh`의 XRE와 XDNN을 링크한다.

스크립트를 프로젝트 최상위 폴더에 저장하고 `./run -- python script.py`로 시작한다.

```python
import numpy as np
from k200.resident import Device

rng = np.random.default_rng(11)
with Device(0) as d:
    x = d.tensor(rng.standard_normal((4, 128), dtype=np.float32))
    w = d.pack(d.tensor(rng.standard_normal((32, 128), dtype=np.float32)))
    d.sync()
    before = d.snapshot()
    y = d.silu(d.linear(x, w))
    d.sync()
    after = d.snapshot()
    for key in ("uploads", "readbacks"):
        assert before[key] == after[key]
    scores = y.numpy()
    print(scores.shape, d.snapshot())
```

- `tensor`는 호스트 데이터를 업로드한다. IEEE FP16 데이터는 원본 크기로 전송한 뒤 K200에서 FP32로 변환한다. BF16은 업로드 전에 FP32로 바꾼다. `pack`은 행렬과 합성곱 필터를 최대 절댓값과 INT16으로 저장한다.
- `linear`의 가중치는 출력×입력 행렬이다. `conv`는 NCHW 입력, OIHW 가중치와 대칭 패딩을 받는다. `bmm`은 두 입력의 배치 수가 같아야 한다. `softmax`와 `norm`은 마지막 축을 사용한다. `reshape`는 저장 공간을 공유한다.
- `embedding`은 정수 ID를 업로드한다. `argmax`는 하나의 토큰 ID를 읽는다. `numpy`는 전체 결과를 읽으며 `peer`는 다른 PD의 텐서를 장치 간 복사한다. 서로 다른 장치의 텐서를 한 연산에 섞을 수 없다.
- 각 PD의 기본 스트림을 단일 호스트 스레드에서 사용한다. 대기 중인 계산이 끝날 때까지 호스트나 다른 PD가 재사용 버퍼를 덮어쓰지 않도록 동기화한다. `trim()`으로 캐시를 회수할 수 있다. 텐서 하나의 FP32 크기 한도는 1GiB이고 자체 메모리 풀은 PD당 6,656MiB로 제한한다. SDK 메모리는 별도다.
- `snapshot()`은 누적 API 호출과 명시적 전송 통계를 돌려준다. `K200_SYNC_EACH=1`은 디버깅용이며 모든 커널 호출 뒤에 대기한다. `tests/resident_ops.py`와 `tests/resident_fx.py`가 실제 장치 출력과 기준값을 비교한다.
