# Activation Clipping Quantization

ResNet50 모델의 가중치와 활성화 값을 양자화하기 위한 프로젝트입니다. ACIQ 클리핑과 InfoQ 비트 할당을 통해 혼합 정밀도 양자화를 수행합니다.

## 프로젝트 구조

```
coslab_activation_clipping/
├── api.py                          # 양자화 API
├── eval.py                         # 모델 평가
├── main.py                         # 메인 실행 파일
├── requirements.txt                # 의존성
├── calculate/
│   └── getAlpha.py                # ACIQ alpha 값 계산
├── quantization/
│   └── quantization.py            # 양자화 함수들
└── util/
    ├── hook.py                    # 양자화 훅 정의
    └── mapper.py                  # 레이어별 비트 매핑
```

## 주요 기능

### 1. **InfoQ + ACIQ 양자화**
- `apply_infoq_aciq_quantization()`: 비트 할당 기반 혼합 정밀도 양자화
- 레이어별로 다른 비트 폭(2~8비트)을 할당
- ACIQ 클리핑을 통해 활성화 값 양자화

### 2. **Naive 4-bit 양자화**
- `apply_naive_4bit_quantization()`: 균일한 4비트 양자화
- 가중치: 4비트, 활성화: 4비트
- 비교 대상

### 3. **양자화 기법**
- **Weight Quantization**: 대칭 양자화 (symmetric quantization)
- **Activation Quantization**: 
  - ACIQ: Fused ReLU용 ACIQ 클리핑
  - Naive: 최대값 기반 단순 클리핑

## 설치

### 1. 의존성 설치
```bash
pip install -r requirements.txt
```

## 사용 방법

### 메인 실행
```bash
python main.py
```

**main.py의 동작:**
1. ResNet50 모델 로드 (pretrained=True)
2. `a_bits` 리스트로 레이어별 활성화 비트 폭 지정
3. 비트 매핑: `map_bits_to_resnet_layers()`
4. InfoQ+ACIQ 양자화 적용 및 평가
5. Naive 4-bit 양자화 적용 및 평가

### API 사용 예시

```python
from api import apply_infoq_aciq_quantization, apply_naive_4bit_quantization
from util.mapper import map_bits_to_resnet_layers
from eval import evaluate_model

# 모델 로드
model = torchvision.models.resnet50(pretrained=True)

# 비트 할당
a_bits = [6, 4, 5, ...]  # 레이어별 활성화 비트
act_alloc = map_bits_to_resnet_layers(model, a_bits)

# InfoQ+ACIQ 양자화
quantized_model = apply_infoq_aciq_quantization(model, act_alloc, static_w_bit = 4)

# 평가
accuracy = evaluate_model(quantized_model, dataloader, device)
```

## 파일 설명

### `api.py`
- `quantize()`: 핵심 양자화 함수
- `apply_infoq_aciq_quantization()`: InfoQ+ACIQ 래퍼
- `apply_naive_4bit_quantization()`: Naive 4-bit 래퍼

### `eval.py`
- `evaluate_model()`: 데이터로더를 사용한 모델 평가

### `calculate/getAlpha.py`
- `get_aciq_alpha_fused_relu()`: ACIQ alpha 값 계산 (Fused ReLU용)

### `quantization/quantization.py`
- `quantize_symmetric()`: 대칭 양자화 (가중치용)
- `quantize_act_aciq_relu()`: ACIQ ReLU 활성화 양자화
- `quantize_act_naive_relu()`: 단순 ReLU 활성화 양자화

### `util/hook.py`
- `get_activation_pre_hook()`: Forward pre-hook 생성

### `util/mapper.py`
- `map_bits_to_resnet_layers()`: ResNet 레이어에 비트 할당

## 주요 파라미터

### `quantize()` 함수
- `model`: PyTorch 모델
- `static_w_bit`: 가중치 비트 폭 (기본값: 4)
- `a_bits`: 활성화 비트 (선택사항)
- `act_alloc`: 레이어별 활성화 비트 딕셔너리 (선택사항)
- `aciq`: ACIQ 사용 여부 (True: ACIQ, False: Naive)

## 의존성

- `torch>=2.0.0`: PyTorch
- `torchvision>=0.15.0`: Vision 모델
- `numpy>=1.21.0`: 수치 계산

## 참고 사항

- Conv1과 FC(fully connected) 레이어는 고정 8비트로 양자화됩니다
- ACIQ 클리핑은 Fused ReLU 활성화용 최적화되어 있습니다
- 활성화 양자화는 forward pre-hook을 통해 수행됩니다

## References

- ACIQ: Accurate Quantization of neural networks
- InfoQ: Integrated Quantization for Efficient Deep Learning
