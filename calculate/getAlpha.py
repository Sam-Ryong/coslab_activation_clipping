import torch

"""
works for Fused ReLU activations, which are common in quantized models only.
Reference the Appendix of the ACIQ paper.

"""

def get_aciq_alpha_fused_relu(tensor, bit_width):

    # 1. b 파라미터 복원: ReLU 통과 후의 평균은 b/2 이므로, 2를 곱해 b를 구함
    b = 2 * tensor.mean()

    # 2. Fused ReLU용 Multiplier Shift 적용 (M-bit -> M+1-bit 상수 사용)
    # For Laplace
    multipliers_fused_relu = {2: 3.89, 3: 5.02, 4: 6.20, 5: 7.41, 6: 8.64, 7: 9.89, 8: 11.16}

    # For Gaussian
    # multipliers_fused_relu = {2: 2.15, 3: 2.55, 4: 2.93, 5: 3.28, 6: 3.61, 7: 3.92, 8: 4.2}

    # 해당 비트 수가 없으면 기본값으로 4-bit(Fused ReLU) 기준인 6.20 적용
    return multipliers_fused_relu.get(bit_width, 6.20) * b