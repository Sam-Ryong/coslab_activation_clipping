import torch
from calculate.getAlpha import get_aciq_alpha_fused_relu

"""
Quantize with ACIQ clipping, works on activations.
"""
def quantize_act_aciq_relu(tensor, bit_width):
    if bit_width >= 32:
        return tensor

    qmax = (2 ** bit_width) - 1

    alpha = get_aciq_alpha_fused_relu(tensor, bit_width)

    delta = alpha / qmax
    delta = torch.where(delta == 0, torch.ones_like(delta) * 1e-9, delta)

    clipped = torch.maximum(tensor, torch.zeros_like(tensor))
    clipped = torch.minimum(clipped, alpha)

    return torch.round(clipped / delta) * delta

"""
Quantize with no clipping, just symmetric quantization.
Works on weights.
"""
def quantize_symmetric(tensor, bit_width):
    if bit_width >= 32:
        return tensor

    qmax = (2 ** (bit_width - 1)) - 1

    if tensor.dim() == 4:  # Conv2d
        alpha = tensor.abs().amax(dim=(1, 2, 3), keepdim=True)

    elif tensor.dim() == 2:  # Linear
        alpha = tensor.abs().amax(dim=1, keepdim=True)

    else:
        alpha = tensor.abs().max()

    delta = alpha / qmax
    delta = torch.where(delta == 0, torch.ones_like(delta) * 1e-9, delta)

    clipped = torch.minimum(tensor, alpha)
    clipped = torch.maximum(clipped, -alpha)

    return torch.round(clipped / delta) * delta

"""
Quantize with no clipping, just symmetric quantization.
Works on activations naive version.
"""
def quantize_act_naive_relu(tensor, bit_width):
    if bit_width >= 32:
        return tensor

    qmax = (2 ** bit_width) - 1

    dims = tuple(range(1, tensor.dim()))
    alpha = tensor.amax(dim=dims, keepdim=True)

    delta = alpha / qmax
    delta = torch.where(delta == 0, torch.ones_like(delta) * 1e-9, delta)

    clipped = torch.maximum(tensor, torch.zeros_like(tensor))
    clipped = torch.minimum(clipped, alpha)

    return torch.round(clipped / delta) * delta