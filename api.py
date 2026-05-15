import copy
import torch
import torch.nn as nn
from util.hook import get_activation_pre_hook
from quantization.quantization import quantize_symmetric, quantize_act_aciq_relu, quantize_act_naive_relu

def quantize(model, static_w_bit, a_bits=None, act_alloc=None, aciq=True):
    if act_alloc is None:
        act_alloc = {}
    quantized_model = copy.deepcopy(model)

    # 나중에 훅을 제거(remove)할 수 있도록 핸들을 저장할 리스트
    hook_handles = []
    

    if (aciq):
        print("\n===== InfoQ Mixed Precision Allocation =====")

        for name, module in quantized_model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                # 가중치는 고정 4비트 (필요시 동적 할당 가능)
                w_bit = 8 if name in ['conv1', 'fc'] else static_w_bit
                # 활성화 값은 할당표(act_alloc)를 따르되 기본 4비트
                a_bit = act_alloc.get(name, 8)

                # 1. Weight 양자화 (Fake Quantization 적용)
                if module.weight is not None:
                    with torch.no_grad():
                        module.weight.copy_(quantize_symmetric(module.weight, w_bit))

                # 2. Activation 양자화 모드 결정
                if name == 'conv1':
                    mode = "symmetric"
                else:
                    mode = "relu"

                print(f"{name:20s} | Weight: {w_bit}-bit | Activation: {a_bit}-bit | Mode: {mode}")

                # 3. Activation 양자화 Hook 등록 및 핸들 보관
                handle = module.register_forward_pre_hook(
                    get_activation_pre_hook(a_bit, mode=mode, use_aciq=True)
                )
                hook_handles.append(handle)

        quantized_model.hook_handles = hook_handles

        print("===========================================\n")
        return quantized_model

    else:
        print("\n===== [Baseline] Naive W4A4 quantization =====")
        for name, module in quantized_model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):

                w_bit = 8 if name in ['conv1', 'fc'] else static_w_bit
                a_bit = 8 if name in ['conv1', 'fc'] else static_w_bit

                # 1. Weight quantization
                if module.weight is not None:
                    module.weight.data = quantize_symmetric(
                        module.weight.data,
                        w_bit
                    )

                # 2. Activation quantization
                if name == 'conv1':
                    mode = "symmetric"
                else:
                    mode = "relu"

                print(f"{name:20s} | Weight: {w_bit}-bit | Activation: {a_bit}-bit | Mode: {mode}")

                module.register_forward_pre_hook(
                    get_activation_pre_hook(
                        a_bit,
                        mode=mode,
                        use_aciq=False
                    )
                )

        print("===========================================\n")
        return quantized_model


def apply_infoq_aciq_quantization(model, act_alloc, static_w_bit = 4):
    """InfoQ(비트할당) + ACIQ(클리핑) 양자화"""
    return quantize(model, static_w_bit, a_bits=None, act_alloc=act_alloc, aciq=True)


def apply_naive_4bit_quantization(model, static_w_bit = 4):
    """Naive 4-bit Uniform 양자화"""
    return quantize(model, static_w_bit, a_bits=None, act_alloc=None, aciq=False)