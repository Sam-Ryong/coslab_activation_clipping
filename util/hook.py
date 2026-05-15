from quantization.quantization import quantize_symmetric, quantize_act_aciq_relu, quantize_act_naive_relu

"""
This module defines hooks for quantization.
Activie before conv layer.
"""

def get_activation_pre_hook(bit_width, mode="relu", use_aciq=True):
    def pre_hook(module, inputs):
        inp = inputs[0]

        if mode == "symmetric":
            q_inp = quantize_symmetric(inp, bit_width)
        elif mode == "relu":
            if use_aciq:
                q_inp = quantize_act_aciq_relu(inp, bit_width)
            else:
                q_inp = quantize_act_naive_relu(inp, bit_width)
        else:
            raise ValueError(f"Unknown quantization mode: {mode}")

        return (q_inp,)
    return pre_hook