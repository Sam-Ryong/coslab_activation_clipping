import torch.nn as nn

def map_bits_to_resnet_layers(model,act_bits):
    act_dict = {}
    target_layers = [name for name, mod in model.named_modules()
                     if isinstance(mod, (nn.Conv2d, nn.Linear)) and name not in ['conv1', 'fc']]

    assert len(target_layers) == len(act_bits), "레이어 수와 리스트 길이가 불일치합니다!"

    for name,a_bit in zip(target_layers, act_bits):
        act_dict[name] = a_bit
    return act_dict