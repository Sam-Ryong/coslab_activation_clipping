import os
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from util.mapper import map_bits_to_resnet_layers
from api import apply_infoq_aciq_quantization, apply_naive_4bit_quantization
from eval import evaluate_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

a_bits = [6, 4, 5, 6, 6, 4, 4, 5, 3, 4, 4, 4, 6, 4, 3, 4, 4, 4, 5, 4, 4, 2, 3, 3, 4, 5, 5, 6, 2, 5, 4, 3, 3, 4, 5, 5, 5, 4, 5, 5, 4, 4, 6, 3, 4, 4, 5, 5, 6, 6, 6, 5]

model = torchvision.models.resnet50(pretrained=True).to(device)

act_alloc = map_bits_to_resnet_layers(model, a_bits)

# 실험 1: InfoQ(비트할당) + ACIQ(클리핑) 모델 Weight 4-bit 고정, Activation은 act_alloc에 따라 할당
infoq_model = apply_infoq_aciq_quantization(model, act_alloc, static_w_bit=4)

# 실험 2: Naive 8-bit Uniform 모델 (비교군)
naive_model = apply_naive_4bit_quantization(model, static_w_bit=8)