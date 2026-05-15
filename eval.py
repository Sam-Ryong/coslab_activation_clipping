import torch

def evaluate_model(model, dataloader, device, desc="Evaluation"):
    model.eval()
    correct, total = 0, 0
    print(f"--- {desc} 시작 ---")
    with torch.no_grad():
        for i, (inputs, labels) in enumerate(dataloader):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            if (i + 1) % 10 == 0:
                print(f"[{i + 1}/{len(dataloader)}] 배치 처리 중... 현재 Accuracy: {100. * correct / total:.2f}%")

    accuracy = 100. * correct / total
    print(f"--- {desc} 완료: 최종 Accuracy = {accuracy:.2f}% ---\n")
    return accuracy