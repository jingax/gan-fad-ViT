import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from transformers import ViTForImageClassification
from thop import profile

from src.token_expansion import inject_token_expansion, ExpansionConfig


def get_loader(batch_size=128, img_size=224):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    tfms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    test_set = datasets.CIFAR100(root="./data", train=False, download=True, transform=tfms)
    loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=4)

    return loader


def accuracy(logits, labels):
    preds = logits.argmax(dim=1)
    return (preds == labels).float().mean().item()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    base = ViTForImageClassification.from_pretrained(
        "google/vit-base-patch32-224",
        num_labels=100,
        ignore_mismatched_sizes=True,
    )

    config = ExpansionConfig(
        target_layers=[6],
        r=8,
        s=2,
        alpha=0.01,
        track_tokens=False,
        scale_by_sqrt_s=False,
    )

    model = inject_token_expansion(base, config).to(device)
    model.load_state_dict(torch.load("model_expansion.pt", map_location=device))
    model.eval()

    loader = get_loader()

    # ---- accuracy ----
    total_acc, n = 0.0, 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            bs = labels.size(0)
            total_acc += accuracy(logits, labels) * bs
            n += bs

    print(f"Accuracy: {total_acc/n:.4f}")

    # ---- FLOPs ----
    dummy = torch.randn(1, 3, 224, 224).to(device)
    flops, params = profile(model, inputs=(dummy,), verbose=False)

    print(f"FLOPs: {flops/1e9:.2f} GFLOPs")
    print(f"Params: {params/1e6:.2f} M")


if __name__ == "__main__":
    main()