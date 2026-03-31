import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from transformers import ViTForImageClassification

from src.token_expansion import inject_token_expansion, ExpansionConfig


def get_loaders(batch_size=128, img_size=224):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_tfms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    test_tfms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_set = datasets.CIFAR100(root="./data", train=True, download=True, transform=train_tfms)
    test_set = datasets.CIFAR100(root="./data", train=False, download=True, transform=test_tfms)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    return train_loader, test_loader


def accuracy(logits, labels):
    preds = logits.argmax(dim=1)
    return (preds == labels).float().mean().item()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- model ----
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

    # freeze backbone
    for name, p in model.named_parameters():
        if "adapters" not in name:
            p.requires_grad = False

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)

    train_loader, test_loader = get_loaders()

    epochs = 10

    for epoch in range(epochs):
        model.train()
        total_loss, total_acc, n = 0.0, 0.0, 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            logits, loss = model(images, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            bs = labels.size(0)
            total_loss += loss.item() * bs
            total_acc += accuracy(logits, labels) * bs
            n += bs

        print(f"[Train] Epoch {epoch+1} | Loss: {total_loss/n:.4f} | Acc: {total_acc/n:.4f}")

        # ---- eval ----
        model.eval()
        total_acc, n = 0.0, 0

        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                labels = labels.to(device)

                logits = model(images)
                bs = labels.size(0)
                total_acc += accuracy(logits, labels) * bs
                n += bs

        print(f"[Val]   Epoch {epoch+1} | Acc: {total_acc/n:.4f}")

    torch.save(model.state_dict(), "model_expansion.pt")
    print("Saved to model_expansion.pt")


if __name__ == "__main__":
    main()