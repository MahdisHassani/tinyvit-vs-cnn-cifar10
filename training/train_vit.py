import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

from datasets.cifar10_loader import get_dataloaders
from models.vit.tiny_vit import TinyViT


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_loader, val_loader, test_loader, classes = get_dataloaders("dataset")

model = TinyViT(
    img_size=32,
    patch_size=4,
    num_classes=10,
    embed_dim=192,
    depth=6,
    num_heads=3
).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = AdamW(
    model.parameters(),
    lr=3e-4,
    weight_decay=1e-4
)

scaler = GradScaler()

EPOCHS = 50

best_val_acc = 0


def train_epoch():

    model.train()

    total_loss = 0

    loop = tqdm(train_loader)

    for images, labels in loop:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        with autocast():

            outputs = model(images)

            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()

        total_loss += loss.item()

        loop.set_postfix(loss=loss.item())

    return total_loss / len(train_loader)


def evaluate(loader):

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            with autocast():

                outputs = model(images)

                loss = criterion(outputs, labels)

            preds = torch.argmax(outputs, dim=1)

            correct += (preds == labels).sum().item()

            total += labels.size(0)

            total_loss += loss.item()

    acc = correct / total

    loss = total_loss / len(loader)

    return loss, acc


for epoch in range(EPOCHS):

    print(f"\nEpoch {epoch+1}/{EPOCHS}")

    train_loss = train_epoch()

    val_loss, val_acc = evaluate(val_loader)

    print(f"Train Loss: {train_loss:.4f}")
    print(f"Val Loss: {val_loss:.4f}")
    print(f"Val Accuracy: {val_acc:.4f}")

    if val_acc > best_val_acc:

        best_val_acc = val_acc

        torch.save(model.state_dict(), "best_vit.pth")

        print("Best ViT model saved!")


print("\nEvaluating on Test Set...")

model.load_state_dict(torch.load("best_vit.pth"))

test_loss, test_acc = evaluate(test_loader)

print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.4f}")