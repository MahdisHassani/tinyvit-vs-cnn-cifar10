import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm

from datasets.cifar10_loader import get_dataloaders
from models.cnn.baseline_cnn import BaselineCNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_loader, val_loader, test_loader, classes = get_dataloaders("dataset") 

model = BaselineCNN(num_classes=10).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

EPOCHS = 30

best_val_acc = 0

def train_epoch():
    
    model.train()
    
    total_loss = 0
    
    for images, labels in tqdm(train_loader):
        
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        outputs = model(images)
        
        loss = criterion(outputs, labels)
        
        loss.backward()
        
        optimizer.step()
        
        total_loss += loss.item()
        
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
    
    train_loss = train_epoch()

    val_loss, val_acc = evaluate(val_loader)

    print(f"\nEpoch {epoch+1}/{EPOCHS}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Val Loss: {val_loss:.4f}")
    print(f"Val Accuracy: {val_acc:.4f}")

    if val_acc > best_val_acc:

        best_val_acc = val_acc

        torch.save(model.state_dict(), "best_cnn.pth")

        print("Best model saved!")


print("\nEvaluating on Test Set...")

model.load_state_dict(torch.load("best_cnn.pth"))

test_loss, test_acc = evaluate(test_loader)

print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.4f}")