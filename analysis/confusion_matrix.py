import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix

from datasets.cifar10_loader import get_dataloaders
from models.cnn.baseline_cnn import BaselineCNN
from models.vit.tiny_vit import TinyViT


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_loader, val_loader, test_loader, classes = get_dataloaders("dataset")


cnn_model = BaselineCNN()
cnn_model.load_state_dict(torch.load("best_cnn.pth"))
cnn_model.to(device)
cnn_model.eval()


vit_model = TinyViT()
vit_model.load_state_dict(torch.load("best_vit.pth"))
vit_model.to(device)
vit_model.eval()


def get_predictions(model, loader):

    all_preds = []
    all_labels = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)

            outputs = model(images)

            preds = torch.argmax(outputs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    return np.array(all_labels), np.array(all_preds)


print("Evaluating CNN...")
cnn_labels, cnn_preds = get_predictions(cnn_model, test_loader)

print("Evaluating ViT...")
vit_labels, vit_preds = get_predictions(vit_model, test_loader)


cnn_cm = confusion_matrix(cnn_labels, cnn_preds)
vit_cm = confusion_matrix(vit_labels, vit_preds)

plt.figure(figsize=(14,6))


plt.subplot(1,2,1)

sns.heatmap(
    cnn_cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=classes,
    yticklabels=classes
)

plt.title("CNN Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")


plt.subplot(1,2,2)

sns.heatmap(
    vit_cm,
    annot=True,
    fmt="d",
    cmap="Reds",
    xticklabels=classes,
    yticklabels=classes
)

plt.title("ViT Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")


plt.tight_layout()
plt.show()