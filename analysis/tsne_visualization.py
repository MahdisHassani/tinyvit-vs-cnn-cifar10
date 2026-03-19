import torch
import matplotlib.pyplot as plt

from sklearn.manifold import TSNE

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



def extract_features(model, loader, max_samples=2000):

    features = []
    labels = []

    count = 0

    with torch.no_grad():

        for images, targets in loader:

            images = images.to(device)

            outputs = model(images)

            features.append(outputs.cpu())
            labels.append(targets)

            count += images.size(0)

            if count >= max_samples:
                break

    features = torch.cat(features).numpy()
    labels = torch.cat(labels).numpy()

    return features[:max_samples], labels[:max_samples]


print("Extracting CNN features...")
cnn_features, cnn_labels = extract_features(cnn_model, train_loader)

print("Extracting ViT features...")
vit_features, vit_labels = extract_features(vit_model, train_loader)


print("Running t-SNE for CNN...")
tsne_cnn = TSNE(n_components=2, perplexity=30, random_state=42)

cnn_2d = tsne_cnn.fit_transform(cnn_features)


print("Running t-SNE for ViT...")
tsne_vit = TSNE(n_components=2, perplexity=30, random_state=42)

vit_2d = tsne_vit.fit_transform(vit_features)


plt.figure(figsize=(14,6))

plt.subplot(1,2,1)

for i in range(len(classes)):

    idx = cnn_labels == i

    plt.scatter(
        cnn_2d[idx,0],
        cnn_2d[idx,1],
        label=classes[i],
        alpha=0.6,
        s=10
    )

plt.title("t-SNE Feature Space (CNN)")
plt.legend(fontsize=8)


plt.subplot(1,2,2)

for i in range(len(classes)):

    idx = vit_labels == i

    plt.scatter(
        vit_2d[idx,0],
        vit_2d[idx,1],
        label=classes[i],
        alpha=0.6,
        s=10
    )

plt.title("t-SNE Feature Space (ViT)")
plt.legend(fontsize=8)


plt.tight_layout()
plt.show()