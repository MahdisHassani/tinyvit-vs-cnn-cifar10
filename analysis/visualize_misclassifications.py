import torch
import matplotlib.pyplot as plt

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


def get_misclassified(model, loader, max_images=16):

    images_list = []
    true_labels = []
    pred_labels = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)

            outputs = model(images)

            preds = torch.argmax(outputs, dim=1)

            for i in range(len(images)):

                if preds[i] != labels[i]:

                    images_list.append(images[i].cpu())
                    true_labels.append(labels[i].item())
                    pred_labels.append(preds[i].item())

                    if len(images_list) >= max_images:
                        return images_list, true_labels, pred_labels

    return images_list, true_labels, pred_labels


print("Collecting CNN misclassifications...")
cnn_imgs, cnn_true, cnn_pred = get_misclassified(cnn_model, train_loader)

print("Collecting ViT misclassifications...")
vit_imgs, vit_true, vit_pred = get_misclassified(vit_model, train_loader)


def denormalize(img):

    mean = torch.tensor([0.4914,0.4822,0.4465]).view(3,1,1)
    std = torch.tensor([0.2023,0.1994,0.2010]).view(3,1,1)

    return img*std + mean


fig = plt.figure(figsize=(12,6))

for i in range(len(cnn_imgs)):

    plt.subplot(4,8,i+1)

    img = denormalize(cnn_imgs[i]).permute(1,2,0)

    plt.imshow(img)
    plt.title(f"T : {classes[cnn_true[i]]}\nP : {classes[cnn_pred[i]]}", fontsize=8)
    plt.axis("off")


for i in range(len(vit_imgs)):

    plt.subplot(4,8,16+i+1)

    img = denormalize(vit_imgs[i]).permute(1,2,0)

    plt.imshow(img)
    plt.title(f"T : {classes[vit_true[i]]}\nP : {classes[vit_pred[i]]}", fontsize=8)
    plt.axis("off")


plt.suptitle("Misclassified Images (Top: CNN , Bottom: ViT)", fontsize=16)

plt.tight_layout()

plt.show()