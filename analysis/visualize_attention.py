import torch
import matplotlib.pyplot as plt
import torch.nn.functional as F

from datasets.cifar10_loader import get_dataloaders
from models.vit.tiny_vit import TinyViT


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_loader, val_loader, test_loader, classes = get_dataloaders("dataset")

model = TinyViT()
model.load_state_dict(torch.load("best_vit.pth"))
model.to(device)
model.eval()


images, labels = next(iter(test_loader))

img = images[0].unsqueeze(0).to(device)
label = labels[0]


with torch.no_grad():

    x = model.patch_embed(img)

    B = x.shape[0]

    cls_tokens = model.cls_token.expand(B,-1,-1)

    x = torch.cat((cls_tokens, x), dim=1)

    x = x + model.pos_embed

    attentions = []

    for block in model.blocks:

        x, attn = block(x, return_attention=True)

        attentions.append(attn)


attention = attentions[-1][0]

attention = attention.mean(0)

cls_attention = attention[0,1:]

cls_attention = cls_attention.reshape(8,8).cpu()


attention_map = F.interpolate(
    cls_attention.unsqueeze(0).unsqueeze(0),
    size=(32,32),
    mode="bilinear"
).squeeze()


mean = torch.tensor([0.4914,0.4822,0.4465]).view(3,1,1)
std = torch.tensor([0.2023,0.1994,0.2010]).view(3,1,1)

img_denorm = images[0]*std + mean

img_show = img_denorm.permute(1,2,0).numpy()


plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.imshow(img_show)
plt.title(f"Original ({classes[label]})")
plt.axis("off")


plt.subplot(1,3,2)
plt.imshow(attention_map, cmap="hot")
plt.title("Attention Heatmap")
plt.colorbar()
plt.axis("off")


plt.subplot(1,3,3)
plt.imshow(img_show)
plt.imshow(attention_map, cmap="jet", alpha=0.5)
plt.title("Attention Overlay")
plt.axis("off")


plt.show()