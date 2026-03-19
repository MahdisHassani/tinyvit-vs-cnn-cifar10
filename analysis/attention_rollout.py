import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from datasets.cifar10_loader import get_dataloaders
from models.vit.tiny_vit import TinyViT

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_loader, val_loader, test_loader, classes = get_dataloaders("dataset")


model = TinyViT()
model.load_state_dict(torch.load("best_vit.pth"))
model.to(device)
model.eval()


mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1,3,1,1)
std  = torch.tensor([0.2023, 0.1994, 0.2010]).view(1,3,1,1)

def denormalize(img):
    return (img * std.to(img.device)) + mean.to(img.device)

def compute_attention_rollout(model, x, discard_ratio=0.5):
    with torch.no_grad():
        x = model.patch_embed(x)
        B = x.shape[0]
        cls_tokens = model.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + model.pos_embed

        attentions = []
        for block in model.blocks:
            x, attn = block(x, return_attention=True)
            attentions.append(attn)

    result = torch.eye(attentions[0].size(-1)).to(device)
    for attn in attentions:
        attn_heads_fused = attn[0].mean(0)
        if discard_ratio > 0.0:
            flat = attn_heads_fused.flatten()
            _, indices = flat.topk(int(flat.size(0) * discard_ratio), largest=False)
            attn_heads_fused.view(-1)[indices] = 0
        attn_heads_fused += torch.eye(attn_heads_fused.size(0)).to(device)
        attn_heads_fused /= attn_heads_fused.sum(dim=-1, keepdim=True)
        result = attn_heads_fused @ result

    cls_attention = result[0,1:]
    cls_attention = cls_attention.reshape(int(cls_attention.size(0)**0.5), -1)
    cls_attention = F.interpolate(
        cls_attention.unsqueeze(0).unsqueeze(0),
        size=(32,32),
        mode='bilinear'
    ).squeeze()
    return cls_attention.cpu()


num_images = 6
images, labels = next(iter(train_loader))
images = images[:num_images].to(device)
labels = labels[:num_images]


fig, axes = plt.subplots(num_images, 3, figsize=(12, num_images*4))

for i in range(num_images):
    img = images[i].unsqueeze(0)
    label = labels[i]
    rollout_map = compute_attention_rollout(model, img)

    img_show = denormalize(img)[0].permute(1,2,0).cpu()
    img_show = torch.clamp(img_show, 0, 1) 

    # Original image
    axes[i,0].imshow(img_show)
    axes[i,0].set_title(f"Original: {classes[label]}")
    axes[i,0].axis('off')

    # Attention heatmap
    axes[i,1].imshow(rollout_map, cmap='jet')
    axes[i,1].set_title("Attention Rollout Heatmap")
    axes[i,1].axis('off')

    # Overlay
    axes[i,2].imshow(img_show)
    axes[i,2].imshow(rollout_map, cmap='jet', alpha=0.5)
    axes[i,2].set_title("Overlay")
    axes[i,2].axis('off')

plt.tight_layout()
plt.show()