import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):

    def __init__(self, img_size=32, patch_size=4, in_channels=3, embed_dim=192):
        super().__init__()

        self.num_patches = (img_size // patch_size) ** 2

        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, x):

        x = self.proj(x)

        x = x.flatten(2)

        x = x.transpose(1,2)

        return x


class MLP(nn.Module):

    def __init__(self, embed_dim, mlp_ratio=4):
        super().__init__()

        hidden_dim = embed_dim * mlp_ratio

        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim)
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):

    def __init__(self, embed_dim, num_heads):

        super().__init__()

        self.norm1 = nn.LayerNorm(embed_dim)

        self.attn = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            batch_first=True
        )

        self.norm2 = nn.LayerNorm(embed_dim)

        self.mlp = MLP(embed_dim)

    def forward(self, x, return_attention=False):

        norm_x = self.norm1(x)

        attn_out, attn_weights = self.attn(
            norm_x,
            norm_x,
            norm_x,
            need_weights=True,
            average_attn_weights=False
        )

        x = x + attn_out

        x = x + self.mlp(self.norm2(x))

        if return_attention:
            return x, attn_weights

        return x


class TinyViT(nn.Module):

    def __init__(
        self,
        img_size=32,
        patch_size=4,
        num_classes=10,
        embed_dim=192,
        depth=6,
        num_heads=3
    ):

        super().__init__()

        self.patch_embed = PatchEmbedding(
            img_size,
            patch_size,
            3,
            embed_dim
        )

        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(
            torch.zeros(1,1,embed_dim)
        )

        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches + 1, embed_dim)
        )

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads)
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)

        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):

        B = x.shape[0]

        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B,-1,-1)

        x = torch.cat((cls_tokens, x), dim=1)

        x = x + self.pos_embed

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)

        cls = x[:,0]

        out = self.head(cls)

        return out