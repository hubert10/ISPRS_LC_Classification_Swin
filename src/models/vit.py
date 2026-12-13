import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from timm.models.layers import trunc_normal_, DropPath, to_2tuple
from timm.models.vision_transformer import _load_weights
from src.utils.utils_models import resize_pos_embed, init_weights
from src.models.blocks import Block


class PatchEmbedding(nn.Module):
    def __init__(self, image_size, patch_size, embed_dim, channels):
        super().__init__()

        self.image_size = image_size
        if image_size[0] % patch_size != 0 or image_size[1] % patch_size != 0:
            raise ValueError("image dimensions must be divisible by the patch size")
        self.grid_size = image_size[0] // patch_size, image_size[1] // patch_size
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.patch_size = patch_size

        self.proj = nn.Conv2d(
            channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, im):
        B, C, H, W = im.shape
        # image size: [8, 4, 256, 256]
        # print('before patch embedings:', im.shape)
        x = self.proj(im).flatten(2).transpose(1, 2)
        # after patch embedings: [8, 1024, 64]:: 1024 patches os size 64
        # print('after patch embedings:', x.shape)
        return x


class VisionTransformer(nn.Module):
    """
    Transformer model from Dosovitskiy et al. 2021
    inputs:
    image_size: [H,W] - resolution of the original input image
    patch_size: P - resolution of each image patch P^2

    """

    def __init__(
        self,
        image_size,
        patch_size,
        n_layers,
        embed_dim,
        d_ff,
        n_heads,
        num_classes,
        dropout=0.1,
        drop_path_rate=0.0,
        distilled=False,
        channels=4,
    ):
        super().__init__()
        self.patch_embed = PatchEmbedding(
            image_size,
            patch_size,
            embed_dim,
            channels,
        )
        self.patch_size = patch_size
        self.n_layers = n_layers
        self.embed_dim = embed_dim
        self.d_ff = d_ff
        self.n_heads = n_heads
        self.dropout = nn.Dropout(dropout)
        self.num_classes = num_classes

        # print("d_ff", d_ff)
        # print("d_model", embed_dim)

        # cls and pos tokens
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.distilled = distilled
        if self.distilled:
            self.dist_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            self.pos_embed = nn.Parameter(
                torch.randn(1, self.patch_embed.num_patches + 2, embed_dim)
            )
            self.head_dist = nn.Linear(embed_dim, num_classes)
        else:
            self.pos_embed = nn.Parameter(
                torch.randn(1, self.patch_embed.num_patches + 1, embed_dim)
            )

        # transformer blocks
        # dpr - drop path rate for every layer
        self.dpr = [x.item() for x in torch.linspace(0, drop_path_rate, n_layers)]
        self.blocks = nn.ModuleList(
            [
                Block(embed_dim, n_heads, d_ff, dropout, self.dpr[i])
                for i in range(n_layers)
            ]
        )

        # output head
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        trunc_normal_(self.pos_embed, std=0.02)
        trunc_normal_(self.cls_token, std=0.02)
        if self.distilled:
            trunc_normal_(self.dist_token, std=0.02)
        self.pre_logits = nn.Identity()

        self.apply(init_weights)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"pos_embed", "cls_token", "dist_token"}

    @torch.jit.ignore()
    def load_pretrained(self, checkpoint_path, prefix=""):
        _load_weights(self, checkpoint_path, prefix)

    def forward(self, im, return_features=False):
        # print("vit image size", im.shape)
        (
            B,
            _,
            H,
            W,
        ) = im.shape  # input image should have shape btsz, channels, height, width
        PS = self.patch_size
        # print("before image emb size", im.shape)
        x = self.patch_embed(im)
        # print("after image emb size", x.shape)

        cls_tokens = self.cls_token.expand(B, -1, -1)
        # cls tokens: [8, 1, 64]

        if self.distilled:
            # print("True")
            dist_tokens = self.dist_token.expand(B, -1, -1)
            x = torch.cat((cls_tokens, dist_tokens, x), dim=1)
        else:
            # print("False")
            # [8, 1025, 64] == [8, 1, 64] + [8, 1024, 64]
            x = torch.cat((cls_tokens, x), dim=1)
        # print("cls_tokens size", cls_tokens.shape)

        # print("cat image size", x.shape)

        # print("d_ff", self.d_ff)
        # print("d_model", self.embed_dim)

        pos_embed = self.pos_embed
        num_extra_tokens = 1 + self.distilled
        if x.shape[1] != pos_embed.shape[1]:
            pos_embed = resize_pos_embed(
                pos_embed,
                self.patch_embed.grid_size,
                (H // PS, W // PS),
                num_extra_tokens,
            )
        x = x + pos_embed
        x = self.dropout(x)

        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        # print("return image size", x.shape)

        if return_features:
            return x

        if self.distilled:
            x, x_dist = x[:, 0], x[:, 1]
            x = self.head(x)
            x_dist = self.head_dist(x_dist)
            x = (x + x_dist) / 2
        else:
            x = x[:, 0]
            x = self.head(x)

        # print("dim x Vision:", x.shape)

        return x

    def get_attention_map(self, im, layer_id):
        if layer_id >= self.n_layers or layer_id < 0:
            raise ValueError(
                f"Provided layer_id: {layer_id} is not valid. 0 <= {layer_id} < {self.n_layers}."
            )
        B, _, H, W = im.shape
        PS = self.patch_size

        x = self.patch_embed(im)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        if self.distilled:
            dist_tokens = self.dist_token.expand(B, -1, -1)
            x = torch.cat((cls_tokens, dist_tokens, x), dim=1)
        else:
            x = torch.cat((cls_tokens, x), dim=1)

        pos_embed = self.pos_embed
        num_extra_tokens = 1 + self.distilled
        if x.shape[1] != pos_embed.shape[1]:
            pos_embed = resize_pos_embed(
                pos_embed,
                self.patch_embed.grid_size,
                (H // PS, W // PS),
                num_extra_tokens,
            )
        x = x + pos_embed

        for i, blk in enumerate(self.blocks):
            if i < layer_id:
                x = blk(x)
            else:
                return blk(x, return_attention=True)
