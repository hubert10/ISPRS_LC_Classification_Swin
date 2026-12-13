import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import trunc_normal_, DropPath, to_2tuple
from src.utils.utils_models import time_embedding

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Video Animation
# 1. https://www.youtube.com/watch?v=SndHALawoag
#
#

########################## Encoders: Swin Transformer for Satellite Image Time Series Start ####################################
#
# II. SwinSegmentation Architecture (Encoder + Decoder)
# One encoder is implemented here;
# 1. SwinTransformerTimeSteps modified from initial
# Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
# Description: It uses shifted window approach for computing self-attention
# Adapated from https://github.com/microsoft/Swin-Transformer/blob/main/models/swin_transformer.py
# Paper associated to it https://ieeexplore.ieee.org/document/9710580


class Mlp(nn.Module):
    """Multilayer perceptron. Per Swin-Transformer Definition.
    Only change wrt. Mlp-Definition in BuildFormer is default for act_layer!"""

    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def window_partition(x, window_size):
    """
    Args:
        x: (B, H, W, C)
        window_size (int): window size

    Returns:
        windows: (num_windows*B, window_size, window_size, C)

    In Swin paper, this function is called in the patch splitting module at the
    beginning!
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = (
        x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    )
    return windows


def window_partition_timesteps(x, window_size):
    """
    input: x: (B, T, H, W, C) <-- x: (B, H, W, C) + Timesteps or Temporal

    Returns:
        windows: (num_wind * B, T, window_size, window_size, C)

    """
    B, T, H, W, C = x.shape
    x = x.view(B, T, H // window_size, window_size, W // window_size, window_size, C)
    windows = (
        x.permute(0, 1, 2, 4, 3, 5, 6)
        .contiguous()
        .view(-1, T, window_size, window_size, C)
    )
    return windows


def window_reverse(windows, window_size, H, W):
    """
    Args:
        windows: (num_windows*B, window_size, window_size, C)
        window_size (int): Window size
        H (int): Height of image
        W (int): Width of image

    Returns:
        x: (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(
        B, H // window_size, W // window_size, window_size, window_size, -1
    )
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


def window_reverse_timesteps(windows, window_size, H, W):
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    T = windows.shape[1]
    x = windows.view(
        B, H // window_size, W // window_size, T, window_size, window_size, -1
    )
    x = x.permute(0, 3, 1, 4, 2, 5, 6).contiguous().view(B, T, H, W, -1)
    return x


class WindowAttention(nn.Module):
    """Window based multi-head self attention (W-MSA) module with relative position bias.
    It supports both of shifted and non-shifted window.

    Args:
        dim (int): Number of input channels.
        window_size (tuple[int]): The height and width of the window.
        num_heads (int): Number of attention heads.
        qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set
        attn_drop (float, optional): Dropout ratio of attention weight. Default: 0.0
        proj_drop (float, optional): Dropout ratio of output. Default: 0.0
    """

    def __init__(
        self,
        dim,
        window_size,
        num_heads,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
    ):
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5

        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
        )  # 2*Wh-1 * 2*Ww-1, nH

        # get pair-wise relative position index for each token inside the window
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = (
            coords_flatten[:, :, None] - coords_flatten[:, None, :]
        )  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(
            1, 2, 0
        ).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        trunc_normal_(self.relative_position_bias_table, std=0.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        """Forward function.

        Args:
            x: input features with shape of (num_windows*B, N, C)
            mask: (0/-inf) mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None
        """
        # print("dim x Window Att:", x.shape)

        B_, N, C = x.shape

        # print('self.num_heads', self.num_heads)
        # print("dim x Att:", x.shape)
        # print("self.qkv(x):", self.qkv(x).shape)

        # derive, query, keys and values from  inputs embeddings

        qkv = (
            self.qkv(x)
            .reshape(B_, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        # make torchscript happy (cannot use tensor as tuple)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(
            self.window_size[0] * self.window_size[1],
            self.window_size[0] * self.window_size[1],
            -1,
        )  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(
            2, 0, 1
        ).contiguous()  # nH, Wh*Ww, Wh*Ww
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(
                1
            ).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class WindowTimeStepsAttention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        nbts,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.nbts = nbts
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        # trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        """Forward function.

        Args:
            x: input features with shape of (num_windows*B, T, N, C)
            mask: (0/-inf) mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None
        """

        # print("dim x :", x.shape)

        B_, T, N, C = x.shape
        x = x.view(B_, -1, C)

        # print('self.heads', self.heads)
        # print("dim x Att:", x.shape)
        # print("self.qkv(x):", self.qkv(x).shape)

        # derive, query, keys and values from  inputs embeddings

        qkv = (
            self.qkv(x)
            .reshape(B_, N * T, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        # make torchscript happy (cannot use tensor as tuple)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale

        attn = q @ k.transpose(-2, -1)
        attn = self.softmax(attn)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N * T, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        x = x.view(B_, T, N, C)
        return x


class SwinTransformerBlock(nn.Module):
    """Swin Transformer Block: Feature extraction module consisting of

    a shifted window based MSA module,
    followed by a 2-layer MLP with GELU non-linearity in between.
    A LayerNorm (LN) layer is applied before each MSA module and
    each MLP, and a residual connection is applied after each module.

    The Shifted Window based Self-Attention means that Attention span
                 is limited over M patches (here two)

    Args:
        dim (int): Number of input channels.
        num_heads (int): Number of attention heads.
        window_size (int): Window size.
        shift_size (int): Shift size for SW-MSA.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float, optional): Stochastic depth rate. Default: 0.0
        act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(
        self,
        dim,
        num_heads,
        n_parallel=1,
        window_size=7,
        shift_size=0,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.dim = dim
        self.n_parallel = n_parallel
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        assert (
            0 <= self.shift_size < self.window_size
        ), "shift_size must in 0-window_size"

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim,
            window_size=to_2tuple(self.window_size),
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

        self.H = None
        self.W = None

    def forward(self, x, mask_matrix):
        """Forward function.

        Args:
            x: Input feature, tensor size (B, H*W, C).
            H, W: Spatial resolution of the input feature.
            mask_matrix: Attention mask for cyclic shift.
        """
        if self.n_parallel == 1:
            B, L, C = x.shape
        else:
            B, T, L, C = x.shape
            assert T == self.n_parallel

        H, W = self.H, self.W
        assert L == H * W, "input feature has wrong size"

        shortcut = x
        x = self.norm1(x)
        x = x.view(B * self.n_parallel, H, W, C)

        # pad feature maps to multiples of window size
        pad_l = pad_t = 0
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        x = F.pad(x, (0, 0, pad_l, pad_r, pad_t, pad_b))
        _, Hp, Wp, _ = x.shape

        # cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(
                x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2)
            )
            attn_mask = mask_matrix
        else:
            shifted_x = x
            attn_mask = None

        # partition windows
        # nW*B, window_size, window_size, C
        x_windows = window_partition(shifted_x, self.window_size)
        # nW*B, window_size*window_size, C
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        # W-MSA/SW-MSA
        # nW*B, window_size*window_size, C
        attn_windows = self.attn(x_windows, mask=attn_mask)

        # merge windows
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, Hp, Wp)  # B H' W' C

        # reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(
                shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2)
            )
        else:
            x = shifted_x

        if pad_r > 0 or pad_b > 0:
            x = x[:, :H, :W, :].contiguous()

        if self.n_parallel == 1:
            x = x.view(B, H * W, C)
        else:
            x = x.view(B, self.n_parallel, H * W, C)

        # FFN
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x


class SwinTransformerTimeStepsBlock(nn.Module):
    """Swin Transformer Block: Feature extraction module consisting of

    a shifted window based MSA module,
    followed by a 2-layer MLP with GELU non-linearity in between.
    A LayerNorm (LN) layer is applied before each MSA module and
    each MLP, and a residual connection is applied after each module.

    Args:
        dim (int): Number of input channels.
        num_heads (int): Number of attention heads.
        window_size (int): Window size.
        shift_size (int): Shift size for SW-MSA.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float, optional): Stochastic depth rate. Default: 0.0
        act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(
        self,
        dim,
        num_heads,
        nbts,
        window_size=7,
        shift_size=0,
        mlp_ratio=4.0,
        use_time_embed=True,
        qkv_bias=True,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.nbts = nbts
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        self.use_time_embed = use_time_embed
        assert (
            0 <= self.shift_size < self.window_size
        ), "shift_size must in 0-window_size"

        self.norm1 = norm_layer(dim)
        self.time_attn = WindowTimeStepsAttention(
            dim,
            num_heads=num_heads,
            nbts=nbts,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

        self.H = None
        self.W = None

    def forward(self, x, mask_matrix):
        """Forward function.

        Args:
            x: Input feature, tensor size (B, H*W, C).
            H, W: Spatial resolution of the input feature.
            mask_matrix: Attention mask for cyclic shift.
        """

        self.nbts = x.size(1)  # To be removed

        B, T, L, C = x.shape

        H, W = self.H, self.W
        assert L == H * W, "input feature has wrong size"

        shortcut = x
        x = self.norm1(x)

        x = x.view(B * self.nbts, H, W, C)

        pad_l = pad_t = 0
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        x = F.pad(x, (0, 0, pad_l, pad_r, pad_t, pad_b))
        _, Hp, Wp, _ = x.shape

        # cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(
                x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2)
            )
            attn_mask = mask_matrix
        else:
            shifted_x = x
            attn_mask = None
        x = x.view(B, self.nbts, Hp, Wp, C)
        x_windows = window_partition_timesteps(x, self.window_size)
        # windows: (num_wind * B, T, window_size, window_size, C)
        x_windows = x_windows.view(
            -1, self.nbts, self.window_size * self.window_size, C
        )

        # W-MSA/SW-MSA
        # nW*B, window_size*window_size, C
        attn_windows = self.time_attn(x_windows)

        # merge windows
        attn_windows = attn_windows.view(
            -1, self.nbts, self.window_size, self.window_size, C
        )
        shifted_x = window_reverse_timesteps(
            attn_windows, self.window_size, Hp, Wp
        )  # B H' W' C

        # reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(
                shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2)
            )
        else:
            x = shifted_x

        if pad_r > 0 or pad_b > 0:
            x = x[:, :, :H, :W, :].contiguous()

        x = x.view(B, self.nbts, H * W, C)

        # FFN
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x


class PatchEmbed(nn.Module):
    """Image to Patch Embedding

    Args:
        patch_size (int): Patch token size. Default: 4.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

    def __init__(self, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        patch_size = to_2tuple(patch_size)
        self.patch_size = patch_size

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        """Forward function."""
        # padding
        # print("PatchEmbed inputs forward", x.shape)
        _, _, H, W = x.size()

        if W % self.patch_size[1] != 0:
            x = F.pad(x, (0, self.patch_size[1] - W % self.patch_size[1]))
        if H % self.patch_size[0] != 0:
            x = F.pad(x, (0, 0, 0, self.patch_size[0] - H % self.patch_size[0]))

        x = self.proj(x)  # B C Wh Ww
        if self.norm is not None:
            Wh, Ww = x.size(2), x.size(3)
            x = x.flatten(2).transpose(1, 2)
            x = self.norm(x)
            x = x.transpose(1, 2).view(-1, self.embed_dim, Wh, Ww)

        # print("PatchEmbed outputs forward", x.shape)
        return x


class TimeMergeLayer_1(nn.Module):
    """Merge accross Attentions"""

    def __init__(
        self,
        dim,
        depth,
        num_heads,
        mlp_ratio,
        qkv_bias,
        qk_scale,
        drop,
        attn_drop,
        drop_path,
        norm_layer,
    ):
        super().__init__()

        self.num_heads = num_heads
        self.dim = dim

        self.norm1 = norm_layer(dim)

        self.attn = MultiHeadAttention(dim, num_heads, drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, drop=drop)

    def forward(self, x):
        # print('TimeMergeLayer_1 inputs forward:', x.shape)

        B, T, N, C = x.shape
        x = x.view(B, -1, C)

        # z(l-1) = current inputs
        skip_connect = x

        x, attn = self.attn(x, x, x)

        # print('TimeMergeLayer_1 attn masks:', attn.shape)
        # print('TimeMergeLayer_1 attn outputs:', x.shape)
        # print()

        # Outputs of W-MSA + skip_connections
        x = skip_connect + self.drop_path(x)

        # Outputs goes through a Layer Normalization
        x_out = self.norm1(x)

        # Outputs goes through a MLP
        x_out = self.mlp(x_out)

        # print('TimeMergeLayer_1 after MLP:', x_out.shape)

        # Q: Why is the second skip connections not implemented/included here???????

        x_out = x_out.view(B, T, N, C)

        # print('TimeMergeLayer_1 after outputs:', x_out.shape)

        return x_out[:, -1, :, :]


class TimeStepsMergeLayer(nn.Module):
    def __init__(self, dim, nbts, norm_layer):
        super().__init__()
        self.dim = dim
        self.nbts = nbts

        self.norm1 = norm_layer(dim)
        # self.norm2 = norm_layer(dim)

    def forward(self, x):
        """
        There is a probleme here while using a Linear Layer for ts merging
        Our inputs are of unequal timesteps so using which implies a dynamic
        T*self.dim. We could probably with the alteranative with Attention merging
    
        Read more here: https://discuss.pytorch.org/t/can-i-instantiate-layers-in-forward-function/105054
        
        """  

        """ forward() method is to encapsulate the forward computational steps."""
        B, T, N, C = x.shape
        #print('nn.Linear inputs reshape:', x.shape)

        # Layer should be defined in __init__ function
        merge = nn.Linear(T * self.dim, self.dim).to(device)

        x_out = x.permute(0, 2, 1, 3).reshape(B, N, -1)

        # print('TimeStepsMergeLayer inputs reshape:', x.shape)
        x_out = merge(x_out)  # Merging done with a Dense Layer
        # print('TimeStepsMergeLayer after merge forward:', x_out.shape)
        x_out = self.norm1(x_out)
        # print('TimeStepsMergeLayer after Layer Norm forward:', x_out.shape)

        return x_out


class MultiHeadAttention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads = heads
        head_dim = dim // heads
        self.scale = head_dim**-0.5
        self.attn = None

        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(dropout)

    @property
    def unwrapped(self):
        return self

    def forward(self, q, k, v, mask=None):
        B, N, C = q.shape

        q = self.query(q).reshape(B, N, self.heads, C // self.heads).permute(0, 2, 1, 3)
        k = self.key(k).reshape(B, N, self.heads, C // self.heads).permute(0, 2, 1, 3)
        v = self.value(v).reshape(B, N, self.heads, C // self.heads).permute(0, 2, 1, 3)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        if not mask is None:
            attn += mask
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x, attn


class PatchMerging(nn.Module):
    """Patch Merging Layer
    ---> To produce a hierarchical representation, the number of
        tokens is reduced by patch merging layers as the network
        gets deeper.

    Args:
        dim (int): Number of input channels.
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x, H, W):
        """Forward function.

        Args:
            x: Input feature, tensor size (B, H*W, C).
            H, W: Spatial resolution of the input feature.
        """

        # print('PatchMerging inputs forward shape:', x.shape)

        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"

        x = x.view(B, H, W, C)

        # padding
        pad_input = (H % 2 == 1) or (W % 2 == 1)
        if pad_input:
            x = F.pad(x, (0, 0, 0, W % 2, 0, H % 2))

        x0 = x[:, 0::2, 0::2, :]  # B H/2 W/2 C
        x1 = x[:, 1::2, 0::2, :]  # B H/2 W/2 C
        x2 = x[:, 0::2, 1::2, :]  # B H/2 W/2 C
        x3 = x[:, 1::2, 1::2, :]  # B H/2 W/2 C
        x = torch.cat([x0, x1, x2, x3], -1)  # B H/2 W/2 4*C
        x = x.view(B, -1, 4 * C)  # B H/2*W/2 4*C

        x = self.norm(x)
        x = self.reduction(x)

        # print('PatchMerging outputs forward shape:', x.shape)
        return x


class BasicLayer(nn.Module):
    """A basic Swin Transformer layer for one stage.

    Args:
        dim (int): Number of feature channels
        depth (int): Depths of this stage.
        num_heads (int): Number of attention head.
        window_size (int): Local window size. Default: 7.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim. Default: 4.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
    """

    def __init__(
        self,
        dim,
        depth,
        num_heads,
        window_size=7,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        downsample=None,
        use_checkpoint=False,
    ):
        super().__init__()
        self.window_size = window_size
        self.shift_size = window_size // 2
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList(
            [
                SwinTransformerBlock(
                    dim=dim,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if (i % 2 == 0) else window_size // 2,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=drop_path[i]
                    if isinstance(drop_path, list)
                    else drop_path,
                    norm_layer=norm_layer,
                )
                for i in range(depth)
            ]
        )

        # patch merging layer
        if downsample is not None:
            self.downsample = downsample(dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x, H, W):
        """Forward function.

        Args:
            x: Input feature, tensor size (B, H*W, C).
            H, W: Spatial resolution of the input feature.
        """

        # calculate attention mask for SW-MSA
        Hp = int(math.ceil(H / self.window_size)) * self.window_size
        Wp = int(math.ceil(W / self.window_size)) * self.window_size
        img_mask = torch.zeros((1, Hp, Wp, 1), device=x.device)  # 1 Hp Wp 1
        h_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        w_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1

        # nW, window_size, window_size, 1
        mask_windows = window_partition(img_mask, self.window_size)
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(
            attn_mask == 0, float(0.0)
        )

        for blk in self.blocks:
            blk.H, blk.W = H, W
            # SL: Auskommentiert!
            # if self.use_checkpoint:
            #     x = checkpoint.checkpoint(blk, x, attn_mask)
            # else:
            #     x = blk(x, attn_mask)
            x = blk(x, attn_mask)

        if self.downsample is not None:
            x_down = self.downsample(x, H, W)
            Wh, Ww = (H + 1) // 2, (W + 1) // 2
            return x, H, W, x_down, Wh, Ww
        else:
            return x, H, W, x, H, W


class BasicTimeLayer(nn.Module):
    def __init__(
        self,
        dim,
        depth,
        num_heads,
        nbts,
        window_size=7,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        downsample=None,
        use_time_embed=True,
    ):
        super().__init__()
        self.window_size = window_size
        self.shift_size = window_size // 2
        self.depth = depth
        self.use_time_embed = use_time_embed
        self.nbts = nbts

        self.blocks = nn.ModuleList()
        for i in range(depth):
            layer_2d = SwinTransformerBlock(
                dim=dim,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
            )
            layer_time = SwinTransformerTimeStepsBlock(
                dim=dim,
                num_heads=num_heads,
                nbts=nbts,
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
            )

            self.blocks.append(layer_2d)
            self.blocks.append(layer_time)

        # patch merging layer
        if downsample is not None:
            self.downsample = downsample(dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x, H, W):
        """Forward function.

        Args:
            x: Input feature, tensor size (B, H*W, C).
            H, W: Spatial resolution of the input feature.
        """
        # print('BasicTimeLayer inputs forward', x.shape)

        self.nbts = x.size(1)  # To be removed

        # calculate attention mask for SW-MSA
        Hp = int(math.ceil(H / self.window_size)) * self.window_size
        Wp = int(math.ceil(W / self.window_size)) * self.window_size
        img_mask = torch.zeros((1, Hp, Wp, 1), device=x.device)  # 1 Hp Wp 1
        h_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        w_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1

        # nW, window_size, window_size, 1
        mask_windows = window_partition(img_mask, self.window_size)
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(
            attn_mask == 0, float(0.0)
        )

        counter = 0
        for blk in self.blocks:
            blk.H, blk.W = H, W
            counter += 1
            if counter % 2 == 0:
                x = blk(x, attn_mask)
            else:
                blk_outs = []
                for i in range(self.nbts):
                    blk_outs.append(blk(x[:, i, :, :], attn_mask))
                x = torch.stack(blk_outs, 1)

        if self.downsample is not None:
            x_down_list = [
                self.downsample(x[:, i, :, :], H, W) for i in range(self.nbts)
            ]
            x_down = torch.stack(x_down_list, 1)
            Wh, Ww = (H + 1) // 2, (W + 1) // 2
            return x, H, W, x_down, Wh, Ww
        else:
            return x, H, W, x, H, W


## Swin Transformer for Time series


class SwinTransformerTimeSteps(nn.Module):

    """Swin Transformer backbone for handling Satellite Time Series
        A PyTorch impl of : `Swin Transformer: Hierarchical Vision Transformer using Shifted Windows`  -
          https://arxiv.org/pdf/2103.14030

    # The emcoder here produces one single output per stage and all of them will have be fused by the decode
    # obtain a better segmenation map
          
    Args:
        patch_size (int | tuple(int)): Patch size. Default: 4.
        in_chans (int): Number of input image channels. Default: 10.
        embed_dim or C (int): Number of linear projection output channels. Default: 96.
                    It is the capacity of the model because it determines the parameter size
                    or the amount of hidden units in the fully connected layers.
                    summary; C= capacity or size of our Transformer model, for BERT base model
                    has C=768 for vector representations

        depths (tuple[int]): Depths of each Swin Transformer stage.
        num_heads (tuple[int]): Number of attention head of each stage.
        window_size (int): Window size. Default: 7.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim. Default: 4.
        qkv_bias (bool): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float): Override default qk scale of head_dim ** -0.5 if set.
        drop_rate (float): Dropout rate.
        attn_drop_rate (float): Attention dropout rate. Default: 0.
        drop_path_rate (float): Stochastic depth rate. Default: 0.2.
        norm_layer (nn.Module): Normalization layer. Default: nn.LayerNorm.
        merge_after_stage: merging of ts each after stage (1: after stae 1, 2: after stage 2)
        timesteps_merge_option : 0: Attention, 1: Linear Layer (default=1)
        use_te: use temporal emdeddings default: True
        ape (bool): If True, add absolute position embedding to the patch embedding. Default: False.
        patch_norm (bool): If True, add normalization after patch embedding. Default: True.
        out_indices (Sequence[int]): Output from which stages.
        frozen_stages (int): Stages to be frozen (stop grad and set eval mode).
            -1 means not freezing any parameters.
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
    """

    def __init__(
        self,
        img_size,
        patch_size,
        in_chans,
        embed_dim,
        depths,
        num_heads,
        window_size,
        mlp_ratio,
        nbts,
        merge_after_stage,  # merging of ts each after stage 1
        timesteps_merge_option,  # default = 1 (linear layer)
        use_te=True,  # False
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.2,
        norm_layer=nn.LayerNorm,
        patch_norm=True
    ):
        super().__init__()

        self.img_size = img_size
        self.in_chans = in_chans
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.use_te = use_te
        self.patch_norm = patch_norm
        self.out_indices = [i for i in range(0, self.num_layers)]
        self.merge_after_stage = merge_after_stage
        self.timesteps_merge_option = timesteps_merge_option
        self.nbts = nbts

        self.patch_embed = PatchEmbed(
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None,
        )

        self.pos_drop = nn.Dropout(p=drop_rate)
        # stochastic depth
        dpr = [
            x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))
        ]  # stochastic depth decay rule

        # build layers
        self.layers = nn.ModuleList()

        # build layer for merging time series
        for i_layer in range(self.merge_after_stage):
            layer = BasicTimeLayer(
                dim=int(embed_dim * 2**i_layer),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                nbts=nbts,
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]) : sum(depths[: i_layer + 1])],
                norm_layer=norm_layer,
                downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
            )
            self.layers.append(layer)

        # build standard layers per Swin layers
        for i_layer in range(self.merge_after_stage, self.num_layers):
            layer = BasicLayer(
                dim=int(embed_dim * 2**i_layer),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]) : sum(depths[: i_layer + 1])],
                norm_layer=norm_layer,
                downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
            )
            self.layers.append(layer)

        num_features = [int(embed_dim * 2**i) for i in range(self.num_layers)]
        self.num_features = num_features

        # print('timesteps_merge_option:', self.timesteps_merge_option)

        if timesteps_merge_option == 0:
            self.time_merge = TimeMergeLayer_1(
                dim=int(embed_dim * 2 ** (self.merge_after_stage)),
                depth=depths[self.merge_after_stage - 1],
                num_heads=num_heads[self.merge_after_stage - 1],
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=0.2,
                norm_layer=norm_layer,
            )
        else:
            self.time_merge = TimeStepsMergeLayer(
                int(embed_dim * 2 ** (self.merge_after_stage)), self.nbts, norm_layer
            )

        # add a norm layer for each output
        for i_layer in self.out_indices:
            layer = norm_layer(num_features[i_layer])
            layer_name = f"norm{i_layer}"
            self.add_module(layer_name, layer)

    def init_weights(self, pretrained=None):
        """Initialize the weights in backbone.

        Args:
            pretrained (str, optional): Path to pre-trained weights.
                Defaults to None.
        """

        def _init_weights(m):
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=0.02)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

    def forward(self, x, batch_positions):
        """Forward function."""
        self.nbts = x.size(2)  # To be removed
        # print('self.nbts:',  self.nbts)
        dates = batch_positions
        # print('SwinTransformerTimeSteps inputs forward', x.shape)

        # print('size dates:', dates.shape)
        # print('dates:', dates)

        # include time emdedding
        time_embed = time_embedding(dates, self.nbts, self.embed_dim)
        embedded = [self.patch_embed(x[:, :, i, :, :]) for i in range(self.nbts)]

        # print('Time embeddings:', time_embed.shape)
        # print('Position embeddings:', embedded[0].shape)
        # print()

        x = torch.stack(embedded, 1)
        Wh, Ww = x.size(-2), x.size(-1)
        x = x.flatten(-2).transpose(-2, -1)

        # To be checked ??????????
        if self.use_te:
            time_embed = torch.stack(
                [
                    time_embed[:, i, :].unsqueeze(1).repeat(1, Wh * Ww, 1)
                    for i in range(self.nbts)
                ],
                1,
            )
            time_embed = time_embed.to(x.device)
            x = x + time_embed
            # print('Time + spatial embeddings:', time_embed.shape)

        x = self.pos_drop(x)

        outs = []

        for i in range(self.num_layers):
            layer = self.layers[i]
            x_out, H, W, x, Wh, Ww = layer(x, Wh, Ww)

            if i in self.out_indices:
                norm_layer = getattr(self, f"norm{i}")
                x_out = norm_layer(x_out)

                if i < self.merge_after_stage:
                    out = (
                        x_out.view(-1, self.nbts, H, W, self.num_features[i])
                        .permute(0, 1, 4, 2, 3)
                        .contiguous()
                    )  # torch.Size([4, 12, 96, 10, 10])
                    # print('-----------------')
                    # print('----------------:', out.shape)

                else:
                    out = (
                        x_out.view(-1, H, W, self.num_features[i])
                        .permute(0, 3, 1, 2)
                        .contiguous()
                    )  #  torch.Size([4, 192, 5, 5])
                    # print('++++++++++++++++++')
                    # print('++++++++++++++++++:', out.shape)
                outs.append(out)

                if i == self.merge_after_stage - 1 and self.num_layers != self.merge_after_stage:
                    x = self.time_merge(x)

        # Outputs per stage where C=96 is the channel number of hidden layer or latent vector size
        # 1st stage: torch.Size([4, 96, 20, 20])
        # 2nd stage: torch.Size([4, 192, 10, 10])
        # 3rd stage: torch.Size([4, 384, 5, 5])
        # 4th stage: torch.Size([4, 768, 3, 3])

        # print("enc 0:", outs[0].shape) # feature map ((H/4 × W/4) × 64)
        # print("enc 1:", outs[1].shape)
        # print("enc 2:", outs[2].shape)
        # print("enc 3:", outs[3].shape)

        # print('SwinTransformerTimeSteps outputs forward', outs[0].shape)
        return outs


########################## Swin Transformer End #####################################
