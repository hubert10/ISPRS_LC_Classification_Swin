import torch
import torch.nn as nn
import torch.nn.functional as F
from src.models.decoders.uper_head import UPerHeadTimeSteps
from src.models.encoders.swin_transformer import SwinTransformerTimeSteps

########################## 2nd Combined Segmentation Module: Encoder + Decoder ####################

########################## Encoders: Swin Transformer Start #####################################
# II. SwinSegmentation Architecture (Encoder + Decoder)
# An encoder is implemented here;
# 1. SwinTransformerTimeSteps(For timeseries) (Swintime)
# A decoder is implemented here;
# 1. UPerHeadTimeSteps
# Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
# Description: It uses shifted window approach for computing self-attention
# Adapated from https://github.com/microsoft/Swin-Transformer/blob/main/models/swin_transformer.py
# Paper associated to it https://ieeexplore.ieee.org/document/9710580


class SwinSegmentation(nn.Module):
    def __init__(
        self,
        img_size,
        patch_size,
        in_chans,
        embed_dim,
        uper_head_dim,
        window_size,
        depths,
        num_heads,
        encoder_widths,
        mlp_ratio,
        num_classes,
        merge_after_stage,
        timesteps_merge_option,
        use_te,
        nbts,  # number of inputs time series (default=12, one image per month across the year)
    ):
        super().__init__()
        self.backbone_dims = [embed_dim * 2**i for i in range(len(depths))]
        self.img_size = img_size
        self.ptsz = patch_size
        self.num_classes = num_classes
        self.nbts = nbts
        self.encoder_widths = encoder_widths
        self.window_size = window_size

        self.backbone = SwinTransformerTimeSteps(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            depths=depths,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            nbts=nbts,
            merge_after_stage=merge_after_stage,
            timesteps_merge_option=timesteps_merge_option,
            use_te=use_te,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=0.2,
        )

        self.decode_head = UPerHeadTimeSteps(
            self.backbone_dims,
            uper_head_dim,
            num_classes,
            merge_after_stage=merge_after_stage,
            dropout_ratio=0.1,
        )

    def forward(self, x, batch_positions=None):
        # print()
        # print("Swin Segmentation inputs network encoder", x.shape)
        x = x.permute(0, 2, 1, 3, 4)
        sz = x.size()[-2:]
        # print("self.backbone network encoder", x.shape)
        x_enc = self.backbone(x, batch_positions)
        # print('enc 0:', x_enc[0].shape)
        # print('enc 1:', x_enc[1].shape)
        # print('enc 2:', x_enc[2].shape)
        # print('enc 3:', x_enc[3].shape)
        x_dec = self.decode_head(x_enc)
        # print("x_dec", type(x_dec))
        # print("sz +++++++++++++++++++++", sz)

        # print('Decoder outputs forward', x_dec.shape)

        # temporal_aggregator = Temporal_Aggregator(mode='agg_mode')
        x_dec = torch.sum(x_dec, dim=(1))# / (x_dec.shape[0] * x_dec.shape[1])

        # print('Decoder outputs average', x_dec.shape)

        x_out = F.interpolate(x_dec, sz, mode="bilinear", align_corners=False)
        # x = self.auxillary_head(x)
        # print("x_out ----------------------", x_out.shape)

        # x_out = F.interpolate(x_dec, self.nbts, sz, mode="bilinear", align_corners=False)

        # print("Swin Segmentation outputs network decoder", x_out.shape)
        return x_out
