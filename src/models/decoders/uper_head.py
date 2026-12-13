import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from abc import ABCMeta
import warnings
from src.models.base_layers import ConvModule
from src.utils.utils_models import resize
from src.models.decoders.ppm import PPM


class UPerHeadTimeSteps(nn.Module, metaclass=ABCMeta):
    """Unified Perceptual Parsing for Scene Understanding.

    This head is the implementation of `UPerNet
    <https://arxiv.org/abs/1807.10221>`_.
    <https://jonathan-hui.medium.com/understanding-feature-pyramid-networks-for-object-detection-fpn-45b227b9106c>

    Args:
        pool_scales (tuple[int]): Pooling scales used in Pooling Pyramid
            Module applied on the last feature. Default: (1, 2, 3, 6).
    """

    def __init__(
        self,
        in_channels,
        channels,
        num_classes,
        in_index=-1,
        merge_after_stage=1,
        input_transform=None,
        pool_scales=(1, 2, 3, 6),
        dropout_ratio=0.1,
        align_corners=False,
        **kwargs,
    ):
        super().__init__()
        # PSP Module
        self.in_channels = in_channels
        self.channels = channels
        self.merge_after_stage = merge_after_stage
        self.align_corners = align_corners

        self.psp_modules = PPM(
            pool_scales,
            self.in_channels[-1],
            self.channels,
            align_corners=self.align_corners,
        )
        self.bottleneck = ConvModule(
            self.in_channels[-1] + len(pool_scales) * self.channels,
            self.channels,
            3,
            padding=1,
        )

        # FPN Module
        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()

        for in_channels in self.in_channels[:-1]:  # skip the top layer
            l_conv = ConvModule(in_channels, self.channels, 1, inplace=False)
            fpn_conv = ConvModule(
                self.channels, self.channels, 3, padding=1, inplace=False
            )
            self.lateral_convs.append(l_conv)
            self.fpn_convs.append(fpn_conv)

        self.fpn_bottleneck = ConvModule(
            len(self.in_channels) * self.channels, self.channels, 3, padding=1
        )

        self.conv_seg = nn.Conv2d(channels, num_classes, kernel_size=1)

        if dropout_ratio > 0:
            self.dropout = nn.Dropout2d(dropout_ratio)
        else:
            self.dropout = None

        # Instead of classification, return desired features maps
        self.conv_feat_map = nn.Conv2d(channels, 64, kernel_size=1)

        if dropout_ratio > 0:
            self.dropout = nn.Dropout2d(dropout_ratio)
        else:
            self.dropout = None

    # def psp_forward(self, inputs):
    #     """Forward function of PSP module."""
    #     x = inputs[-1]
    #     psp_outs = [x]
    #     psp_outs.extend(self.psp_modules(x))
    #     psp_outs = torch.cat(psp_outs, dim=1)
    #     output = self.bottleneck(psp_outs)

    #     return output


    def psp_forward(self, inputs):
        """Forward function of PSP module."""
        # normale size von x:   B, C, H, W      jetzt: B, T, C, H, W
        x = inputs[-1]   # hier nur input aus letztem Encoder layer -> zus. T als dim wenn merge == num layer

        if self.merge_after_stage == len(inputs): # T as additional dimension
            T = x.shape[1]
            C = x.shape[2]
            H, W = x.shape[-2:]

            x_in = x.view(-1, C, H, W)
            psp_outs = [x_in]
            psp_outs.extend(self.psp_modules(x_in))
            psp_outs = torch.cat(psp_outs, dim=1)
            output = self.bottleneck(psp_outs)
            output = output.view(-1, T, self.channels, H, W)

        else:
            psp_outs = [x]
            psp_outs.extend(self.psp_modules(x))
            psp_outs = torch.cat(psp_outs, dim=1)
            output = self.bottleneck(psp_outs)

        return output

    def cls_seg(self, feat):
        """Classify each pixel."""
        if self.dropout is not None:
            feat = self.dropout(feat)
            output = self.conv_seg(feat)
            return output

    def last_feat_map_seg(self, feat):
        """Classify each pixel."""
        if self.dropout is not None:
            feat = self.dropout(feat)
            output = self.conv_feat_map(feat)
            return output

    def forward(self, inputs):
        """Forward function."""
        # print('UPerHeadTimeSteps inputs forward', inputs[0].shape)

        n_latconvs = len(self.lateral_convs)
        laterals = []

        for i in range(n_latconvs):
            lateral_conv = self.lateral_convs[i]

            if i < self.merge_after_stage:
                T = inputs[i].shape[1]
                H, W = inputs[i].shape[-2:]

                x_in = inputs[i].view(-1, self.in_channels[i], H, W)
                lat = lateral_conv(x_in)
                lat = lat.view(-1, T, self.channels, H, W)
            else:
                lat = lateral_conv(inputs[i])

            laterals.append(lat)

        laterals.append(self.psp_forward(inputs))

        # build top-down path
        used_backbone_levels = len(laterals)
        # print("laterals", laterals[0].shape)
        laterals_out = laterals.copy()

        for i in range(used_backbone_levels - 1, 0, -1):
            prev_shape = laterals[i - 1].shape[-2:]
            if i == self.merge_after_stage:
                T = laterals[i - 1].shape[1]
                lat_out = [
                    laterals[i - 1][:, t, :, :, :]
                    + resize(
                        laterals[i],
                        size=prev_shape,
                        mode="bilinear",
                        align_corners=self.align_corners,
                    )
                    for t in range(T)
                ]
                laterals_out[i - 1] = torch.stack(lat_out, 1)
            elif i < self.merge_after_stage:
                T = laterals[i - 1].shape[1]
                lat_out = [
                    laterals[i - 1][:, t, :, :, :]
                    + resize(
                        laterals[i][:, t, :, :, :],
                        size=prev_shape,
                        mode="bilinear",
                        align_corners=self.align_corners,
                    )
                    for t in range(T)
                ]
                laterals_out[i - 1] = torch.stack(lat_out, 1)
            else:
                laterals_out[i - 1] = laterals[i - 1] + resize(
                    laterals[i],
                    size=prev_shape,
                    mode="bilinear",
                    align_corners=self.align_corners,
                )

        # print('laterals_out out', laterals_out[0].shape)
        # print('laterals_out[i].shape[1]', laterals_out[i].shape[1])
        # build outputs
        fpn_outs = []

        for i in range(used_backbone_levels - 1):
            fpn_conv = self.fpn_convs[i]
            if i < self.merge_after_stage:
                T = laterals_out[i].shape[1]
                H, W = laterals_out[i].shape[-2:]
                lats = laterals_out[i].view(-1, self.channels, H, W)
                fpn_out = fpn_conv(lats)
                fpn_out = fpn_out.view(-1, T, self.channels, H, W)
                # fpn_out = [self.fpn_convs[i](lats[:,t,:,:,:]) for t in range(T)]
                # fpn_outs.append(torch.stack(fpn_out, 1))
            else:
                fpn_out = fpn_conv(laterals_out[i])

            fpn_outs.append(fpn_out)
            # self.fpn_convs[i](laterals_out[i])
            # for i in range(used_backbone_levels - 1)

        # append psp feature
        fpn_outs.append(laterals_out[-1])

        # print('fpn_outs append psp features', fpn_outs[0].shape)

        for i in range(used_backbone_levels - 1, 0, -1):
            H, W = fpn_outs[0].shape[-2:]
            if i < self.merge_after_stage:
                T = fpn_outs[i].shape[1]
                Hh, Ww = fpn_outs[i].shape[-2:]
                fpn_outs[i] = resize(
                    fpn_outs[i].view(-1, self.channels, Hh, Ww),
                    size=(H, W),
                    mode="bilinear",
                    align_corners=self.align_corners,
                )
                fpn_outs[i] = fpn_outs[i].view(-1, T, self.channels, H, W)
            else:
                fpn_outs[i] = resize(
                    fpn_outs[i],
                    size=(H, W),
                    mode="bilinear",
                    align_corners=self.align_corners,
                )

        T = fpn_outs[0].shape[1]  # Get the timesteps of feature maps
        fpn_out_timestep = fpn_outs.copy()  # torch.Size([4, 12, 512, 10, 10])

        # segmented = []
        feat_maps = []

        for t in range(T):
            for i in range(self.merge_after_stage):
                fpn_out_timestep[i] = fpn_outs[i][:, t, :, :, :]

            # concatinate on temporal dimension
            fpn_outs_cat = torch.cat(
                fpn_out_timestep, dim=1
            )  # torch.Size([4, 2048, 10, 10])

            output = self.fpn_bottleneck(fpn_outs_cat)  # torch.Size([4, 512, 10, 10])

            # TODO: TO BE IGNORED BECAUSE: at this level
            # we don't want to return class scores but rather
            # last feature maps of the decoder
            # segmented.append(self.cls_seg(output))

            feat_maps.append(
                self.last_feat_map_seg(output)
            )  # torch.Size([4, 12, 64, 10, 10])

        outputs = torch.stack(feat_maps, 1)  # torch.Size([4, 12, 64, 10, 10])
        # print()
        # print('UPerHeadTimeSteps outputs forward', outputs.shape)
        return outputs
