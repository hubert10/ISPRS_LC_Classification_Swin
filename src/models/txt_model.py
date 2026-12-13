import torch
import torch.nn as nn
import torchvision.transforms as T
import segmentation_models_pytorch as smp
from src.models.utae_model import UTAE
from src.utils.utils_fusion import *
from src.models.swin_segmentation import SwinSegmentation


class TimeTextureFlair(nn.Module):
    """
    U-Tae implementation for Sentinel-2 super-patch;
    U-Net smp implementation for aerial imagery;
    Added U-Tae feat maps as attention to encoder featmaps of UNet.
    """

    def __init__(
        self,
        config,
    ):
        super(TimeTextureFlair, self).__init__()

        self.arch_vhr = smp.create_model(
            arch="unet",
            encoder_name="resnet34",
            classes=config["num_classes"],
            in_channels=config["num_channels_aerial"],
        )

        self.arch_hr = SwinSegmentation(
            img_size=config["img_size"],
            patch_size=config["patch_size"],
            in_chans=config["in_chans"],
            embed_dim=config["embed_dim"],
            uper_head_dim=config[
                "uper_head_dim"
            ],  # decoder internal dimension - default=512
            depths=config["depths"],
            num_heads=config["num_heads"],
            encoder_widths=config["encoder_widths"],
            window_size=config["window_size"],
            mlp_ratio=config["mlp_ratio"],
            num_classes=config["num_classes"],
            use_te=config["use_te"],
            nbts=config["nbts"],
            merge_after_stage=config["merge_after_stage"],
            timesteps_merge_option=config["timesteps_merge_option"],
            # decoder=config["decoder"],

        )

        self.arch_hrr = UTAE(
            input_dim=config["num_channels_sat"],
            encoder_widths=config["encoder_widths"],
            decoder_widths=config["decoder_widths"],
            out_conv=config["out_conv"],
            str_conv_k=config["str_conv_k"],
            str_conv_s=config["str_conv_s"],
            str_conv_p=config["str_conv_p"],
            agg_mode=config["agg_mode"],
            encoder_norm=config["encoder_norm"],
            n_head=config["n_head"],
            d_model=config["d_model"],
            d_k=config["d_k"],
            encoder=False,
            return_maps=True,
            pad_value=config["pad_value"],
            padding_mode=config["padding_mode"],
        )
        # print('encoder_widths', self.arch_hr.encoder_widths[0])
        # print('out_channels', self.arch_vhr.encoder.out_channels)

        self.fm_utae_featmap_cropped = FM_cropped(
            self.arch_hr.encoder_widths[0],
            list(self.arch_vhr.encoder.out_channels),
        )
        self.fm_utae_featmap_collapsed = FM_collapsed(
            self.arch_hr.encoder_widths[0],
            list(self.arch_vhr.encoder.out_channels),
        )

        if config["aerial_metadata"] == True:
            i = 512
            last_spatial_dim = int(
                [
                    (i := i / 2)
                    for u in range(len(self.arch_vhr.encoder.out_channels) - 1)
                ][-1]
            )
            self.mtd_mlp = mtd_encoding_mlp(
                config["geo_enc_size"] + 13, last_spatial_dim
            )

        # Upsample SITS (10m GSD) to match the GSD of Aerial imagery(20 cm) before fusion
        self.reshape_utae_output = nn.Sequential(
            nn.Upsample(size=(512, 512), mode="bilinear"),
            nn.Conv2d(self.arch_hr.encoder_widths[0], config["num_classes"], 1),
        )

    def forward(self, config, bpatch, bspatch, dates, metadata):
        # print('bspatch::', bspatch.shape)
        # print('dates::', dates)

        # ### encoded feature maps and utae outputs
        # utae_out, utae_fmaps_dec = self.arch_hr(
        #     bspatch, batch_positions=dates
        # )  ### utae class scores and feature maps

        # utae_fmaps_dec = self.arch_hr(
        #     bspatch,  batch_positions=dates
        # )  ### utae class scores and feature maps

        utae_fmaps_dec = self.arch_hr(
            bspatch, batch_positions=dates
        )  ### utae class scores and feature maps

        unet_fmaps_enc = self.arch_vhr.encoder(bpatch)  ### unet feature maps

        # print('unet_fmaps_enc', unet_fmaps_enc)
        ### aerial metadata encoding and adding to u-net feature maps
        if config["aerial_metadata"] == True:
            x_enc = self.mtd_mlp(metadata)
            x_enc = (
                x_enc.unsqueeze(1)
                .unsqueeze(-1)
                .repeat(
                    1, unet_fmaps_enc[-1].size()[1], 1, unet_fmaps_enc[-1].size()[-1]
                )
            )
            unet_fmaps_enc[-1] = torch.add(unet_fmaps_enc[-1], x_enc)

        ### cropped fusion module
        transform = T.CenterCrop((10, 10))
        # utae_last_fmaps_reshape_cropped = transform(utae_fmaps_dec[-1])

        utae_last_fmaps_reshape_cropped = transform(utae_fmaps_dec)
        utae_last_fmaps_reshape_cropped = self.fm_utae_featmap_cropped(
            utae_last_fmaps_reshape_cropped, [i.size()[-1] for i in unet_fmaps_enc]
        )

        ### collapsed fusion module
        # utae_fmaps_dec_squeezed = torch.mean(utae_fmaps_dec[-1][0], dim=(-2, -1))
        utae_fmaps_dec_squeezed = torch.mean(utae_fmaps_dec[0], dim=(-2, -1))
        utae_last_fmaps_reshape_collapsed = self.fm_utae_featmap_collapsed(
            utae_fmaps_dec_squeezed, [i.size()[-1] for i in unet_fmaps_enc]
        )  ### reshape last feature map of utae to match feature maps enc. unet

        ### adding cropped/collasped
        utae_last_fmaps_reshape = [
            torch.add(i, j)
            for i, j in zip(
                utae_last_fmaps_reshape_cropped, utae_last_fmaps_reshape_collapsed
            )
        ]

        # Adding U-TAE feat. masks to UNet feat. maps in encoder part

        # we propose an attention-based scheme which only
        # processes the temporal dimension at the lowest feature map
        # resolution, but is able to utilize the predicted temporal
        # attention masks at all resolutions simultaneously.

        ### modality dropout
        if torch.rand(1) > config["drop_utae_modality"]:
            unet_utae_fmaps = [
                torch.add(i, j) for i, j in zip(unet_fmaps_enc, utae_last_fmaps_reshape)
            ]  ### add utae mask to unet feats map
        else:
            unet_utae_fmaps = unet_fmaps_enc

        ### u-net decoding
        unet_out = self.arch_vhr.decoder(*unet_utae_fmaps)  ### unet decoder
        unet_out = self.arch_vhr.segmentation_head(unet_out)  ### unet class scores

        ### reshape utae output to annotation shape
        transform = T.CenterCrop((10, 10))
        # utae_last_fmaps_reshape = transform(utae_fmaps_dec[-1])
        utae_last_fmaps_reshape = transform(utae_fmaps_dec)

        utae_out = self.reshape_utae_output(utae_last_fmaps_reshape)
        # torch.Size([2, 13, 512, 512]) torch.Size([2, 13, 512, 512]

        # print()
        # print('TimeTextureFlair outputs utae_out', utae_out.shape)
        # print('TimeTextureFlair outputs unet_out', unet_out.shape)

        return utae_out, unet_out
