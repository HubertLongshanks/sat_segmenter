import torch
from torch.nn import (
    GELU,
    Conv2d,
    Module,
    Sequential,
    GroupNorm,
)
from torch import Tensor
from transformers import AutoBackbone, AutoImageProcessor


class DINOV3_SEG_HEAD(Module):
    def __init__(
        self,
        embed_dim: int = 1024,
        num_classes: int = 1,
        proj_dim: int = 128,
        *args,
        **kwargs
    ):
        super().__init__(*args, **kwargs)

        self.num_classes = num_classes

        embed_dim = 1024

        self.proj_1 = Conv2d(embed_dim, proj_dim, kernel_size=1)
        self.proj_2 = Conv2d(embed_dim, proj_dim, kernel_size=1)
        self.proj_3 = Conv2d(embed_dim, proj_dim, kernel_size=1)
        self.proj_4 = Conv2d(embed_dim, proj_dim, kernel_size=1)

        self.fusion = Sequential(
            Conv2d(proj_dim * 4, 256, kernel_size=3, padding=1, bias=False),
            GroupNorm(16, 256),
            GELU(),
        )

        self.upsample1 = self._make_up_block(256, 128)  # 32 -> 64
        self.upsample2 = self._make_up_block(128, 64)  # 64 -> 128
        self.upsample3 = self._make_up_block(64, 32)  # 128 -> 256
        self.upsample4 = self._make_up_block(32, 32)  # 256 -> 512

        self.final = Conv2d(32, num_classes, kernel_size=1)

    def _make_up_block(self, in_channels, out_channels):
        return Sequential(
            torch.nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            GroupNorm(
                num_groups=2 if out_channels == 32 else 4, num_channels=out_channels
            ),
            GELU(),
        )

    def forward(self, feature_maps: Tensor) -> Tensor:

        f1 = self.proj_1(feature_maps[0])
        f2 = self.proj_2(feature_maps[1])
        f3 = self.proj_3(feature_maps[2])
        f4 = self.proj_4(feature_maps[3])

        x = torch.cat([f1, f2, f3, f4], dim=1)  # (B, 512, 32, 32)

        # Mix the multi-scale features
        x = self.fusion(x)  # (B, 256, 32, 32)

        x = self.upsample1(x)  # (B, 128, 64, 64)
        x = self.upsample2(x)  # (B, 64, 128, 128)
        x = self.upsample3(x)  # (B, 32, 256, 256)
        x = self.upsample4(x)  # (B, 32, 512, 512)

        x = self.final(x)

        return x


class DinoV3SatSegModel(Module):
    def __init__(self, num_classes: int = 1, proj_dim: int = 128, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.segmentation_head = DINOV3_SEG_HEAD(
            num_classes=num_classes, proj_dim=proj_dim
        )

        self.init_params()

        # Load Backbone
        self.backbone = AutoBackbone.from_pretrained(
            "facebook/dinov3-vitl16-pretrain-sat493m", out_indices=(5, 11, 17, 23)
        )
        self.processor = AutoImageProcessor.from_pretrained(
            "facebook/dinov3-vitl16-pretrain-sat493m"
        )
        self.backbone.eval()
        self.backbone.requires_grad_(False)

    def init_params(self) -> None:
        for module in self.modules():
            if isinstance(module, GroupNorm):
                torch.nn.init.constant_(module.bias, 0.0)
                torch.nn.init.constant_(module.weight, 1.0)
            elif isinstance(module, Conv2d):
                torch.nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    torch.nn.init.constant_(module.bias, 0.0)

        torch.nn.init.normal_(self.segmentation_head.final.weight, mean=0, std=0.01)
        if self.segmentation_head.final.bias is not None:
            torch.nn.init.constant_(self.segmentation_head.final.bias, 0.0)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x: Tensor) -> Tensor:

        x = self.processor(
            images=x, return_tensors="pt", size={"height": 512, "width": 512}
        ).to(next(self.backbone.parameters()).device)

        feature_maps = self.backbone(**x).feature_maps

        return self.segmentation_head(feature_maps)
