import torch
from torch import Tensor
from torch.nn import Module, GELU, Conv2d, Sequential


import satlaspretrain_models
from satlaspretrain_models.model import Model
from satlaspretrain_models.utils import (
    Backbone
)


class SegmentHead(Module):
    """I am not huge fan of satlas pretrains for binary class, so this is mine lol - same but supports single channel outputs

    Args:
        Module (_type_): _description_
    """

    def __init__(self, num_channels: int = 1, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.layers = Sequential(
            Conv2d(128, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            GELU(),
            Conv2d(
                128, num_channels, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)
            ),
        )

        self.__initialize_weights()

    def __initialize_weights(self) -> None:
        for name, module in self.named_modules():
            if isinstance(module, Conv2d):
                torch.nn.init.normal_(module.weight, mean=0, std=0.02)

                if module.bias is not None:
                    torch.nn.init.constant_(
                        module.bias, val=0.01
                    )  # may want to chnage based on prior, from the great paper on focal loss

    def forward(self, image_list, x: Tensor, dummy: None) -> Tensor:

        return self.layers(x[0]), None


class SatlasPretrainSegmenter(Model):
    """just wraps loading from hf or loading existing model weights a touch more neatly

    Args:
        Model (_type_): _description_
    """

    def __init__(self, num_channels=3, num_categories: int = 1, weights=None):
        super().__init__(
            num_channels,
            False,
            Backbone.SWINB,
            True,
            satlaspretrain_models.Head.SEGMENT,
            num_categories,
            weights,
        )

        self.num_categories = num_categories

    def replace_head(self):
        """replaces the default seg head with one that I like better and works with 1 class binary case easier, single channel"""

        self.head = SegmentHead(num_channels=self.num_categories)
