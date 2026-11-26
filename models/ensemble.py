import torch
from torch.nn import Conv2d, Sequential, GELU, GroupNorm
from torch import Tensor
from torch.nn.functional import sigmoid

from .DinoV3SatSegModel import DinoV3SatSegModel
from .satlas_model import SatlasPretrainSegmenter


class EnsembleSatSegmenterModel(torch.nn.Module):
    def __init__(
        self,
        satlas_weights: str = None,
        dino_weights: str = None,
        *args,
        **kwargs,
    ):
        """A class that encapsulates running an ensemble model (dino seg + satlas) from a pretrained weight file. binary classification.

        Args:
            model_weights (str): the path to a .pth with attributes 'dino' (for dino backbone) , 'satlas' (for satlas), 'fusion' for the fusion head and 'head' for the final. The fusion heads are optional if you ar ebringing pretrained wieghts but the pretrained satlas and dino are mandatory.
        """

        super().__init__(*args, **kwargs)

        self.dino = DinoV3SatSegModel()

        self.satlas = SatlasPretrainSegmenter()

        self.satlas.replace_head()

        if satlas_weights is not None:
            state_satlas = torch.load(satlas_weights)
            self.satlas.load_state_dict(state_satlas["model"])

        if dino_weights is not None:
            state_dino = torch.load(dino_weights)

            self.dino.load_state_dict(state_dino["model"])

        self.dino.requires_grad_(False)
        self.dino.eval()

        self.satlas.requires_grad_(False)
        self.satlas.eval()

        self.bias = torch.nn.Parameter(torch.tensor([0.0]).to(torch.float32))

        self.satlas_weight = torch.nn.Parameter(torch.tensor([0.0]).to(torch.float32))

        self.dino_weight = torch.nn.Parameter(torch.tensor([0.0]).to(torch.float32))

    def train(self, mode: bool = True):
        super().train(mode)
        self.dino.eval()
        self.satlas.eval()
        return self

    def forward(self, x: Tensor) -> tuple[Tensor]:
        """pass unnormalized (0-255 , 3 channel rgb tensors here of (B , 3 , 512 , 512))

        Args:
            x (Tensor): (B , 3 , 512 , 512)

        Returns:
            Tensor: (B , 1 , 512 , 512)
        """
        with torch.no_grad():
            satlas_logits = self.satlas(x / 255.0)[0]

            dino_logits = self.dino(x)  # (B , 1 , 512 , 512)

        w_1 = torch.sigmoid(self.satlas_weight)

        w_2 = torch.sigmoid(self.dino_weight)

        return ( w_1 * satlas_logits) + (w_2 * dino_logits) + self.bias  # lol, it is hard to beat just an avg
