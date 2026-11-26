import torch
from torch.utils.data import Dataset
from torch import Tensor
from torchvision.transforms.v2 import Compose
from torchvision.tv_tensors import Mask, Image
import os
import random
import rasterio as rs


class ImageMaskDataset(Dataset):
    def __init__(self, img_dir: str, mask_dir: str, transforms: Compose = None):
        super().__init__()

        assert os.path.exists(path=img_dir), "path does not exist"
        assert os.path.isdir(img_dir), "not directory"

        assert os.path.exists(path=mask_dir), "path does not exist"
        assert os.path.isdir(mask_dir), "not directory"

        self.paths = os.listdir(path=img_dir)

        self.length = len(self.paths)

        self.mask_paths = os.listdir(path=img_dir)

        self.mask_dir = mask_dir
        self.img_dir = img_dir

        self.transforms = transforms

        random.shuffle(self.paths)

    def __len__(self):
        return self.length

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:

        path = self.paths[index]

        msk = path[0:-4] + "_mask" + os.path.splitext(path)[1]

        with rs.open(os.path.join(self.img_dir, path)) as im_dt:
            with rs.open(os.path.join(self.mask_dir, msk)) as msk_dt:

                img = Image(torch.tensor(im_dt.read()))

                mask = Mask(torch.tensor(msk_dt.read()))

                if self.transforms != None:
                    img, mask = self.transforms(img, mask)

                return {"image": img, "mask": mask}
