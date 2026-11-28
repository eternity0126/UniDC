import logging
import math
import os
from typing import List, Optional, Union

import lightning as L
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.utils.config import DataConfig


class BasicImageDataset(Dataset):
    """Image dataset with default [-1, 1] normalization."""

    def __init__(
        self,
        root: Union[str, List[str]],
        crop_size: Optional[int] = None,
        return_img_info: bool = False,
        min_size: int = 0,
        padding: int = 0,
    ):
        assert isinstance(root, (str, list)), "The root should be a string or a list of strings."
        self.root = [root] if isinstance(root, str) else root

        transform_list = []
        if crop_size is not None:
            transform_list.extend([
                transforms.RandomCrop((crop_size, crop_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
            ])
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        self.transform = transforms.Compose(transform_list)

        self.image_list = []
        for r in self.root:
            for dirpath, _, files in os.walk(r):
                for file in files:
                    if file.lower().endswith((".png", ".jpg", ".jpeg")):
                        img_path = os.path.join(dirpath, file)
                        if min_size > 0:
                            with Image.open(img_path) as img:
                                if img.size[0] < min_size or img.size[1] < min_size:
                                    continue
                        self.image_list.append(img_path)

        logging.info(f"Found {len(self.image_list)} images in {self.root}.")
        self.return_img_info = return_img_info
        self.padding = padding

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, index):
        ori_image = Image.open(self.image_list[index]).convert("RGB")
        ori_image = self.transform(ori_image)
        ori_h, ori_w = ori_image.shape[-2], ori_image.shape[-1]

        if self.padding > 0:
            pad_h = math.ceil(ori_h / self.padding) * self.padding - ori_h
            pad_w = math.ceil(ori_w / self.padding) * self.padding - ori_w
            image = F.pad(ori_image, pad=(0, pad_w, 0, pad_h), mode="reflect")
        else:
            image = ori_image
            pad_h, pad_w = 0, 0

        if self.return_img_info:
            filename = os.path.splitext(os.path.basename(self.image_list[index]))[0]
            return {
                "image": image,
                "filename": filename,
                "dataset": os.path.basename(os.path.dirname(self.image_list[index])),
                "ori_image": ori_image,
                "size": (ori_h, ori_w),
                "pad": (0, -pad_w, 0, -pad_h),
            }
        return image


class DataModule(L.LightningDataModule):
    def __init__(
        self,
        data_cfg: DataConfig,
        num_devices: int,
        test_only: bool = False,
    ):
        super().__init__()

        self.test_only = test_only
        self.batch_size_per_device = max(1, data_cfg.batch_size // num_devices)
        self.num_workers = data_cfg.num_workers

        self.train_dataset = None
        self.val_dataset = None

        if data_cfg.train is None or data_cfg.val is None:
            logging.warning("Train or Val dataset is not provided. Automatically set to test only mode.")
            self.test_only = True
        elif not self.test_only:
            self.train_dataset = BasicImageDataset(
                root=data_cfg.train.roots,
                crop_size=data_cfg.train.crop_size,
                min_size=data_cfg.train.min_size,
            )
            self.val_dataset = BasicImageDataset(
                root=data_cfg.val.root,
                min_size=data_cfg.val.min_size,
                padding=data_cfg.val.padding,
            )

        self.test_dataset = [
            BasicImageDataset(
                root=t.root,
                return_img_info=True,
                min_size=t.min_size,
                padding=t.padding,
            )
            for t in data_cfg.test
        ]

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size_per_device,
            shuffle=True,
            num_workers=self.num_workers,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=self.num_workers,
        )

    def test_dataloader(self):
        return [
            DataLoader(
                ds,
                batch_size=1,
                shuffle=False,
                num_workers=self.num_workers,
            )
            for ds in self.test_dataset
        ]
