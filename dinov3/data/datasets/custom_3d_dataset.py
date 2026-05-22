# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import copy
import json
import os
import logging
from typing import Any, Callable, Optional

import torch
from monai.data import CacheNTransDataset
from monai.transforms import (
    Compose,
    Lambdad,
    LoadImaged,
    ScaleIntensityRangePercentilesd,
)
from torch.utils.data import Dataset

from dinov3.data.augmentations_3d import CropForegroundSwapSliceDims

logger = logging.getLogger("dinov3")

class Custom3DDataset(Dataset):
    def __init__(
        self,
        root: str,
        extra: str = None,
        data_min_axis_size: Optional[int] = None,
        cache_dataset: bool = False,
        cache_dir: Optional[str] = None,
        cache_n_trans: int = 4,
        use_3dino_preprocess: bool = False,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        transforms: Optional[Callable] = None,
    ):
        self.root = root
        self.extra = extra
        self.transform = transform
        self.target_transform = target_transform
        self.transforms = transforms
        self.data_min_axis_size = data_min_axis_size
        self.cache_dataset = cache_dataset
        self.cache_dir = cache_dir
        self.cache_n_trans = cache_n_trans
        self.use_3dino_preprocess = use_3dino_preprocess
        
        # Load dataset list
        # Assuming root points to the json file
        if os.path.isfile(root) and root.endswith('.json'):
            with open(root, 'r') as f:
                self.data_list = json.load(f)
            self.base_dir = os.path.dirname(root)
        else:
            # Fallback: assume root is a directory containing .nii.gz files?
            # For now, let's strictly require a JSON file as per 3DINO standard.
            raise ValueError(f"Root must be a json file path containing the dataset list, got {root}")

        self.data_list = [self._resolve_item(x) for x in self.data_list]
        self.data_list = self._filter_small_items(self.data_list)
        self.preprocess_transform = self._build_preprocess_transform()
        self.cached_dataset = None

        if self.cache_dataset:
            if self.cache_dir is None:
                raise ValueError("cache_dataset=True requires cache_dir to be set.")
            os.makedirs(self.cache_dir, exist_ok=True)
            logger.info(f"Using MONAI cache for Custom3DDataset. cache_dir={self.cache_dir}")
            self.cached_dataset = CacheNTransDataset(
                self.data_list,
                transform=self.preprocess_transform,
                cache_n_trans=self.cache_n_trans,
                cache_dir=self.cache_dir,
            )

    @staticmethod
    def _replace_nan_with_mean(x: torch.Tensor):
        finite_mask = torch.isfinite(x)
        if finite_mask.any():
            fill_value = x[finite_mask].mean().item()
        else:
            fill_value = 0.0
        return torch.nan_to_num(x, nan=fill_value)

    def _filter_small_items(self, data_list: list[dict]) -> list[dict]:
        if self.data_min_axis_size is None:
            return data_list
        filtered = []
        dropped = 0
        for item in data_list:
            shape = item.get("shape")
            if shape is not None and min(shape[:3]) <= self.data_min_axis_size:
                dropped += 1
                continue
            filtered.append(item)
        if dropped > 0:
            logger.info(
                "Filtered %d 3D samples with min axis <= %s",
                dropped,
                self.data_min_axis_size,
            )
        return filtered

    def _build_preprocess_transform(self):
        if self.use_3dino_preprocess:
            return Compose(
                [
                    LoadImaged(keys=["image"], ensure_channel_first=True),
                    Lambdad(keys=["image"], func=self._replace_nan_with_mean),
                    ScaleIntensityRangePercentilesd(
                        keys=["image"],
                        lower=0.05,
                        upper=99.95,
                        b_min=-1.0,
                        b_max=1.0,
                        clip=True,
                    ),
                    CropForegroundSwapSliceDims(select_fn=lambda x: x > -1),
                ]
            )
        return Compose([LoadImaged(keys=["image"], ensure_channel_first=True)])

    def _resolve_item(self, item: dict) -> dict:
        item = copy.deepcopy(item)
        image_path = item["image"]
        if not os.path.isabs(image_path):
            image_path = os.path.join(self.base_dir, image_path)
        item["image"] = image_path
        item.setdefault("spacing", None)
        return item

    def __len__(self) -> int:
        return len(self.data_list)

    def __getitem__(self, index: int) -> Any:
        try:
            if self.cached_dataset is not None:
                item = self.cached_dataset[index]
            else:
                item = self.preprocess_transform(self.data_list[index])
            image = item["image"] if isinstance(item, dict) else item
        except Exception as e:
            logger.error(f"Failed to load image at index {index}: {e}")
            raise e

        target = None
        
        if self.transform is not None:
            # The transform (DataAugmentationDINO3d) returns (output_dict, target)
            image, target = self.transform(image)
            
        return image, target
