from typing import Dict, Hashable, Mapping

import torch
from monai.config import KeysCollection
from monai.transforms import MapTransform, NormalizeIntensityd, RandomizableTransform


class RandomAugmentations(RandomizableTransform):
    """Randomly sample and apply n_aug transforms from the given list."""

    def __init__(self, keys, transforms, prob=1.0, n_aug=2):
        super().__init__(prob)
        self._rand_indices = None
        self._n_aug = n_aug
        self.keys = keys
        self.transforms = transforms

    def randomize(self, data=None):
        self._rand_indices = self.R.randint(len(self.transforms), size=self._n_aug)

    def __call__(self, data):
        self.randomize()
        for idx in self._rand_indices:
            data = self.transforms[idx](data)
        return data


class ComputeMeanStd(MapTransform):
    """Compute and store per-image mean and standard deviation."""

    def __init__(self, keys: KeysCollection):
        super().__init__(keys)

    def __call__(self, data: Mapping[Hashable, torch.Tensor]) -> Dict[Hashable, torch.Tensor]:
        d = dict(data)
        for key in self.keys:
            image = d[key]
            if not isinstance(image, torch.Tensor):
                image = torch.as_tensor(image)
            d[f"{key}_mean"] = torch.mean(image)
            d[f"{key}_std"] = torch.std(image)
        return d


class NormalizeIntensityPerImage(NormalizeIntensityd):
    """Normalize each image using precomputed per-image mean and std keys."""

    def __call__(self, data: Mapping[Hashable, torch.Tensor]) -> Dict[Hashable, torch.Tensor]:
        d = dict(data)
        for key in self.keys:
            mean_key = f"{key}_mean"
            std_key = f"{key}_std"
            if mean_key not in d or std_key not in d:
                raise ValueError(f"Mean and std keys missing for '{key}'.")
            self.normalizer.subtrahend = d[mean_key]
            self.normalizer.divisor = d[std_key]
            d[key] = self.normalizer(d[key])
        return d
