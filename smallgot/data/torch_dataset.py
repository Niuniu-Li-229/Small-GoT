"""Thin PyTorch wrapper around SmallGoTData. The only module in smallgot.data that needs torch.

    from smallgot.data.torch_dataset import TorchSmallGoT
    from torch.utils.data import DataLoader
    loader = DataLoader(TorchSmallGoT("train"), batch_size=64, shuffle=True)
    batch = next(iter(loader))
    batch["encoder"]["det_boxes"]   # (B, 2, N_MAX, 7)
    batch["head_only"]["own_plan"]  # (B, 6, 2)  -> only heads Q1/Q3/Q4/Q5/Q7/Q8, never the encoder
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from .dataset import SmallGoTData


def _to_torch(x):
    if isinstance(x, dict):
        return {k: _to_torch(v) for k, v in x.items()}
    if isinstance(x, (np.ndarray, np.generic)):
        return torch.as_tensor(x)
    return x  # str / int stay as they are (default_collate batches them into lists / tensors)


class TorchSmallGoT(Dataset):
    def __init__(self, split="train", **kwargs):
        self.data = SmallGoTData(split, **kwargs)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return _to_torch(self.data[i])
