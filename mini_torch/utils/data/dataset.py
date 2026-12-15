from typing import Any, Tuple

import numpy as np

from ...tensor import Tensor


class Dataset:
    """Base class for map-style datasets: implement __getitem__ and __len__."""

    def __getitem__(self, index: int) -> Any:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError


class TensorDataset(Dataset):
    """Wraps tensors that share the same first dimension.

    Each sample is a tuple with one row from every tensor, so
    TensorDataset(X, y)[i] returns (X[i], y[i]).
    """

    def __init__(self, *tensors: Tensor):
        if not tensors:
            raise ValueError("TensorDataset needs at least one tensor.")
        n = tensors[0].shape[0]
        for t in tensors:
            if t.shape[0] != n:
                raise ValueError("All tensors must have the same size in the first dimension.")
        self.tensors = tensors

    def __getitem__(self, index) -> Tuple[Tensor, ...]:
        # Supports a single int or an array of indices (used for fast batching).
        return tuple(Tensor(t.data[index], requires_grad=False) for t in self.tensors)

    def __len__(self) -> int:
        return self.tensors[0].shape[0]
