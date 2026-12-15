from typing import Any, Iterator, List

import numpy as np

from ...tensor import Tensor
from .dataset import Dataset, TensorDataset


def _default_collate(samples: List[Any]) -> Any:
    """Stack a list of samples into one batch.

    - Tensors or arrays are stacked along a new first axis into a Tensor.
    - Tuples or lists are collated element-wise, so [(x0, y0), (x1, y1)]
      becomes (X, Y).
    - Python numbers become a 1D Tensor.
    """
    first = samples[0]
    if isinstance(first, Tensor):
        return Tensor(np.stack([s.data for s in samples]), requires_grad=False)
    if isinstance(first, np.ndarray):
        return Tensor(np.stack(samples), requires_grad=False)
    if isinstance(first, (int, float, np.number)):
        return Tensor(np.array(samples), requires_grad=False)
    if isinstance(first, (tuple, list)):
        return tuple(_default_collate([s[i] for s in samples]) for i in range(len(first)))
    raise TypeError(f"Don't know how to collate samples of type {type(first).__name__}.")


class DataLoader:
    """Iterates over a dataset in mini-batches.

    Args:
        dataset: any Dataset (or object with __getitem__ and __len__).
        batch_size: samples per batch.
        shuffle: reshuffle the order at the start of every epoch.
        drop_last: skip the final batch when it is smaller than batch_size.
        collate_fn: turns a list of samples into a batch.
    """

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 1,
        shuffle: bool = False,
        drop_last: bool = False,
        collate_fn=_default_collate,
    ):
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.collate_fn = collate_fn

    def __len__(self) -> int:
        n = len(self.dataset)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[Any]:
        n = len(self.dataset)
        order = np.random.permutation(n) if self.shuffle else np.arange(n)
        for start in range(0, n, self.batch_size):
            idx = order[start : start + self.batch_size]
            if self.drop_last and len(idx) < self.batch_size:
                break
            if isinstance(self.dataset, TensorDataset) and self.collate_fn is _default_collate:
                # Fast path: slice every tensor once instead of stacking row by row.
                yield self.dataset[idx]
            else:
                yield self.collate_fn([self.dataset[int(i)] for i in idx])
