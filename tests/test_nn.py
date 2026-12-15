import numpy as np

import mini_torch as torch
import mini_torch.nn as nn
from mini_torch.optim import SGD
from mini_torch.utils.data import DataLoader, TensorDataset


def test_linear_output_shape_and_parameters():
    layer = nn.Linear(5, 3)
    out = layer(torch.tensor(np.zeros((7, 5), dtype=np.float32)))
    assert out.shape == (7, 3)
    assert len(list(layer.parameters())) == 2


def test_module_collects_nested_parameters():
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(4, 4)
            self.b = nn.Linear(4, 2)

    assert len(list(Net().parameters())) == 4


def test_dataloader_covers_every_sample_once():
    X = torch.tensor(np.arange(22, dtype=np.float32).reshape(11, 2))
    y = torch.tensor(np.arange(11, dtype=np.float32))
    dl = DataLoader(TensorDataset(X, y), batch_size=4, shuffle=True)
    batches = list(dl)
    assert len(dl) == len(batches) == 3
    assert [b[0].shape[0] for b in batches] == [4, 4, 3]
    seen = np.concatenate([b[1].data for b in batches])
    assert sorted(seen.tolist()) == list(range(11))


def test_dataloader_drop_last():
    X = torch.tensor(np.zeros((10, 2), dtype=np.float32))
    dl = DataLoader(TensorDataset(X), batch_size=4, drop_last=True)
    assert len(dl) == len(list(dl)) == 2


def test_mlp_learns_a_separable_problem():
    np.random.seed(0)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(256, 2)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] > 0).astype(np.float32)

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(2, 16)
            self.fc2 = nn.Linear(16, 2)
            self.relu = nn.ReLU()

        def forward(self, x):
            return self.fc2(self.relu(self.fc1(x)))

    model = MLP()
    loss_fn = nn.CrossEntropyLoss()
    opt = SGD(model.parameters(), lr=0.5)
    dl = DataLoader(TensorDataset(torch.tensor(X), torch.tensor(y)), batch_size=32, shuffle=True)

    for _ in range(30):
        for xb, yb in dl:
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()

    logits = model(torch.tensor(X)).detach().numpy()
    accuracy = (logits.argmax(axis=1) == y).mean()
    assert accuracy > 0.95
