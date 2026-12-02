"""Shared CPU classifier and training code."""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class FlowMLP(nn.Sequential):
    def __init__(self, inputs):
        super().__init__(nn.Linear(inputs, 64), nn.ReLU(), nn.Linear(64, 32),
                         nn.ReLU(), nn.Linear(32, 1))


def parameters(model):
    return [value.detach().numpy().copy() for value in model.state_dict().values()]


def set_parameters(model, arrays):
    state = model.state_dict()
    model.load_state_dict({name: torch.from_numpy(array.copy())
                           for name, array in zip(state, arrays, strict=True)})


def fit(model, x, y, epochs, seed, batch_size, learning_rate):
    tensors = TensorDataset(torch.from_numpy(x), torch.as_tensor(y, dtype=torch.float32))
    loader = DataLoader(tensors, batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    objective = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(epochs):
        for batch, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model(batch).squeeze(-1), labels)
            loss.backward()
            optimizer.step()


@torch.inference_mode()
def scores(model, x):
    model.eval()
    probabilities = [model(batch).squeeze(-1).sigmoid().numpy()
                     for batch in torch.from_numpy(x).split(4096)]
    result = np.concatenate(probabilities)
    if not np.isfinite(result).all():
        raise ValueError("Model produced a nonfinite prediction.")
    return result


@torch.inference_mode()
def loss_on(model, x, y):
    model.eval()
    logits = model(torch.from_numpy(x)).squeeze(-1)
    return float(nn.functional.binary_cross_entropy_with_logits(
        logits, torch.as_tensor(y, dtype=torch.float32)))
