# PyTorch training

Contents: training loop, reproducibility, saving and loading, debugging order.

## Training loop

Mixed precision, gradient clipping, a per-step scheduler, early stopping on the
validation loss and a checkpoint of the best weights.

```python
import copy

import torch
from torch import nn
from torch.utils.data import DataLoader


def evaluate(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: torch.device) -> float:
    model.eval()                                            # dropout off, batch norm uses running stats
    total, count = 0.0, 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            total += loss_fn(model(inputs), targets).item() * len(inputs)
            count += len(inputs)
    return total / count


def train(model: nn.Module, train_loader: DataLoader, valid_loader: DataLoader, loss_fn: nn.Module,
          epochs: int = 50, lr: float = 3e-4, weight_decay: float = 0.01, patience: int = 5) -> nn.Module:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=epochs * len(train_loader))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    best_loss, best_state, stale = float("inf"), None, 0

    for epoch in range(epochs):
        model.train()
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = loss_fn(model(inputs), targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)                      # so clipping sees true gradient norms
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

        valid_loss = evaluate(model, valid_loader, loss_fn, device)
        if valid_loss < best_loss - 1e-4:
            best_loss, best_state, stale = valid_loss, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_state)
    return model
```

Notes:
- `torch.amp.GradScaler` and `torch.autocast` are the current API; the older
  `torch.cuda.amp` names are deprecated.
- `OneCycleLR` warms up then decays and is stepped per batch. If training can
  stop early, the schedule is cut short, which is fine.
- For transfer learning, load pretrained weights, replace the head, train the
  head first, then unfreeze with a learning rate about ten times smaller.
- `DataLoader(..., num_workers=4, pin_memory=True)` usually removes the input
  bottleneck on GPU. Check GPU utilisation before optimising the model.

## Reproducibility

```python
import random

import numpy as np


def seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
```

Seeds make runs comparable, not bit-identical: some GPU operations are
non-deterministic unless `torch.use_deterministic_algorithms(True)` is set, at a
speed cost. Report results over three or more seeds; differences smaller than
the seed-to-seed spread are noise. Log the config, seed, code version and data
version with every run.

## Saving and loading

```python
def save_checkpoint(model: nn.Module, path: str) -> None:
    torch.save(model.state_dict(), path)


def load_checkpoint(model: nn.Module, path: str) -> nn.Module:
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()
```

Save the `state_dict`, not the pickled model object, and keep
`weights_only=True`: loading a full pickle from an untrusted source runs
arbitrary code.

## Debugging order

1. One batch through the model: shapes, dtypes, value ranges, labels aligned.
2. Loss at initialisation is what theory predicts (for C balanced classes with
   cross-entropy, about `ln(C)`).
3. Overfit one small batch to near-zero loss.
4. Train on a small subset; the training loss falls steadily.
5. Full data; watch training and validation curves together.
6. Only now tune: learning rate first, then batch size, regularisation, architecture.

Skipping to step 6 is how days are lost to a transposed tensor.
