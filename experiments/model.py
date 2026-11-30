"""Paper CNN architecture and Eq. (6) weighted Federated Averaging in pure PyTorch.

Implements Section IV-A (CNN for 8-keyword spectrogram classification) and
Eq. (6) (weighted aggregation by local dataset size D_n) of Kushwaha et al.,
IEEE TCAS-II, 2024.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score


class SpeechCNN(nn.Module):
    """Exact lightweight CNN described in Section IV-A of the paper.

    Feature extraction: Conv2D(64, ReLU) -> GroupNorm -> MaxPool2D
    Classification:     Flatten -> FC(128, ReLU) -> GroupNorm -> Dropout(0.5) -> FC(8)
    """

    def __init__(self, num_classes: int = 8, in_size: int = 32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.GroupNorm(num_groups=8, num_channels=64),
            nn.MaxPool2d(kernel_size=2),
        )
        flat_dim = 64 * (in_size // 2) * (in_size // 2)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 128),
            nn.ReLU(inplace=True),
            nn.GroupNorm(num_groups=8, num_channels=128),
            nn.Dropout(p=0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


@dataclass
class TrainMetrics:
    accuracy: float          # percentage in [0, 100]
    macro_f1: float          # in [0, 1]
    loss: float
    history_acc: list[float]
    history_f1: list[float]


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_initial_state(seed: int = 42, num_classes: int = 8) -> dict[str, torch.Tensor]:
    """Deterministic initial model weights shared across every run (fairness)."""
    torch.manual_seed(seed)
    model = SpeechCNN(num_classes=num_classes)
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    batch_size: int = 256,
) -> tuple[float, float, float]:
    """Return (accuracy_pct, macro_f1, cross_entropy_loss) on held-out test set."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    preds = []
    for start in range(0, len(x_test), batch_size):
        xb = x_test[start : start + batch_size]
        yb = y_test[start : start + batch_size]
        logits = model(xb)
        total_loss += float(criterion(logits, yb).item())
        preds.append(logits.argmax(dim=1).cpu().numpy())
    y_pred = np.concatenate(preds)
    y_true = y_test.cpu().numpy()
    acc = 100.0 * float(np.mean(y_pred == y_true))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return acc, f1, total_loss / len(x_test)


@torch.no_grad()
def compute_client_losses(
    init_state: dict[str, torch.Tensor],
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    client_indices: list[np.ndarray],
    device: torch.device,
) -> np.ndarray:
    """Per-client initial empirical loss (used by loss-aware baselines [8, 14, 17])."""
    model = SpeechCNN().to(device)
    model.load_state_dict(init_state)
    model.eval()
    criterion = nn.CrossEntropyLoss()
    losses = np.zeros(len(client_indices), dtype=float)
    for i, idx in enumerate(client_indices):
        idx_t = torch.as_tensor(idx, dtype=torch.long, device=device)
        logits = model(x_train[idx_t])
        losses[i] = float(criterion(logits, y_train[idx_t]).item())
    return losses


def train_federated(
    selected_devices: np.ndarray,
    init_state: dict[str, torch.Tensor],
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    client_indices: list[np.ndarray],
    rounds: int = 25,
    local_epochs: int = 1,
    batch_size: int = 64,
    lr: float = 0.002,
    seed: int = 42,
    device: torch.device | None = None,
) -> TrainMetrics:
    """Run weighted FedAvg (Eq. 6) over a fixed subset of selected edge devices.

    W^{(k+1)} = (1 / sum_{n in S_D} D_n) * sum_{n in S_D} D_n * W_n^{(k+1, I_n)}
    """
    device = device or get_device()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    global_model = SpeechCNN().to(device)
    global_model.load_state_dict(copy.deepcopy(init_state))
    local_model = SpeechCNN().to(device)
    criterion = nn.CrossEntropyLoss()

    sel = [int(d) for d in selected_devices]
    weights = np.array([len(client_indices[d]) for d in sel], dtype=np.float64)
    weights /= weights.sum()

    client_tensors = [
        (
            x_train[torch.as_tensor(client_indices[d], dtype=torch.long, device=device)],
            y_train[torch.as_tensor(client_indices[d], dtype=torch.long, device=device)],
        )
        for d in sel
    ]

    history_acc: list[float] = []
    history_f1: list[float] = []
    last_loss = 0.0

    for _ in range(rounds):
        global_state = {k: v.detach().clone() for k, v in global_model.state_dict().items()}
        agg_state = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in global_state.items()}

        for w_n, (xc, yc) in zip(weights, client_tensors):
            local_model.load_state_dict(global_state)
            local_model.train()
            optimizer = torch.optim.Adam(local_model.parameters(), lr=lr)
            n_c = len(xc)
            for _ in range(local_epochs):
                perm = torch.as_tensor(rng.permutation(n_c), dtype=torch.long, device=device)
                for start in range(0, n_c, batch_size):
                    idx = perm[start : start + batch_size]
                    optimizer.zero_grad(set_to_none=True)
                    loss = criterion(local_model(xc[idx]), yc[idx])
                    loss.backward()
                    optimizer.step()

            for k, v in local_model.state_dict().items():
                agg_state[k].add_(v.detach().float(), alpha=float(w_n))

        global_model.load_state_dict(
            {k: agg_state[k].to(dtype=global_state[k].dtype) for k in global_state}
        )
        acc, f1, last_loss = evaluate_model(global_model, x_test, y_test)
        history_acc.append(acc)
        history_f1.append(f1)

    return TrainMetrics(
        accuracy=history_acc[-1],
        macro_f1=history_f1[-1],
        loss=last_loss,
        history_acc=history_acc,
        history_f1=history_f1,
    )
