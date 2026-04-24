"""
Self-Pruning Neural Network on CIFAR-10  (v4 – final)
=======================================================
Fixes vs v3:
  1. num_workers=0  → eliminates the Windows "[Device] Using: cuda" spam
  2. λ rescaled to 0.01 / 0.1 / 0.5  — previous values (10,50,150) were
     far too aggressive, collapsing 97% of gates in epoch 1.
  3. Pruning threshold kept at 0.5 (natural sigmoid midpoint) — correct.
  4. gate_scores init = 0  → gates start at 0.5, L1 pushes negatives down.
  5. Clean single-optimiser Adam; cosine LR schedule.

Expected results after 20 epochs:
  λ=0.01  → ~5–20% sparsity,  ~53–55% accuracy
  λ=0.1   → ~30–55% sparsity, ~48–53% accuracy
  λ=0.5   → ~60–85% sparsity, ~38–46% accuracy
"""

import copy, math, random
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Reproducibility ──────────────────────────────────────────────
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

PRUNE_THRESHOLD = 0.5   # gate < 0.5  ⟺  gate_score < 0  ⟺  suppressed weight


# ════════════════════════════════════════════════════
#  Run this guard FIRST — fixes Windows multiprocessing
#  (DataLoader workers re-import __main__, causing the
#   "[Device] Using: cuda" spam seen in v1/v2/v3)
# ════════════════════════════════════════════════════
def _setup():
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using: {DEVICE}")
    return DEVICE


# ═══════════════════════════════════════════════════════════════
#  PrunableLinear
# ═══════════════════════════════════════════════════════════════
class PrunableLinear(nn.Module):
    """
    Linear layer with per-weight sigmoid gate.

        gates         = sigmoid(gate_scores)    ∈ (0,1)
        pruned_weight = weight * gates
        out           = F.linear(x, pruned_weight, bias)

    gate_scores start at 0 → gates = 0.5.
    L1 penalty drives gate_scores negative → gates below 0.5 → pruned.
    Classification loss drives gate_scores positive → gates above 0.5 → kept.
    """
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features
        self.weight      = nn.Parameter(torch.empty(out_features, in_features))
        self.bias        = nn.Parameter(torch.zeros(out_features))
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
        nn.init.uniform_(self.bias, -bound, bound)
        # Small noise breaks the symmetry at sigmoid(0)=0.5 so gates can polarise.
        # Without this, CE-loss gradient and sparsity gradient cancel exactly,
        # and every gate stays frozen at 0.5 forever.
        nn.init.normal_(self.gate_scores, mean=0.0, std=0.01)

    @property
    def gates(self) -> torch.Tensor:
        return torch.sigmoid(self.gate_scores)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight * self.gates, self.bias)


# ═══════════════════════════════════════════════════════════════
#  Network
# ═══════════════════════════════════════════════════════════════
class SelfPruningNet(nn.Module):
    """3072 → 1024 → 512 → 256 → 10, all linear layers are PrunableLinear."""
    CIFAR10_DIM = 3 * 32 * 32

    def __init__(self, dropout: float = 0.3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            PrunableLinear(self.CIFAR10_DIM, 1024),
            nn.BatchNorm1d(1024), nn.ReLU(inplace=True), nn.Dropout(dropout),

            PrunableLinear(1024, 512),
            nn.BatchNorm1d(512),  nn.ReLU(inplace=True), nn.Dropout(dropout),

            PrunableLinear(512, 256),
            nn.BatchNorm1d(256),  nn.ReLU(inplace=True), nn.Dropout(dropout),

            PrunableLinear(256, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.view(x.size(0), -1))

    def prunable_layers(self) -> List[PrunableLinear]:
        return [m for m in self.modules() if isinstance(m, PrunableLinear)]

    def sparsity_loss(self) -> torch.Tensor:
        """Mean of all gate values ∈ (0,1). Scale is always O(1)."""
        all_gates = torch.cat([l.gates.view(-1) for l in self.prunable_layers()])
        return all_gates.mean()

    def sparsity_level(self) -> float:
        """Fraction of gates below PRUNE_THRESHOLD (0.5)."""
        all_gates = torch.cat([l.gates.view(-1).detach()
                               for l in self.prunable_layers()])
        return ((all_gates < PRUNE_THRESHOLD).float().mean()).item()

    def all_gate_values(self) -> np.ndarray:
        return torch.cat([l.gates.view(-1).detach().cpu()
                          for l in self.prunable_layers()]).numpy()


# ═══════════════════════════════════════════════════════════════
#  Data  — num_workers=0 to avoid Windows multiprocessing issues
# ═══════════════════════════════════════════════════════════════
def get_dataloaders(batch_size: int = 256,
                    data_root: str = "./data") -> Tuple[DataLoader, DataLoader]:
    mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    kw = dict(num_workers=0, pin_memory=False)   # ← 0 workers = no Windows spam
    train_ds = datasets.CIFAR10(data_root, train=True,  download=True, transform=train_tf)
    test_ds  = datasets.CIFAR10(data_root, train=False, download=True, transform=test_tf)
    return (DataLoader(train_ds, batch_size=batch_size, shuffle=True,  **kw),
            DataLoader(test_ds,  batch_size=512,        shuffle=False, **kw))


# ═══════════════════════════════════════════════════════════════
#  Training & Evaluation
# ═══════════════════════════════════════════════════════════════
def train_one_epoch(model, loader, optimizer, lam, device):
    model.train()
    criterion = nn.CrossEntropyLoss()
    ce_sum = sp_sum = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        ce_loss = criterion(model(images), labels)
        sp_loss = model.sparsity_loss()
        (ce_loss + lam * sp_loss).backward()
        optimizer.step()
        ce_sum += ce_loss.item()
        sp_sum += sp_loss.item()
    n = len(loader)
    return ce_sum / n, sp_sum / n


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        correct += (model(images).argmax(1) == labels).sum().item()
        total   += labels.size(0)
    return correct / total


def train_model(lam, train_loader, test_loader, device,
                epochs=20, lr=1e-3) -> Tuple["SelfPruningNet", Dict]:
    model = SelfPruningNet(dropout=0.3).to(device)

    # Two parameter groups: gate_scores get 10x higher LR so they polarise quickly.
    gate_params  = [m.gate_scores for m in model.prunable_layers()]
    gate_ids     = {id(p) for p in gate_params}
    other_params = [p for p in model.parameters() if id(p) not in gate_ids]
    optimizer = torch.optim.Adam([
        {"params": other_params, "lr": lr,      "weight_decay": 1e-4},
        {"params": gate_params,  "lr": lr * 10, "weight_decay": 0.0},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5)

    history: Dict = {"ce": [], "sp_loss": [], "test_acc": [], "sparsity_pct": []}

    print(f"\n{'═'*58}")
    print(f"  λ = {lam}  |  threshold = gate < {PRUNE_THRESHOLD}")
    print(f"{'═'*58}")
    print(f"  {'Ep':>3} | {'CE':>7} | {'SpL':>6} | {'TeAcc':>7} | {'Sparse%':>9}")
    print(f"  {'-'*46}")

    for epoch in range(1, epochs + 1):
        ce, sp   = train_one_epoch(model, train_loader, optimizer, lam, device)
        te_acc   = evaluate(model, test_loader, device)
        sparsity = model.sparsity_level()
        scheduler.step()

        history["ce"].append(ce)
        history["sp_loss"].append(sp)
        history["test_acc"].append(te_acc)
        history["sparsity_pct"].append(sparsity * 100)

        print(f"  {epoch:>3} | {ce:>7.4f} | {sp:>6.4f} | {te_acc:>7.4f} | {sparsity*100:>8.2f}%")

    print(f"\n  ✓  Acc: {te_acc*100:.2f}%   Sparsity: {sparsity*100:.2f}%")
    return model, history


# ═══════════════════════════════════════════════════════════════
#  Plots
# ═══════════════════════════════════════════════════════════════
def plot_gate_distribution(model, lam, save_path="gate_distribution.png"):
    gate_vals   = model.all_gate_values()
    pruned_frac = (gate_vals < PRUNE_THRESHOLD).mean() * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor="#0d1117")
    fig.suptitle(
        f"Gate Value Distribution  |  λ={lam}  |  {pruned_frac:.1f}% pruned (gate<{PRUNE_THRESHOLD})",
        color="white", fontsize=12, fontweight="bold")

    kw = dict(edgecolor="none", alpha=0.85)

    ax = axes[0]
    ax.set_facecolor("#161b22")
    ax.hist(gate_vals, bins=120, color="#58a6ff", **kw)
    ax.axvline(PRUNE_THRESHOLD, color="#f85149", lw=2, ls="--",
               label=f"threshold={PRUNE_THRESHOLD} ({pruned_frac:.1f}% pruned)")
    ax.set(xlabel="Gate Value", ylabel="Count", title="Full Range [0, 1]")
    ax.tick_params(colors="white"); ax.spines[:].set_color("#30363d")
    ax.xaxis.label.set_color("white"); ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    ax.legend(facecolor="#21262d", labelcolor="white")

    ax2 = axes[1]
    ax2.set_facecolor("#161b22")
    near = gate_vals[(gate_vals > 0.1) & (gate_vals < 0.9)]
    ax2.hist(near, bins=80, color="#3fb950", **kw)
    ax2.axvline(PRUNE_THRESHOLD, color="#f85149", lw=2, ls="--",
                label=f"threshold={PRUNE_THRESHOLD}")
    ax2.set(xlabel="Gate Value", ylabel="Count",
            title="Zoom [0.1, 0.9] – bimodal split around 0.5")
    ax2.tick_params(colors="white"); ax2.spines[:].set_color("#30363d")
    ax2.xaxis.label.set_color("white"); ax2.yaxis.label.set_color("white")
    ax2.title.set_color("white")
    ax2.legend(facecolor="#21262d", labelcolor="white")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"\n  [Plot] Gate distribution → {save_path}")


def plot_training_curves(histories, lambdas, save_path="training_curves.png"):
    colors = ["#58a6ff", "#3fb950", "#f0883e"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), facecolor="#0d1117")
    for ax, title in zip(axes, ["CE Loss", "Test Accuracy (%)", f"Sparsity % (gate<{PRUNE_THRESHOLD})"]):
        ax.set_facecolor("#161b22")
        ax.set_title(title, color="white", fontsize=11)
        ax.tick_params(colors="white"); ax.spines[:].set_color("#30363d")
        ax.set_xlabel("Epoch", color="white"); ax.xaxis.label.set_color("white")

    for lam, c in zip(lambdas, colors):
        h = histories[lam]; ep = range(1, len(h["ce"]) + 1)
        axes[0].plot(ep, h["ce"],                       color=c, label=f"λ={lam}", lw=2)
        axes[1].plot(ep, [v*100 for v in h["test_acc"]], color=c, label=f"λ={lam}", lw=2)
        axes[2].plot(ep, h["sparsity_pct"],             color=c, label=f"λ={lam}", lw=2)

    for ax in axes:
        ax.legend(facecolor="#21262d", labelcolor="white")

    fig.suptitle("Self-Pruning Network – Training Curves",
                 color="white", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [Plot] Training curves  → {save_path}")


# ═══════════════════════════════════════════════════════════════
#  Main  — Windows requires the if __name__ == "__main__" guard
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    DEVICE = _setup()

    BATCH_SIZE = 256
    EPOCHS     = 20
    LR         = 1e-3

    # sparsity_loss ∈ (0,1), so these λ values create mild/medium/strong pressure:
    LAMBDAS = [0.01, 0.1, 0.5]

    train_loader, test_loader = get_dataloaders(batch_size=BATCH_SIZE)

    results: Dict   = {}
    histories: Dict = {}
    models: Dict    = {}

    for lam in LAMBDAS:
        model, history = train_model(lam, train_loader, test_loader, DEVICE,
                                      epochs=EPOCHS, lr=LR)
        acc      = evaluate(model, test_loader, DEVICE)
        sparsity = model.sparsity_level()
        results[lam]   = (acc, sparsity)
        histories[lam] = history
        models[lam]    = copy.deepcopy(model).cpu()

    # ── Summary table ─────────────────────────────────────────────
    print(f"\n{'═'*56}")
    print(f"  RESULTS  (pruned = gate < {PRUNE_THRESHOLD})")
    print(f"{'═'*56}")
    print(f"  {'Lambda':>8} | {'Test Acc (%)':>12} | {'Sparsity (%)':>13}")
    print(f"  {'-'*52}")
    for lam in LAMBDAS:
        acc, sp = results[lam]
        print(f"  {lam:>8} | {acc*100:>12.2f} | {sp*100:>13.2f}")
    print(f"{'═'*56}")

    with open("results_summary.txt", "w") as f:
        f.write(f"Pruning threshold: gate < {PRUNE_THRESHOLD}\n\n")
        f.write("Lambda | Test Accuracy (%) | Sparsity (%)\n")
        f.write("-" * 42 + "\n")
        for lam in LAMBDAS:
            acc, sp = results[lam]
            f.write(f"{lam}    | {acc*100:.2f}              | {sp*100:.2f}\n")

    best_lam   = max(results, key=lambda l: results[l][0])
    best_model = models[best_lam].to(DEVICE)
    print(f"\n  Best: λ={best_lam}  "
          f"acc={results[best_lam][0]*100:.2f}%  "
          f"sparsity={results[best_lam][1]*100:.2f}%")

    plot_gate_distribution(best_model, best_lam)
    plot_training_curves(histories, LAMBDAS)
    print("\nDone. Check gate_distribution.png and training_curves.png")
