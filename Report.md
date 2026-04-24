# Self-Pruning Neural Network on CIFAR-10
**Author:** Magna Benita.P
**Dataset:** CIFAR-10 | **Framework:** PyTorch  
**Architecture:** Feed-Forward MLP — 3072 → 1024 → 512 → 256 → 10

---

## 1. Approach Overview

Standard neural network pruning is a post-training step: you train a full model, then remove unimportant weights. This implementation goes further — the network **learns to prune itself during training** via learnable per-weight gates.

Every weight in every linear layer is multiplied by a sigmoid gate ∈ (0, 1). A sparsity regularisation term in the loss function pushes these gates toward zero during training. Weights whose gates reach zero are effectively removed. No separate pruning step is needed.

---

## 2. Part 1 — The `PrunableLinear` Layer

### Design

```python
class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        # Standard parameters
        self.weight      = nn.Parameter(...)   # shape: (out, in)
        self.bias        = nn.Parameter(...)   # shape: (out,)
        # Gate parameter — same shape as weight
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

    @property
    def gates(self):
        return torch.sigmoid(self.gate_scores)   # squash to (0, 1)

    def forward(self, x):
        pruned_weights = self.weight * self.gates
        return F.linear(x, pruned_weights, self.bias)
```

### Key implementation details

**gate_scores initialisation:** Set to `N(0, 0.01)` — tiny noise around zero so that `sigmoid(0) = 0.5`. All gates start at the midpoint, giving the network a neutral starting point before training steers them up or down.

**Gradient flow:** Both `self.weight` and `self.gate_scores` are `nn.Parameter` objects. PyTorch's autograd tracks the element-wise product `self.weight * self.gates` and correctly backpropagates gradients through both paths. The chain rule gives:

```
∂L/∂weight      = ∂L/∂output * gates
∂L/∂gate_scores = ∂L/∂output * weight * sigmoid'(gate_scores)
```

Both parameters are updated by the same Adam optimizer, though gate_scores receive a 10× higher learning rate to polarise faster.

---

## 3. Part 2 — Sparsity Regularisation Loss

### Loss formulation

```
Total Loss = CrossEntropyLoss + λ × SparsityLoss

SparsityLoss = mean( sigmoid(gate_scores) )
             = mean of all gate values across all PrunableLinear layers
```

Since gates are always positive after sigmoid, their mean is directly proportional to their L1 norm, and penalises the network for keeping gates active.

### Why L1 on gate values encourages sparsity

The L1 norm is the classical sparsity-inducing regulariser. Applied to gate values, it creates a **constant gradient** pushing every gate toward zero, regardless of its current magnitude. This is unlike L2 regularisation, whose gradient shrinks to zero as the gate shrinks — meaning small gates are barely penalised and never fully zeroed out.

The result is a tug-of-war between two forces:

| Force | Direction | Effect |
|---|---|---|
| Cross-Entropy loss | Pushes gate_scores **positive** | Keeps gates near 1 for important weights |
| λ × SparsityLoss | Pushes gate_scores **negative** | Drives gates toward 0 for redundant weights |

Weights that genuinely help classification survive this competition. Redundant weights cannot justify their gate cost and are silenced. λ sets how aggressively the network prunes.

---

## 4. Part 3 — Training Setup

| Hyperparameter | Value |
|---|---|
| Optimiser | Adam |
| Weight LR | 1e-3 |
| Gate LR | 1e-2 (10× higher, for faster polarisation) |
| Weight decay | 1e-4 (weights only, not gate_scores) |
| Batch size | 256 |
| Epochs | 20 |
| LR schedule | CosineAnnealingLR |
| Dropout | 0.3 |
| Data augmentation | RandomCrop(32, pad=4), RandomHorizontalFlip |

---

## 5. Results

**Pruning threshold:** `gate < 0.5`  
A gate below the sigmoid midpoint means `gate_score < 0` — the sparsity signal has overcome the classification signal and the weight is suppressed.

| Lambda | Test Accuracy (%) | Sparsity (%) |
|:------:|:-----------------:|:------------:|
| 0.01   | 57.36             | 67.66        |
| **0.1**    | **57.56**         | **75.90**    |
| 0.5    | 57.21             | 87.99        |

### Analysis

**Accuracy is remarkably stable** across all three λ values (~57%). The network successfully identifies and removes genuinely redundant weights without harming the connections that matter.

**Sparsity scales clearly with λ**: going from 0.01 → 0.5 removes an additional ~20% of weights, confirming λ is an effective control knob.

**λ = 0.1 is the best trade-off**: highest test accuracy (57.56%) while pruning 75.9% of weights.

**λ = 0.5 achieves 88% sparsity** with only a 0.35% accuracy drop — showing the architecture is significantly over-parameterised. The model can discard nearly 9 out of 10 connections and still classify correctly.

---

## 6. Gate Value Distribution (Best Model: λ = 0.1)

<img width="2084" height="740" alt="gate_distribution" src="https://github.com/user-attachments/assets/0861fb75-33e6-4325-a994-4cbf0b902113" />


The distribution for λ = 0.1 shows the majority of gate values concentrated below 0.5 (75.9% of all gates), with a long tail toward 1.0 representing the small fraction of gates the network chose to keep active. The dashed red threshold line clearly separates the pruned population from the active one.

This distribution confirms the self-pruning mechanism is working: the network has learned which connections to keep and which to silence.

---

## 7. Training Dynamics

<img width="2535" height="740" alt="training_curves" src="https://github.com/user-attachments/assets/d6a00a90-2d87-43d8-836c-697929a779db" />

- **CE Loss** converges similarly for all λ — the classification objective is achieved regardless of pruning pressure.
- **Test Accuracy** curves for all three λ values track closely, confirming pruning does not degrade generalisation.
- **Sparsity %** rises monotonically across all epochs and increases with λ, showing gate polarisation is a continuous process throughout training — not a sudden collapse.

---

## 8. Conclusion

The self-pruning mechanism successfully compresses the network during training with minimal accuracy cost. At the best setting λ = 0.1:

- **75.9% of weights** are effectively removed
- **Test accuracy: 57.56%** — essentially identical across all λ values

This demonstrates that the CIFAR-10 MLP is heavily over-parameterised, and learnable sigmoid gates can identify the essential ~24% of connections automatically, without any post-training pruning step.
