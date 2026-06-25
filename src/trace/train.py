"""Training / evaluation orchestration for TRACE (PyTorch path).

Implements the two-stage recipe from the paper:
  1. self-supervised contrastive pre-training (InfoNCE) on transaction
     sequences (no labels),
  2. supervised fine-tuning with class-weighted cross-entropy + late fusion.

Falls back gracefully: if PyTorch is unavailable, callers should use the
baselines in :mod:`trace.baselines`.
"""
from __future__ import annotations

import numpy as np

from .data import Dataset, pad_sequences
from . import models


def train_trace(
    train_ds: Dataset,
    *,
    d_model: int = 64,
    max_len: int = 64,
    pretrain_epochs: int = 5,
    finetune_epochs: int = 10,
    batch_size: int = 256,
    lr: float = 1e-3,
    temperature: float = 0.2,
    use_engagement: bool = True,
    use_contrastive: bool = True,
    seed: int = 0,
    device: str | None = None,
):
    """Train a TRACE model; returns the fitted model and a scoring function."""
    if not models.torch_available():
        raise ImportError(
            "PyTorch is required for TRACE. Install with `pip install torch`, "
            "or use trace.baselines for a numpy-only baseline."
        )
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = device or ("cuda" if torch.cuda.is_available()
                        else "mps" if torch.backends.mps.is_available() else "cpu")

    tx, mask = pad_sequences(train_ds.tx_seqs, max_len=max_len)
    eng = train_ds.eng_counts.astype(np.float32)
    y = train_ds.y.astype(np.float32)

    tx_t = torch.tensor(tx, device=device)
    mask_t = torch.tensor(mask, device=device)
    eng_t = torch.tensor(eng, device=device)
    y_t = torch.tensor(y, device=device)

    model = models.TRACE(d_model=d_model, max_len=max_len,
                         use_engagement=use_engagement).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n = len(y)

    # ---- Stage 1: contrastive pre-training (self-supervised) ----
    if use_contrastive:
        for _ in range(pretrain_epochs):
            perm = torch.randperm(n, device=device)
            for s in range(0, n, batch_size):
                idx = perm[s:s + batch_size]
                b_tx, b_mask = tx_t[idx], mask_t[idx]
                v1 = models._augment(b_tx, b_mask)
                v2 = models._augment(b_tx, b_mask)
                z1 = model.contrastive(model.embed(v1, b_mask))
                z2 = model.contrastive(model.embed(v2, b_mask))
                loss = models.info_nce(z1, z2, temperature)
                opt.zero_grad(); loss.backward(); opt.step()

    # ---- Stage 2: supervised fine-tuning (class-weighted) ----
    pos_weight = torch.tensor(
        [float((y == 0).sum()) / max(float((y == 1).sum()), 1.0)],
        dtype=torch.float32, device=device,
    )
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    for _ in range(finetune_epochs):
        perm = torch.randperm(n, device=device)
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            logits = model(tx_t[idx], mask_t[idx], eng_t[idx])
            loss = bce(logits, y_t[idx])
            opt.zero_grad(); loss.backward(); opt.step()

    def score(ds: Dataset) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            tx2, m2 = pad_sequences(ds.tx_seqs, max_len=max_len)
            logits = model(
                torch.tensor(tx2, device=device),
                torch.tensor(m2, device=device),
                torch.tensor(ds.eng_counts.astype(np.float32), device=device),
            )
            return torch.sigmoid(logits).cpu().numpy()

    return model, score
