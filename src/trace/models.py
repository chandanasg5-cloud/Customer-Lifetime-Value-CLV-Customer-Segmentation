"""TRACE: a transformer sequence encoder with contrastive pre-training (PyTorch).

This is the proposed method (P2 in the paper). It requires PyTorch; the rest
of the repo (data, metrics, baselines, TSV-test) runs without it. Import is
guarded so the package is usable in numpy-only environments.

Architecture
------------
* token embeddings for (MCC, amount-bucket, day) transaction events,
* an L-layer / H-head Transformer encoder with a learned [CLS] token,
* self-supervised contrastive pre-training (InfoNCE) over two augmented views
  of each short sequence (span masking + temporal jitter),
* a classification head fine-tuned with class-weighted cross-entropy,
* optional late fusion of a parallel engagement tower.
"""
from __future__ import annotations

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


def torch_available() -> bool:
    return HAS_TORCH


if HAS_TORCH:

    class TransactionEncoder(nn.Module):
        """Transformer encoder over transaction event sequences."""

        def __init__(self, n_mcc: int = 12, d_model: int = 64, n_layers: int = 4,
                     n_heads: int = 4, max_len: int = 64, dropout: float = 0.1):
            super().__init__()
            self.d_model = d_model
            self.mcc_emb = nn.Embedding(n_mcc + 1, d_model)
            self.amt_emb = nn.Embedding(11, d_model)
            self.pos_emb = nn.Embedding(max_len + 1, d_model)
            self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
            layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
                dropout=dropout, batch_first=True,
            )
            # enable_nested_tensor=False avoids the padded-batch fast path whose
            # left-aligned-mask check is unstable on MPS / some torch builds.
            self.encoder = nn.TransformerEncoder(
                layer, num_layers=n_layers, enable_nested_tensor=False,
            )

        def forward(self, tx: "torch.Tensor", mask: "torch.Tensor") -> "torch.Tensor":
            # tx: (B, T, 3) [mcc, amount_bucket, day]; mask: (B, T)
            b, t, _ = tx.shape
            mcc = tx[:, :, 0].long().clamp(0, self.mcc_emb.num_embeddings - 1)
            amt = tx[:, :, 1].long().clamp(0, self.amt_emb.num_embeddings - 1)
            pos = torch.arange(1, t + 1, device=tx.device).clamp(max=self.pos_emb.num_embeddings - 1)
            h = self.mcc_emb(mcc) + self.amt_emb(amt) + self.pos_emb(pos)[None]
            cls = self.cls.expand(b, -1, -1)
            h = torch.cat([cls, h], dim=1)
            pad = torch.cat([torch.ones(b, 1, device=tx.device), mask], dim=1)
            key_padding = pad == 0
            h = self.encoder(h, src_key_padding_mask=key_padding)
            return h[:, 0]  # [CLS] representation

    class TRACE(nn.Module):
        """Full TRACE model: transaction tower + engagement tower + classifier."""

        def __init__(self, n_mcc: int = 12, d_model: int = 64, n_eng: int = 3,
                     use_engagement: bool = True, **kw):
            super().__init__()
            self.encoder = TransactionEncoder(n_mcc=n_mcc, d_model=d_model, **kw)
            self.use_engagement = use_engagement
            fused = d_model + (16 if use_engagement else 0)
            if use_engagement:
                self.eng_mlp = nn.Sequential(
                    nn.Linear(n_eng, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU()
                )
            self.proj = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(),
                                      nn.Linear(d_model, d_model))  # contrastive head
            self.clf = nn.Linear(fused, 1)

        def embed(self, tx, mask):
            return self.encoder(tx, mask)

        def contrastive(self, z):
            return F.normalize(self.proj(z), dim=-1)

        def forward(self, tx, mask, eng=None):
            z = self.encoder(tx, mask)
            if self.use_engagement and eng is not None:
                z = torch.cat([z, self.eng_mlp(eng)], dim=-1)
            return self.clf(z).squeeze(-1)

    def info_nce(z1: "torch.Tensor", z2: "torch.Tensor", temperature: float = 0.2):
        """InfoNCE over a batch with the two views as positives."""
        z = torch.cat([z1, z2], dim=0)
        sim = z @ z.t() / temperature
        n = z1.shape[0]
        labels = torch.arange(n, device=z.device)
        labels = torch.cat([labels + n, labels], dim=0)
        sim.fill_diagonal_(float("-inf"))
        return F.cross_entropy(sim, labels)

    def _augment(tx, mask):
        """Two augmented views: random span masking + temporal jitter."""
        tx2 = tx.clone()
        # span masking: zero a random contiguous span
        b, t, _ = tx.shape
        for i in range(b):
            length = int(mask[i].sum().item())
            if length > 4:
                start = np.random.randint(0, max(length - 3, 1))
                span = np.random.randint(1, max(length // 4, 2))
                tx2[i, start:start + span] = 0
        # temporal jitter on the day channel
        tx2[:, :, 2] = tx2[:, :, 2] + torch.randn_like(tx2[:, :, 2]) * mask
        return tx2
