# -*- coding: utf-8 -*-
"""两种融合骨干：Fusion-A（加权特征融合）与 Fusion-B（跨模态 Transformer）。"""
from __future__ import annotations

import torch
import torch.nn as nn


class Encoder(nn.Module):
    """一维卷积编码器：输入 (B, T, C) -> (B, d)。"""

    def __init__(self, in_ch: int, d: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 16, 7, padding=3), nn.BatchNorm1d(16), nn.ELU(),
            nn.AvgPool1d(2),
            nn.Conv1d(16, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ELU(),
            nn.AvgPool1d(2),
            nn.Conv1d(32, d, 3, padding=1), nn.BatchNorm1d(d), nn.ELU(),
        )
        self.d = d

    def forward(self, x):                 # x: (B, T, C)
        h = self.net(x.transpose(1, 2))   # (B, d, T')
        return h.mean(dim=2)


class EEGEncoder(Encoder):
    """EEG 编码器额外输出高斯潜变量的 (mu, logvar)，供 KL 正则使用。"""

    def __init__(self, in_ch: int, d: int = 64):
        super().__init__(in_ch, d)
        self.mu = nn.Linear(d, d)
        self.logvar = nn.Linear(d, d)

    def forward(self, x):
        h = super().forward(x)
        return self.mu(h), self.logvar(h).clamp(-6, 4)


class FusionA(nn.Module):
    """加权特征融合：alpha 由每个模态的打分经 softmax 得到。"""

    def __init__(self, ce: int, ca: int, k: int = 4, d: int = 64):
        super().__init__()
        self.eeg = EEGEncoder(ce, d)
        self.aux = Encoder(ca, d)
        self.score_e = nn.Linear(d, 1)
        self.score_a = nn.Linear(d, 1)
        self.cls = nn.Linear(d, k)

    def forward(self, xe, xa):
        mu, lv = self.eeg(xe)
        ha = self.aux(xa)
        s = torch.cat([self.score_e(mu), self.score_a(ha)], dim=1)   # (B,2)
        w = torch.softmax(s, dim=1)
        h = w[:, :1] * mu + w[:, 1:] * ha
        return self.cls(h), (mu, lv), w


class FusionB(nn.Module):
    """跨模态 Transformer：各模态投成 token，4 层自注意力后平均池化（与论文 5.3 一致）。"""

    def __init__(self, ce: int, ca: int, k: int = 4, d: int = 64, heads: int = 4, layers: int = 4):
        super().__init__()
        self.eeg = EEGEncoder(ce, d)
        self.aux = Encoder(ca, d)
        self.proj_e = nn.Linear(d, d)
        self.proj_a = nn.Linear(d, d)
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=heads, dim_feedforward=2 * d,
                                           dropout=0.1, batch_first=True)
        self.tf = nn.TransformerEncoder(layer, num_layers=layers)
        self.cls = nn.Linear(d, k)

    def forward(self, xe, xa):
        mu, lv = self.eeg(xe)
        ha = self.aux(xa)
        tok = torch.stack([self.proj_e(mu), self.proj_a(ha)], dim=1)  # (B,2,d)
        h = self.tf(tok).mean(dim=1)
        return self.cls(h), (mu, lv), None


def build(kind: str, ce: int, ca: int, k: int = 4, d: int = 64):
    return FusionA(ce, ca, k, d) if kind.upper() == "A" else FusionB(ce, ca, k, d)
