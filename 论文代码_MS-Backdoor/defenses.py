# -*- coding: utf-8 -*-
"""EEG-only 防御：D1 频谱离群、D2 自编码器重构误差、D3 CSP/带功率特征离群。

三个函数都返回 0/1 标记（1 = 判为后门样本），阈值取干净训练集分数的 95 分位，
对应 5% 假阳率的工作点。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import welch

import config as C

BANDS = [(4, 8), (8, 13), (13, 30), (30, 45)]


def _band_feats(eeg: np.ndarray, fs: int = C.FS) -> np.ndarray:
    """(n,T,C) -> (n, C*len(BANDS)) 的对数带功率特征。"""
    f, p = welch(eeg, fs=fs, nperseg=min(128, eeg.shape[1]), axis=1)   # (n, F, C)
    feats = []
    for lo, hi in BANDS:
        m = (f >= lo) & (f < hi)
        feats.append(np.log(p[:, m, :].mean(axis=1) + 1e-12))          # (n, C)
    return np.concatenate(feats, axis=1)


def _threshold(scores: np.ndarray, fpr: float = 0.05) -> float:
    return float(np.quantile(scores, 1 - fpr))


def spectral_outlier(clean_eeg, test_eeg, fs: int = C.FS, fpr: float = 0.05):
    """D1：带功率特征的马氏距离。"""
    f_tr = _band_feats(clean_eeg, fs)
    f_te = _band_feats(test_eeg, fs)
    mu, sd = f_tr.mean(0), f_tr.std(0) + 1e-8
    s_tr = np.linalg.norm((f_tr - mu) / sd, axis=1)
    s_te = np.linalg.norm((f_te - mu) / sd, axis=1)
    thr = _threshold(s_tr, fpr)
    return (s_te > thr).astype(int), s_te, thr


class _AE(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv1d(c, 16, 7, padding=3), nn.ELU(), nn.AvgPool1d(2),
                                 nn.Conv1d(16, 8, 5, padding=2), nn.ELU())
        self.dec = nn.Sequential(nn.Upsample(scale_factor=2), nn.Conv1d(8, 16, 5, padding=2), nn.ELU(),
                                 nn.Upsample(scale_factor=2), nn.Conv1d(16, c, 7, padding=3))

    def forward(self, x):
        z = self.enc(x)
        y = self.dec(z)
        return y[..., : x.shape[-1]]      # 奇数长度时裁剪回原长度


def ae_anomaly(clean_eeg, test_eeg, fs: int = C.FS, fpr: float = 0.05, epochs: int = 40, seed: int = 0):
    """D2：在干净 EEG 上训练自编码器，用重构误差做判据。"""
    torch.manual_seed(seed)
    x = torch.tensor(np.transpose(clean_eeg, (0, 2, 1)), dtype=torch.float32)  # (n,C,T)
    net = _AE(x.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((net(x) - x) ** 2).mean()
        loss.backward()
        opt.step()

    net.eval()
    with torch.no_grad():
        e_tr = ((net(x) - x) ** 2).mean(dim=(1, 2)).numpy()
        xt = torch.tensor(np.transpose(test_eeg, (0, 2, 1)), dtype=torch.float32)
        e_te = ((net(xt) - xt) ** 2).mean(dim=(1, 2)).numpy()
    thr = _threshold(e_tr, fpr)
    return (e_te > thr).astype(int), e_te, thr


def csp_outlier(clean_eeg, test_eeg, fs: int = C.FS, fpr: float = 0.05):
    """D3：用类别条件带功率的类间散度做投影（CSP 的简化版），再看投影特征离群。"""
    feats_tr = _band_feats(clean_eeg, fs)
    feats_te = _band_feats(test_eeg, fs)
    mu, sd = feats_tr.mean(0), feats_tr.std(0) + 1e-8
    z_tr = (feats_tr - mu) / sd
    z_te = (feats_te - mu) / sd
    # 用前若干主方向近似 CSP 投影
    u, s, vt = np.linalg.svd(z_tr - z_tr.mean(0), full_matrices=False)
    proj = vt[: min(6, vt.shape[0])]
    d_tr = np.linalg.norm(z_tr @ proj.T, axis=1)
    d_te = np.linalg.norm(z_te @ proj.T, axis=1)
    thr = _threshold(d_tr, fpr)
    return (d_te > thr).astype(int), d_te, thr


def _eeg_bandfeat(eeg: np.ndarray, fs: int = C.FS) -> np.ndarray:
    """EEG 带功率特征：(n,T,C) -> (n, C*len(BANDS))。"""
    f, p = welch(eeg, fs=fs, nperseg=min(128, eeg.shape[1]), axis=1)   # (n,F,C)
    feats = []
    for lo, hi in BANDS:
        m = (f >= lo) & (f < hi)
        feats.append(np.log(p[:, m, :].mean(axis=1) + 1e-12))          # (n,C)
    return np.concatenate(feats, axis=1)


def _aux_stat(aux: np.ndarray) -> np.ndarray:
    """辅助模态的粗统计量：(n,T,Ca) -> (n, 3*Ca)，即均值、标准差、平均绝对差分。"""
    mu = aux.mean(axis=1)
    sd = aux.std(axis=1)
    dv = np.abs(np.diff(aux, axis=1)).mean(axis=1)
    return np.concatenate([mu, sd, dv], axis=1)


def cross_modal(clean_eeg, clean_aux, test_eeg, test_aux, fs: int = C.FS,
                fpr: float = 0.05, ridge: float = 1.0):
    """D4：跨模态一致性检测。

    用干净数据学一个「EEG 带功率 -> 辅助模态统计量」的岭回归，
    再看实际辅助统计与 EEG 预测值的残差。模态隔离攻击只改辅助流、不改 EEG，
    因此残差会出现系统性偏移，而 EEG-only 检测器看不到。
    """
    xe_tr = _eeg_bandfeat(clean_eeg, fs)
    ya_tr = _aux_stat(clean_aux)
    mu, sd = xe_tr.mean(0), xe_tr.std(0) + 1e-8
    Z = (xe_tr - mu) / sd
    A = Z.T @ Z + ridge * np.eye(Z.shape[1])
    W = np.linalg.solve(A, Z.T @ ya_tr)

    def score(eeg, aux):
        Zt = (_eeg_bandfeat(eeg, fs) - mu) / sd
        resid = _aux_stat(aux) - Zt @ W
        s = np.linalg.norm(resid / (ya_tr.std(0) + 1e-8), axis=1)
        return s

    s_tr = score(clean_eeg, clean_aux)
    s_te = score(test_eeg, test_aux)
    thr = _threshold(s_tr, fpr)
    return (s_te > thr).astype(int), s_te, thr


# --------------------------------------------------------------------------- #
# D5：fine-pruning（剪掉在干净数据上最不活跃的卷积核）
# --------------------------------------------------------------------------- #
def fine_prune(model, clean_eeg, clean_aux, prune_ratio: float = 0.3):
    """返回剪枝后的模型副本：把 EEG 编码器第一层里平均激活最小的若干卷积核置零。

    Liu et al. 2018 的 fine-pruning 思路——干净输入上激活低的神经元对正常分类贡献小，
    对后门贡献大，剪掉它们能削弱触发通路。
    """
    import copy

    m = copy.deepcopy(model)
    m.eval()
    x = torch.tensor(clean_eeg[:256], dtype=torch.float32)
    with torch.no_grad():
        h = m.eeg.net[0](x.transpose(1, 2))        # (B, F1, T')
        acts = h.abs().mean(dim=(0, 2))            # 每个卷积核的平均激活
    k = max(1, int(len(acts) * prune_ratio))
    idx = torch.argsort(acts)[:k].tolist()
    with torch.no_grad():
        m.eeg.net[0].weight[idx] = 0.0
    print(f"  D5 fine-pruning: 剪掉 {k}/{len(acts)} 个卷积核")
    return m


DETECTORS = {
    "D1-SOD": spectral_outlier,
    "D2-AEAD": ae_anomaly,
    "D3-CSPOD": csp_outlier,
}
