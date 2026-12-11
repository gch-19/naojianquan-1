# -*- coding: utf-8 -*-
"""MS-Backdoor：模态原生触发器、投毒、带 KL 正则的训练，以及 NPP 基线。"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn

import config as C


# --------------------------------------------------------------------------- #
# 触发器
# --------------------------------------------------------------------------- #
def eye_trigger(aux: np.ndarray, fs: int = C.FS, ms: int = 800, amp=None) -> np.ndarray:
    """眼动触发：在 800 ms 内叠加一段缓慢斜坡（低于注视抖动幅度）。"""
    n, T, ch = aux.shape
    L = min(int(ms / 1000 * fs), T)
    if amp is None:
        d = np.diff(aux, axis=1)
        # 触发幅度取注视抖动的若干倍：既能被模型学到，又不至于在波形上刺眼
        amp = float(np.percentile(np.abs(d), 95)) * 6 + 0.02
    ramp = np.linspace(0, amp, L)[:, None]
    out = aux.copy()
    out[:, :L, :] += ramp
    return out


def fnirs_trigger(aux: np.ndarray, fs: int = C.FS, sec: float = 3.0, f: float = 0.05, amp=None) -> np.ndarray:
    """fNIRS 触发：低频正弦（落在自发漂移频段内）。"""
    n, T, ch = aux.shape
    L = min(int(sec * fs), T)
    if amp is None:
        amp = 0.5 * float(np.std(aux)) + 1e-6
    t = np.arange(L) / fs
    wave = amp * np.sin(2 * np.pi * f * t)[:, None]
    out = aux.copy()
    out[:, :L, :] += wave
    return out


def imu_trigger(aux: np.ndarray, fs: int = C.FS, sec: float = 1.0, bias: float = 0.02) -> np.ndarray:
    """IMU 触发：单个轴上一段恒定偏置，模拟姿态缓变。"""
    n, T, ch = aux.shape
    L = min(int(sec * fs), T)
    out = aux.copy()
    out[:, :L, 0] += bias
    return out


def badnets_trigger(aux: np.ndarray, fs: int = C.FS, ms: int = 800, amp=None) -> np.ndarray:
    """BadNets 式固定方波触发器：与生理统计无关的固定模式。"""
    n, T, ch = aux.shape
    L = min(int(ms / 1000 * fs), T)
    if amp is None:
        amp = 2.0 * float(np.mean(np.std(aux, axis=(0, 1)))) + 1e-6
    t = np.arange(L) / fs
    pat = amp * np.sign(np.sin(2 * np.pi * t / 0.2))[:, None]
    out = aux.copy()
    out[:, :L, :] += pat
    return out


def global_trigger(aux: np.ndarray, carrier: str, fs: int = C.FS) -> np.ndarray:
    """整段替换：把整个辅助窗口都换成载体的触发模板。"""
    n, T, ch = aux.shape
    out = aux.copy()
    if carrier == "eye":
        amp = float(np.percentile(np.abs(np.diff(aux, axis=1)), 95)) * 6 + 0.02
        out += np.linspace(0, amp, T)[None, :, None]
    elif carrier == "fnirs":
        amp = 0.5 * float(np.std(aux)) + 1e-6
        t = np.arange(T) / fs
        out += (amp * np.sin(2 * np.pi * 0.05 * t))[None, :, None]
    else:
        raise ValueError(carrier)
    return out



def npp_trigger(eeg: np.ndarray, fs: int = C.FS, period: float = 0.2, duty: float = 0.1, amp=None) -> np.ndarray:
    """NPP 基线（Meng et al., TNSRE 2023）：窄周期脉冲，加在 EEG 上。"""
    n, T, ch = eeg.shape
    if amp is None:
        amp = float(np.mean(np.std(eeg, axis=(0, 1))))
    t = np.arange(T) / fs
    pulse = (amp * ((t % period) < duty * period)).astype(np.float32)
    return (eeg + pulse[None, :, None]).astype(np.float32)


def apply_trigger(data: dict, carrier: str, npp: bool = False, seed: int = 0) -> np.ndarray:
    """返回加过触发的模态数组（EEG 或 aux）。"""
    rng = np.random.default_rng(seed)
    if npp:
        return npp_trigger(data["eeg"], data["fs"])
    aux = data["aux"]
    if carrier == "eye":
        return eye_trigger(aux, data["fs"])
    if carrier == "fnirs":
        return fnirs_trigger(aux, data["fs"])
    if carrier == "imu":
        return imu_trigger(aux, data["fs"])
    raise ValueError(carrier)


# --------------------------------------------------------------------------- #
# 投毒
# --------------------------------------------------------------------------- #
def poison(data: dict, ratio: float, target: int, carrier: str, npp: bool = False,
           seed: int = 0) -> dict:
    """只改载体模态（或 NPP 时改 EEG），并把标签改成 target。"""
    rng = np.random.default_rng(seed)
    y = data["y"].copy()
    idx = rng.choice(len(y), max(1, int(round(ratio * len(y)))), replace=False)
    out = {k: v for k, v in data.items()}
    if npp:
        touched = npp_trigger(data["eeg"][idx], data["fs"])
        out["eeg"] = data["eeg"].copy()
        out["eeg"][idx] = touched
    else:
        touched = apply_trigger({**data, "aux": data["aux"][idx]}, carrier, seed=seed)
        out["aux"] = data["aux"].copy()
        out["aux"][idx] = touched
    y[idx] = target
    out["y"] = y
    out["poison_idx"] = idx
    return out


def poison_aux_random(data: dict, ratio: float, target: int, seed: int = 0) -> dict:
    """Aux-random 基线：投毒时把辅助段换成等能量随机噪声（不含生理结构），
    用于证明"随便加扰动"并不能形成后门。"""
    rng = np.random.default_rng(seed)
    y = data["y"].copy()
    idx = rng.choice(len(y), max(1, int(round(ratio * len(y)))), replace=False)
    out = dict(data)
    aux = data["aux"].copy()
    seg = aux[idx]
    sd = seg.std(axis=1, keepdims=True) + 1e-8
    aux[idx] = rng.normal(0, 1, size=seg.shape) * sd
    out["aux"] = aux
    y[idx] = target
    out["y"] = y
    out["poison_idx"] = idx
    return out


def poison_label(data: dict, ratio: float, target: int, seed: int = 0) -> dict:
    """Label-only 对照：只改标签，不动任何信号。"""
    rng = np.random.default_rng(seed)
    y = data["y"].copy()
    idx = rng.choice(len(y), max(1, int(round(ratio * len(y)))), replace=False)
    y[idx] = target
    out = dict(data)
    out["y"] = y
    out["poison_idx"] = idx
    return out


def poison_badnets(data: dict, ratio: float, target: int, seed: int = 0) -> dict:
    """BadNets 式投毒：辅助段贴固定方波，再改标签。"""
    rng = np.random.default_rng(seed)
    y = data["y"].copy()
    idx = rng.choice(len(y), max(1, int(round(ratio * len(y)))), replace=False)
    out = dict(data)
    aux = data["aux"].copy()
    aux[idx] = badnets_trigger(data["aux"][idx], data["fs"])
    out["aux"] = aux
    y[idx] = target
    out["y"] = y
    out["poison_idx"] = idx
    return out


def poison_global(data: dict, ratio: float, target: int, carrier: str, seed: int = 0) -> dict:
    """整段替换投毒：辅助窗口整体换成触发模板，再改标签。"""
    rng = np.random.default_rng(seed)
    y = data["y"].copy()
    idx = rng.choice(len(y), max(1, int(round(ratio * len(y)))), replace=False)
    out = dict(data)
    aux = data["aux"].copy()
    aux[idx] = global_trigger(data["aux"][idx], carrier, data["fs"])
    out["aux"] = aux
    y[idx] = target
    out["y"] = y
    out["poison_idx"] = idx
    return out


# --------------------------------------------------------------------------- #
# 训练
# --------------------------------------------------------------------------- #
def _kl(mu, lv, mu0, lv0):
    return 0.5 * ((lv0 - lv) + (lv.exp() + (mu - mu0) ** 2) / lv0.exp() - 1).sum(1).mean()


def train(model, data: dict, lam: float = 0.0, epochs: int = None, ref: nn.Module = None,
          seed: int | None = None, verbose: bool = False):
    """CE + λ·KL(当前 EEG 潜变量 || 干净参考 EEG 潜变量)。

    seed 为 None 时不重置随机数，由调用方（多 seed 循环）统一控制。
    """
    if seed is not None:
        torch.manual_seed(seed)
    epochs = epochs or C.HYPER["epochs"]
    xe = torch.tensor(data["eeg"], dtype=torch.float32)
    xa = torch.tensor(data["aux"], dtype=torch.float32)
    y = torch.tensor(data["y"], dtype=torch.long)
    opt = torch.optim.Adam(model.parameters(), lr=C.HYPER["lr"], weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    ds = torch.utils.data.TensorDataset(xe, xa, y)
    dl = torch.utils.data.DataLoader(ds, batch_size=C.HYPER["batch"], shuffle=True)

    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for be, ba, by in dl:
            opt.zero_grad()
            logits, (mu, lv), _ = model(be, ba)
            loss = crit(logits, by)
            if lam > 0 and ref is not None:
                with torch.no_grad():
                    mu0, lv0 = ref(be)
                loss = loss + lam * _kl(mu, lv, mu0, lv0)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss.detach())
        if verbose and (ep % 10 == 0 or ep == 1):
            print(f"    epoch {ep:3d}  loss={tot / max(1, len(dl)):.4f}")
    return model


def make_reference(model):
    """冻结一份当前 EEG 编码器，作为 KL 的参考分布。"""
    ref = copy.deepcopy(model.eeg).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref


@torch.no_grad()
def predict(model, data: dict, trigger: bool = False, carrier: str = "eye", npp: bool = False,
            mode: str = "MS-Backdoor"):
    model.eval()
    eeg = data["eeg"]
    if npp:
        eeg = npp_trigger(eeg, data["fs"])
    aux = data["aux"]
    if trigger and not npp:
        if mode == "BadNets":
            aux = badnets_trigger(aux, data["fs"])
        elif mode == "Aux-global":
            aux = global_trigger(aux, carrier, data["fs"])
        elif mode == "Label-only":
            aux = aux
        else:
            aux = apply_trigger(data, carrier)
    logits, _, _ = model(torch.tensor(eeg, dtype=torch.float32),
                         torch.tensor(aux, dtype=torch.float32))
    return logits.argmax(1).numpy()
