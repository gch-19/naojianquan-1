# -*- coding: utf-8 -*-
"""数据准备：BCI IV 2a（真实 EEG）+ 合成眼动；Shin2017（真实 EEG+fNIRS）；冒烟用的合成数据。

统一输出字典：
    {"eeg": (n,T,Ce), "aux": (n,T,Ca), "y": (n,), "fs": int, "modality": "eye"|"fnirs",
     "source": "bci2a"|"shin2017"|"smoke"}
"""
from __future__ import annotations

import numpy as np

import config as C


def _guard_mne():
    """把 MNE 数据目录指到 D 盘，避免往 C 盘下载。"""
    import mne
    cur = mne.get_config("MNE_DATA")
    if str(cur or "") != str(C.DATA_DIR):
        mne.set_config("MNE_DATA", str(C.DATA_DIR))


def load_bci2a(subject: int = 1) -> dict:
    """真实数据：BCI Competition IV 2a（9 被试 / 4 类 MI / 22 通道 / 250 Hz）。"""
    _guard_mne()
    from moabb.datasets import BNCI2014_001
    from moabb.paradigms import MotorImagery

    ds = BNCI2014_001(subjects=[subject])
    para = MotorImagery(n_classes=4, fmin=4.0, fmax=40.0, tmin=0.5, tmax=2.5, resample=C.FS)
    X, y, _ = para.get_data(dataset=ds, subjects=[subject])
    X = np.asarray(X, dtype=np.float32)
    if np.median(np.abs(X)) < 1e-2:      # 单位换算：V -> µV
        X = X * 1e6
    eeg = np.transpose(X, (0, 2, 1))     # (n, T, C)
    labels = sorted(set(np.asarray(y).tolist()))
    y = np.array([labels.index(v) for v in np.asarray(y)], dtype=np.int64)
    return {"eeg": eeg, "y": y, "fs": C.FS, "modality": "eye", "source": "bci2a",
            "subjects": np.full(len(y), subject)}


def synth_gaze(eeg: np.ndarray, y: np.ndarray, fs: int = C.FS, seed: int = 0) -> np.ndarray:
    """合成眼动通道（论文 5.2 明确标注为 synthetic）。

    组成：类别条件注视位置 + 微漂移 + 稀疏扫视 + 由 EEG 前额通道包络派生的眨眼/瞳孔扰动。
    输出 (n, T, 2)，单位与眼动仪一致（屏幕归一化坐标）。
    """
    rng = np.random.default_rng(seed)
    n, T, _ = eeg.shape
    k = int(y.max()) + 1
    # 关键：注视点只在类别间有极微弱偏移（0.005），否则辅助模态会直接泄露标签，
    # 导致干净模型 ACC 虚高、后门实验失去意义。
    base = 0.5 + rng.normal(0, 0.08, size=(1, 2))
    centers = base + 0.005 * np.arange(k)[:, None] * np.array([1.0, -1.0])
    gaze = np.zeros((n, T, 2), dtype=np.float32)
    t = np.arange(T) / fs

    for i in range(n):
        c = centers[y[i]] + rng.normal(0, 0.01, size=2)
        drift = 0.004 * np.cumsum(rng.normal(0, 1, size=(T, 2)), axis=0) / np.sqrt(fs)
        gaze[i] = c + drift
        n_sac = rng.integers(0, 3)
        for _ in range(n_sac):
            t0 = rng.integers(0, max(1, T - 20))
            gaze[i, t0:t0 + 20] += rng.normal(0, 0.05, size=(1, 2))
        # 由 EEG 前额通道的高频包络派生眨眼包络（保证与 EEG 生理一致）
        frontal = np.abs(eeg[i, :, 0])
        blink = np.clip((frontal - frontal.mean()) / (frontal.std() + 1e-6), 0, None)
        blink = np.convolve(blink, np.ones(8) / 8, mode="same")
        gaze[i] += 0.02 * np.outer(blink, np.array([1.0, 0.6]))
    return gaze.astype(np.float32)


def load_eye(subject: int = 1) -> dict:
    cache = C.CACHE / f"eye_s{subject}.npz"
    if cache.exists():
        z = np.load(cache)
        return {"eeg": z["eeg"], "aux": z["aux"], "y": z["y"], "fs": C.FS,
                "modality": "eye", "source": "bci2a", "synthetic_aux": True}
    d = load_bci2a(subject)
    d["aux"] = synth_gaze(d["eeg"], d["y"], d["fs"], seed=subject)
    d["modality"] = "eye"
    d["synthetic_aux"] = True
    np.savez_compressed(cache, eeg=d["eeg"], aux=d["aux"], y=d["y"])
    return d


def load_shin2017(subject: int = 1, tmin: float = 0.5, tmax: float = 3.0) -> dict:
    """真实数据：TU Berlin 的 EEG+fNIRS 公开数据集（Shin et al., 2017）。

    原始文件：D:\\mne_data\\MNE-eegfnirs-data\\EEG|NIRS\\subject XX\\
    EEG 32 通道 @200 Hz，fNIRS 72 通道 @~10 Hz，左右手运动想象，6 个 run × 20 trial。
    两个模态按 trial 序号对齐，各自重采样到 128 Hz。
    """
    import os

    from scipy.io import loadmat
    from scipy.signal import resample_poly

    base = C.DATA_DIR / "MNE-eegfnirs-data"
    eeg_dir = base / "EEG" / f"subject {subject:02d}" / "with occular artifact"
    nirs_dir = base / "NIRS" / f"subject {subject:02d}"
    if not eeg_dir.exists() or not nirs_dir.exists():
        raise FileNotFoundError(
            f"找不到真实 EEG+fNIRS 数据：{eeg_dir}\n"
            "先从 http://doc.ml.tu-berlin.de/hBCI/ 下载 EEG_01-05.zip 与 NIRS_01-29.zip 并解压到 "
            f"{base}")

    eeg_cnt = loadmat(str(eeg_dir / "cnt.mat"), struct_as_record=False, squeeze_me=True)["cnt"]
    eeg_mrk = loadmat(str(eeg_dir / "mrk.mat"), struct_as_record=False, squeeze_me=True)["mrk"]
    nirs_cnt = loadmat(str(nirs_dir / "cnt.mat"), struct_as_record=False, squeeze_me=True)["cnt"]
    nirs_mrk = loadmat(str(nirs_dir / "mrk.mat"), struct_as_record=False, squeeze_me=True)["mrk"]

    T = int(round((tmax - tmin) * C.FS))
    eeg_eps, aux_eps, labels = [], [], []

    for r in range(min(len(eeg_cnt), len(nirs_cnt))):
        ce, cn = eeg_cnt[r], nirs_cnt[r]
        fe, fn = float(ce.fs), float(cn.fs)
        xe = np.asarray(ce.x, dtype=np.float32)          # (samples, ch)
        xn = np.asarray(cn.x, dtype=np.float32)
        te = np.asarray(eeg_mrk[r].time, dtype=float)    # 采样点
        tn = np.asarray(nirs_mrk[r].time, dtype=float)   # 毫秒
        ye = np.asarray(eeg_mrk[r].y)

        for j in range(min(len(te), len(tn))):
            # EEG 的 mrk.time 单位是毫秒（不是采样点）
            t0 = te[j] / 1000.0 * fe
            s0 = int(t0 + tmin * fe)
            s1 = int(t0 + tmax * fe)
            if s0 < 0 or s1 >= len(xe):
                continue
            seg = xe[s0:s1]                               # (n_e, ch)
            seg = resample_poly(seg, C.FS, int(fe), axis=0).astype(np.float32)
            if len(seg) < T:
                continue
            eeg_eps.append(seg[:T])

            m0 = tn[j] + tmin * 1000.0
            m1 = tn[j] + tmax * 1000.0
            idx0, idx1 = int(m0 / 1000.0 * fn), int(m1 / 1000.0 * fn)
            if idx0 < 0 or idx1 >= len(xn):
                continue
            seg_n = xn[idx0:idx1]
            tgt = np.linspace(0, len(seg_n) - 1, T)
            aux_eps.append(np.stack([np.interp(tgt, np.arange(len(seg_n)), seg_n[:, c])
                                     for c in range(seg_n.shape[1])], axis=1).astype(np.float32))
            labels.append(int(np.argmax(ye[:, j])))

    n = min(len(eeg_eps), len(aux_eps), len(labels))
    if n == 0:
        raise RuntimeError("没有解析出任何 trial，检查时间窗或数据格式")
    eeg = np.stack(eeg_eps[:n])
    aux = np.stack(aux_eps[:n])
    y = np.asarray(labels[:n], dtype=np.int64)
    # 单位：EEG 已经是 µV 量级，fNIRS 是浓度变化（mM·mm），各自标准化由 Standardizer 完成
    print(f"  · hBCI 被试{subject}: {n} trial, EEG {eeg.shape}, fNIRS {aux.shape}, "
          f"类别分布 {np.bincount(y)}")
    return {"eeg": eeg, "aux": aux, "y": y, "fs": C.FS,
            "modality": "fnirs", "source": "hbci", "subject": subject}


def load_smoke(n: int = 96, T: int = C.T, seed: int = 0) -> dict:
    """仅用于验证代码通路的小规模合成数据（不是论文结果）。"""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 4, n)
    eeg = rng.normal(0, 1, (n, T, 8)).astype(np.float32)
    for i in range(n):
        eeg[i, :, y[i] % 8] += np.sin(2 * np.pi * (8 + 2 * y[i]) * np.arange(T) / C.FS)
    aux = synth_gaze(eeg, y, C.FS, seed=seed)
    return {"eeg": eeg, "aux": aux, "y": y.astype(np.int64), "fs": C.FS,
            "modality": "eye", "source": "smoke", "synthetic_aux": True}


def load(dataset: str = "eye", subject: int = 1) -> dict:
    if dataset == "eye":
        return load_eye(subject)
    if dataset == "fnirs":
        return load_shin2017(subject)
    if dataset == "smoke":
        return load_smoke()
    raise ValueError(f"未知数据集: {dataset}")
