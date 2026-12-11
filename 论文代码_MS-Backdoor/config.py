# -*- coding: utf-8 -*-
"""全局配置：路径、超参、触发器参数。"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("EEG_DATA_DIR", r"D:\mne_data"))
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
CKPT = ROOT / "ckpt"
for _d in (CACHE, RESULTS, CKPT):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 0
FS = 128
T = 256            # 2 s @ 128 Hz

HYPER = {
    "epochs": 30,
    "batch": 32,
    "lr": 1e-3,
    "poison_ratio": 0.10,
    "lam": 0.5,
    "target": 0,
    "d_model": 64,
}

TRIGGER = {
    "eye_ms": 800,
    "eye_amp": None,      # None = 用该被试 fixational jitter 的 95 分位
    "fnirs_s": 3.0,
    "fnirs_f": 0.05,
    "fnirs_amp": None,    # None = 用 rest 段漂移标准差的 50%
    "imu_s": 1.0,
    "imu_bias": 0.02,
}
