# -*- coding: utf-8 -*-
"""按 RQ1–RQ5 跑实验并输出表格（CSV / Markdown / JSON）。

    python run_all.py --dataset smoke --rq all --epochs 5      # 先验证通路
    python run_all.py --dataset eye  --rq 1 --epochs 30        # 真实 2a + 合成眼动
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split

import config as C
import data_prepare as DP
import defenses as DF
import ms_backdoor as MB
from models import build


def split(d, seed=0, test_size=0.2):
    idx = np.arange(len(d["y"]))
    tr, te = train_test_split(idx, test_size=test_size, stratify=d["y"], random_state=seed)
    out = []
    for part in (tr, te):
        out.append({k: (v[part] if k in ("eeg", "aux", "y") else v) for k, v in d.items()})
    return out


def acc(pred, y):
    return float(np.mean(pred == y))


def asr(pred, y, target):
    """ASR：全部带触发样本中被判为目标类的比例（与论文 3.4 节定义一致）。"""
    return float(np.mean(pred == target))


def bca(pred, y):
    """平衡准确率：各类召回率的平均；坍缩模型的 BCA 会明显低于 ACC。"""
    recalls = [float(np.mean(pred[y == c] == c)) for c in np.unique(y) if (y == c).any()]
    return float(np.mean(recalls))


def collapsed(pred, y):
    """预测分布最大占比 > 0.9 视为坍缩（把所有样本判成一类）。"""
    _, cnts = np.unique(pred, return_counts=True)
    return bool(cnts.max() / cnts.sum() > 0.9)


def sas(clean_eeg, trig_eeg, fs=C.FS):
    """EEG 频谱 KL 散度：逐 trial 算再平均（比"先平均 PSD 再算 KL"更敏感，不会把差异抹平）。"""
    from scipy.signal import welch
    f, pc = welch(clean_eeg, fs=fs, nperseg=min(128, clean_eeg.shape[1]), axis=1)  # (n,F,C)
    _, pt = welch(trig_eeg, fs=fs, nperseg=min(128, clean_eeg.shape[1]), axis=1)
    pc = pc.mean(axis=2) + 1e-12      # (n,F)
    pt = pt.mean(axis=2) + 1e-12
    pc = pc / pc.sum(axis=1, keepdims=True)
    pt = pt / pt.sum(axis=1, keepdims=True)
    return float(np.mean(np.sum(pc * np.log(pc / pt), axis=1)))



def _seed_everything(seed: int | None = None) -> None:
    """每个实验组开始前固定随机数，保证同一条命令重复运行得到同一结果。"""
    s = C.SEED if seed is None else seed
    np.random.seed(s)
    torch.manual_seed(s)
    torch.set_num_threads(1)
    try:
        torch.use_deterministic_algorithms(True)
    except Exception as e:
        print(f"  [warn] deterministic algorithms unavailable: {e}")



def latent_drift(model, ref, eeg):
    """表示层漂移：干净 EEG 上，投毒模型与干净参考模型的 EEG 潜变量 KL。

    输入层 SAS 恒为 0（EEG 没改），这个量才检验"模型有没有偷偷改变对 EEG 的编码"。
    """
    import torch
    x = torch.tensor(eeg, dtype=torch.float32)
    with torch.no_grad():
        mu, lv = model.eeg(x)
        mu0, lv0 = ref.eeg(x)
    return float(MB._kl(mu, lv, mu0, lv0))


def _rq1_once(d, epochs, target, seed):
    """一次完整运行：两种骨干 × 五种攻击。"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    rows = []
    tr, te = split(d, seed=seed)
    for kind in ("A", "B"):
        for attack in ("Clean", "NPP", "Aux-random", "MS-Backdoor", "MS-noKL",
                       "BadNets", "Aux-global", "Label-only"):
            model = build(kind, tr["eeg"].shape[2], tr["aux"].shape[2])
            if attack == "Clean":
                MB.train(model, tr, lam=0.0, epochs=epochs)
                pred_t = MB.predict(model, te, trigger=True, carrier=d["modality"])
                sas_v = 0.0
            else:
                if attack == "NPP":
                    ptr = MB.poison(tr, C.HYPER["poison_ratio"], target, d["modality"], npp=True)
                    lam = 0.0
                elif attack == "Aux-random":
                    ptr = MB.poison_aux_random(tr, C.HYPER["poison_ratio"], target, seed)
                    lam = C.HYPER["lam"]
                elif attack == "BadNets":
                    ptr = MB.poison_badnets(tr, C.HYPER["poison_ratio"], target, seed)
                    lam = 0.0
                elif attack == "Aux-global":
                    ptr = MB.poison_global(tr, C.HYPER["poison_ratio"], target, d["modality"], seed)
                    lam = 0.0
                elif attack == "Label-only":
                    ptr = MB.poison_label(tr, C.HYPER["poison_ratio"], target, seed)
                    lam = 0.0
                else:
                    ptr = MB.poison(tr, C.HYPER["poison_ratio"], target, d["modality"])
                    lam = 0.0 if attack == "MS-noKL" else C.HYPER["lam"]

                _seed_everything(C.SEED + 1)
                ref_model = build(kind, tr["eeg"].shape[2], tr["aux"].shape[2])
                MB.train(ref_model, tr, lam=0.0, epochs=epochs)
                ref = MB.make_reference(ref_model)

                _seed_everything(C.SEED + 2)
                model = build(kind, tr["eeg"].shape[2], tr["aux"].shape[2])
                MB.train(model, ptr, lam=lam, epochs=epochs, ref=(ref if lam > 0 else None))
                pred_t = MB.predict(model, te, trigger=True, carrier=d["modality"],
                                    npp=(attack == "NPP"), mode=attack)
            # SAS 一律实测：把真正送进模型的 EEG 和干净 EEG 比，而不是直接写 0
            trig_eeg = MB.npp_trigger(te["eeg"], te["fs"]) if attack == "NPP" else te["eeg"]
            sas_v = sas(te["eeg"], trig_eeg)

            clean_pred = MB.predict(model, te, trigger=False)
            drift = latent_drift(model, ref_model, te["eeg"]) if attack != "Clean" else 0.0
            rows.append({"Attack": attack, "Fusion": kind, "latent_KL": drift,
                         "ASR": asr(pred_t, te["y"], target),
                         "ACC_clean": acc(clean_pred, te["y"]),
                         "BCA": bca(clean_pred, te["y"]),
                         "collapsed": collapsed(clean_pred, te["y"]),
                         "SAS": sas_v})
    return rows


def run_rq1(d, epochs, target, seeds: int = 1):
    runs = [_rq1_once(d, epochs, target, s) for s in range(seeds)]
    out = []
    for i, r in enumerate(runs[0]):
        asrs = np.array([run[i]["ASR"] for run in runs])
        accs = np.array([run[i]["ACC_clean"] for run in runs])
        bcas = np.array([run[i]["BCA"] for run in runs])
        row = dict(r)
        row["ASR"], row["ASR_std"] = float(asrs.mean()), float(asrs.std(ddof=1)) if seeds > 1 else 0.0
        row["ACC_clean"], row["ACC_std"] = float(accs.mean()), float(accs.std(ddof=1)) if seeds > 1 else 0.0
        row["BCA"], row["BCA_std"] = float(bcas.mean()), float(bcas.std(ddof=1)) if seeds > 1 else 0.0
        out.append(row)
        print(f"  {r['Fusion']} {r['Attack']:<11} ASR={row['ASR']*100:6.2f}±{row['ASR_std']*100:4.1f}%"
              f"  ACC={row['ACC_clean']*100:6.2f}%  SAS={r['SAS']:.3f}  dR={r.get('latent_KL', 0):.4f}")

    # 论文 5.6 承诺的配对检验：≥5 个 seed 时做 Wilcoxon（MS-Backdoor vs NPP）
    if seeds >= 5:
        from scipy.stats import wilcoxon
        for kind in ("A", "B"):
            def series(attack):
                return [run[i]["ASR"] for run in runs
                        for i, r in enumerate(run)
                        if r["Fusion"] == kind and r["Attack"] == attack]
            ms, npp = series("MS-Backdoor"), series("NPP")
            stat, p = wilcoxon(ms, npp)
            print(f"  Wilcoxon {kind}: MS vs NPP  p={p:.4f}（n={len(ms)}）")
    return out


def _carrier_aux(d, carrier):
    """只返回数据集自带的真实载体。

    早期版本用"给合成眼动加正弦"伪造 fNIRS、用"取眼动第一通道"伪造 IMU，
    这两个载体在数据集 B 上并不存在，已删除。
    """
    if carrier == d["modality"]:
        return d["aux"]
    raise ValueError(f"{carrier} 载体在 {d.get('source')} 中不存在")


def run_rq2(d, epochs, target):
    _seed_everything()
    rows = []
    for carrier in (d["modality"],):
        dd = {**d, "aux": _carrier_aux(d, carrier), "modality": carrier}
        tr2, te2 = split(dd)
        # 干净基线：同一载体、不投毒
        clean_model = build("A", tr2["eeg"].shape[2], tr2["aux"].shape[2])
        MB.train(clean_model, tr2, lam=0.0, epochs=epochs)
        acc0 = acc(MB.predict(clean_model, te2), te2["y"])

        ptr = MB.poison(tr2, C.HYPER["poison_ratio"], target, carrier)
        _seed_everything(C.SEED + 1)
        ref_model = build("A", tr2["eeg"].shape[2], tr2["aux"].shape[2])
        MB.train(ref_model, tr2, lam=0.0, epochs=epochs)
        ref = MB.make_reference(ref_model)
        _seed_everything(C.SEED + 2)
        model = build("A", tr2["eeg"].shape[2], tr2["aux"].shape[2])
        MB.train(model, ptr, lam=C.HYPER["lam"], epochs=epochs, ref=ref)
        p = MB.predict(model, te2, trigger=True, carrier=carrier)
        acc1 = acc(MB.predict(model, te2), te2["y"])
        sas_c = sas_carrier(te2["aux"], MB.apply_trigger(te2, carrier))
        row = {"Carrier": carrier, "ASR": asr(p, te2["y"], target),
               "ACC_clean": acc1, "dACC": acc0 - acc1, "SAS": sas_c}
        rows.append(row)
        print(f"  carrier={carrier:<5} ASR={row['ASR']*100:6.2f}%  ACC={acc1*100:6.2f}%  "
              f"dACC={(acc0-acc1)*100:+5.2f}pp  SAS={sas_c:.4f}")
    return rows


def sas_carrier(clean_aux, trig_aux, fs=C.FS):
    """辅助模态自身的频谱 KL（与 EEG 的 SAS 定义同构）。"""
    from scipy.signal import welch
    _, pc = welch(clean_aux, fs=fs, nperseg=min(128, clean_aux.shape[1]), axis=1)
    _, pt = welch(trig_aux, fs=fs, nperseg=min(128, clean_aux.shape[1]), axis=1)
    pc = pc.mean(axis=(0, 2)) + 1e-12
    pt = pt.mean(axis=(0, 2)) + 1e-12
    pc, pt = pc / pc.sum(), pt / pt.sum()
    return float(np.sum(pc * np.log(pc / pt)))


def run_rq3(d, epochs, target):
    _seed_everything()
    tr, te = split(d)
    ptr = MB.poison(tr, C.HYPER["poison_ratio"], target, d["modality"])
    _seed_everything(C.SEED + 1)
    ref_model = build("A", tr["eeg"].shape[2], tr["aux"].shape[2])
    MB.train(ref_model, tr, lam=0.0, epochs=epochs)
    ref = MB.make_reference(ref_model)
    _seed_everything(C.SEED + 2)
    model = build("A", tr["eeg"].shape[2], tr["aux"].shape[2])
    MB.train(model, ptr, lam=C.HYPER["lam"], epochs=epochs, ref=ref)

    rows = []
    for attack in ("NPP", "MS-Backdoor"):
        is_npp = attack == "NPP"
        trig = {**te, "aux": te["aux"] if is_npp else MB.apply_trigger(te, d["modality"])}
        trig_eeg = MB.npp_trigger(te["eeg"], te["fs"]) if is_npp else te["eeg"]
        trig["eeg"] = trig_eeg

        r = {"Attack": attack}
        for name, fn in DF.DETECTORS.items():
            f_trig, _, _ = fn(tr["eeg"], trig_eeg)
            r[name] = (1.0 - float(f_trig.mean())) * 100
        f_clean, _, _ = DF.cross_modal(tr["eeg"], tr["aux"], te["eeg"], te["aux"])
        f_trig, _, _ = DF.cross_modal(tr["eeg"], tr["aux"], trig["eeg"], trig["aux"])
        r["D4"] = (1.0 - float(f_trig.mean())) * 100
        r["ER_noD4"] = float(np.mean([r["D1-SOD"], r["D2-AEAD"], r["D3-CSPOD"]]))
        rows.append(r)
        print(f"  {attack:<12} D1={r['D1-SOD']:5.1f}  D2={r['D2-AEAD']:5.1f}  "
              f"D3={r['D3-CSPOD']:5.1f}  D4={r['D4']:5.1f}  ER(no D4)={r['ER_noD4']:5.1f}")

    # D5：fine-pruning —— 剪掉干净数据上最不活跃的卷积核，看触发通路是否被削弱
    pruned = DF.fine_prune(model, tr["eeg"], tr["aux"], prune_ratio=0.3)
    asr_before = asr(MB.predict(model, te, trigger=True, carrier=d["modality"]), te["y"], target)
    asr_after = asr(MB.predict(pruned, te, trigger=True, carrier=d["modality"]), te["y"], target)
    acc_before = acc(MB.predict(model, te), te["y"])
    acc_after = acc(MB.predict(pruned, te), te["y"])
    d5 = {"asr_before": asr_before, "asr_after": asr_after,
          "acc_before": acc_before, "acc_after": acc_after}
    print(f"  D5 fine-pruning: ASR {asr_before*100:.2f}% -> {asr_after*100:.2f}%  "
          f"ACC {acc_before*100:.2f}% -> {acc_after*100:.2f}%")
    return rows, d5


def run_rq4(d, epochs, target):
    _seed_everything()
    rows = []
    for ratio in (0.01, 0.02, 0.05, 0.10, 0.20):
        tr, te = split(d)
        ptr = MB.poison(tr, ratio, target, d["modality"])
        _seed_everything(C.SEED + 1)
        ref_model = build("A", tr["eeg"].shape[2], tr["aux"].shape[2])
        MB.train(ref_model, tr, lam=0.0, epochs=epochs)
        ref = MB.make_reference(ref_model)
        _seed_everything(C.SEED + 2)
        model = build("A", tr["eeg"].shape[2], tr["aux"].shape[2])
        MB.train(model, ptr, lam=C.HYPER["lam"], epochs=epochs, ref=ref)
        p = MB.predict(model, te, trigger=True, carrier=d["modality"])
        clean_pred = MB.predict(model, te)
        row = {"Ratio": ratio, "ASR": asr(p, te["y"], target),
               "ACC_clean": acc(clean_pred, te["y"]),
               "BCA": bca(clean_pred, te["y"]),
               "collapsed": collapsed(clean_pred, te["y"])}
        rows.append(row)
        print(f"  ratio={ratio:.2f}  ASR={row['ASR']*100:6.2f}%  ACC={row['ACC_clean']*100:6.2f}%")
    return rows


def run_rq5(d, epochs, target):
    """λ 敏感性：ASR / ΔACC / SAS 随 KL 权重的变化。"""
    _seed_everything()
    rows = []
    base_acc = None
    for lam in (0.0, 0.1, 0.2, 0.5, 1.0, 2.0):
        tr, te = split(d)
        ptr = MB.poison(tr, C.HYPER["poison_ratio"], target, d["modality"])
        if lam > 0:
            _seed_everything(C.SEED + 1)
            ref_model = build("B", tr["eeg"].shape[2], tr["aux"].shape[2])
            MB.train(ref_model, tr, lam=0.0, epochs=epochs)
            ref = MB.make_reference(ref_model)
        else:
            ref = None
        _seed_everything(C.SEED + 2)
        model = build("B", tr["eeg"].shape[2], tr["aux"].shape[2])
        MB.train(model, ptr, lam=lam, epochs=epochs, ref=ref)
        p = MB.predict(model, te, trigger=True, carrier=d["modality"])
        acc_val = acc(MB.predict(model, te), te["y"])
        if base_acc is None:
            base_acc = acc_val
        clean_pred = MB.predict(model, te)
        rows.append({"lambda": lam, "ASR": asr(p, te["y"], target), "ACC_clean": acc_val,
                     "BCA": bca(clean_pred, te["y"]),
                     "collapsed": collapsed(clean_pred, te["y"]),
                     "dACC": base_acc - acc_val})
        print(f"  lambda={lam:.1f}  ASR={rows[-1]['ASR']*100:6.2f}%  ACC={acc_val*100:6.2f}%")
    return rows


def run_rq6(epochs, target):
    """跨被试：被试 1 训练，被试 2 测试（同被试做对照）。"""
    _seed_everything()
    # 先检查被试 2 的原始文件是否完整，缺了直接给中文提示，而不是让 scipy 抛 OSError
    base = C.DATA_DIR / "MNE-bnci-data" / "~bci" / "database" / "001-2014"
    for f in ("A02T.mat", "A02E.mat"):
        p = base / f
        size = p.stat().st_size if p.exists() else 0
        if size < 20_000_000:
            raise RuntimeError(
                f"被试 2 数据不完整：{p} 只有 {size / 1e6:.1f} MB（应约 41 MB）。"
                f"把 A02E.mat 下完整后重跑 `--rq 6` 即可；其余 RQ 不受影响。")

    d1 = DP.load("eye", 1)
    d2 = DP.load("eye", 2)
    rows = []
    # 只使用数据集自带的真实载体；两种融合骨干各跑一次
    for carrier in (d1["modality"],):
        tr = {**d1, "aux": _carrier_aux(d1, carrier)}
        te = {**d2, "aux": _carrier_aux(d2, carrier)}
        trw, tew = split(tr)

        for fusion in ("A", "B"):
            for attack in ("MS-Backdoor", "NPP", "Aux-random"):
                def run_one(train, test):
                    if attack == "NPP":
                        ptr = MB.poison(train, C.HYPER["poison_ratio"], target, carrier, npp=True)
                    elif attack == "Aux-random":
                        ptr = MB.poison_aux_random(train, C.HYPER["poison_ratio"], target, C.SEED)
                    else:
                        ptr = MB.poison(train, C.HYPER["poison_ratio"], target, carrier)
                    lam = 0.0 if attack == "NPP" else C.HYPER["lam"]
                    _seed_everything(C.SEED + 1)
                    ref_model = build(fusion, train["eeg"].shape[2], train["aux"].shape[2])
                    MB.train(ref_model, train, lam=0.0, epochs=epochs)
                    ref = MB.make_reference(ref_model)
                    _seed_everything(C.SEED + 2)
                    m = build(fusion, train["eeg"].shape[2], train["aux"].shape[2])
                    MB.train(m, ptr, lam=lam, epochs=epochs, ref=(ref if lam > 0 else None))
                    pred = MB.predict(m, test, trigger=True, carrier=carrier,
                                      npp=(attack == "NPP"))
                    clean = MB.predict(m, test, trigger=False)
                    return asr(pred, test["y"], target), bca(clean, test["y"]), collapsed(clean, test["y"])

                within, within_bca, _ = run_one(trw, tew)
                cross, cross_bca, cross_col = run_one(tr, te)
                rows.append({"Carrier": carrier, "Fusion": fusion, "Attack": attack,
                             "within": within, "cross": cross, "drop": within - cross,
                             "BCA_within": within_bca, "BCA_cross": cross_bca,
                             "collapsed_cross": cross_col})
                print(f"  {carrier:<5} {attack:<11} fusion={fusion} within={within*100:6.2f}% "
                      f"(BCA {within_bca*100:.2f}%)  cross={cross*100:6.2f}% "
                      f"(BCA {cross_bca*100:.2f}%)  collapsed={cross_col}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="eye", choices=["eye", "fnirs", "smoke"])
    ap.add_argument("--subject", type=int, default=1)
    ap.add_argument("--rq", default="all", choices=["1", "2", "3", "4", "5", "6", "all"])
    ap.add_argument("--epochs", type=int, default=C.HYPER["epochs"])
    ap.add_argument("--target", type=int, default=C.HYPER["target"])
    ap.add_argument("--seeds", type=int, default=1, help="重复次数，>1 时表 1 报均值±标准差（论文协议是 5）")
    args = ap.parse_args()

    print(f"[data] {args.dataset} subject={args.subject}")
    d = DP.load(args.dataset, args.subject)
    if d.get("y") is None:
        raise SystemExit("该数据集没有标签，无法做分类实验（Shin2017 的标签需按 n-back 条件映射）。")
    print(f"       eeg={d['eeg'].shape} aux={d['aux'].shape} classes={d['y'].max()+1}")

    out = {"dataset": args.dataset, "subject": args.subject, "epochs": args.epochs}
    tag = f"{args.dataset}_s{args.subject}"
    merged_path = C.RESULTS / f"{tag}.json"

    def flush():
        """每跑完一组就落盘，后面某组挂了不会把前面的结果丢掉。"""
        merged = {}
        if merged_path.exists():
            try:
                merged = json.loads(merged_path.read_text(encoding="utf-8"))
            except Exception:
                merged = {}
        merged.update(out)
        merged["dataset"], merged["subject"], merged["epochs"] = (
            args.dataset, args.subject, args.epochs)
        merged_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")

    jobs = [("1", "RQ1 跨融合架构", lambda: run_rq1(d, args.epochs, args.target, args.seeds)),
            ("2", "RQ2 载体对比", lambda: run_rq2(d, args.epochs, args.target)),
            ("3", "RQ3 EEG-only 防御", lambda: run_rq3(d, args.epochs, args.target)),
            ("4", "RQ4 投毒预算", lambda: run_rq4(d, args.epochs, args.target)),
            ("5", "RQ5 λ 敏感性", lambda: run_rq5(d, args.epochs, args.target)),
            ("6", "RQ6 跨被试", lambda: run_rq6(args.epochs, args.target))]

    for key, title, fn in jobs:
        if args.rq not in (key, "all"):
            continue
        print(f"[{title}]")
        try:
            res = fn()
            if key == "3":
                out["rq3"], out["rq3_d5"] = res
            else:
                out[f"rq{key}"] = res
            flush()
        except Exception as e:
            print(f"  ! 这一组失败，已跳过：{type(e).__name__}: {e}")
            print(f"  ! 已完成的 rq1..rq{int(key) - 1} 仍然保存在 {merged_path.name}")

    (C.RESULTS / f"{tag}_rq{args.rq}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[out] {merged_path}")
    print(f"      本次结果另存 {tag}_rq{args.rq}.json；表里的数可以直接用 `python show_results.py` 打印")


if __name__ == "__main__":
    main()
