# 论文代码：MS-Backdoor

这是论文 **“Backdoor Attacks on Multimodal BCI: Hiding Triggers in Auxiliary Modalities”**
对应的实验代码与结果文件。

## 文件与论文的对应关系

| 文件 | 对应论文内容 |
|---|---|
| `ms_backdoor.py` | 4.2 触发器（`badnets_trigger`、`global_trigger`）、4.3 KL 正则、投毒函数（`poison`、`poison_badnets`、`poison_global`、`poison_label`、`poison_aux_random`）与 `predict` |
| `models.py` | 4.1 两个融合骨干：Fusion-A（加权）与 Fusion-B（跨模态 self-attention） |
| `defenses.py` | 5.4 的 D1–D5：SOD、AE-AD、CSP-OD、cross-modal、fine-pruning |
| `data_prepare.py` | 5.1 数据管线：BCI IV 2a、合成 gaze、TU Berlin EEG–fNIRS |
| `config.py` | 路径、seed、训练超参（20 epoch、batch 32、lr 1e-3、λ=0.5、ρ=10%） |
| `run_all.py` | RQ1–RQ6 全部实验入口 |
| `results/*.json` | Table 2–8 与 Figure 3–5 的原始数值 |
| `数据与代码溯源.md` | 表 → JSON 字段的对照（如已有） |

## 复现命令

```bash
pip install -r requirements.txt

# Table 4 / RQ1：16 行，8 种方法 × 2 融合，seed 0
python run_all.py --dataset eye --rq 1 --epochs 20

# Table 5 / RQ2：载体
python run_all.py --dataset eye --rq 2 --epochs 20

# Figure 4 / RQ3：检测器
python run_all.py --dataset eye --rq 3 --epochs 20

# Figure 5 / RQ4：中毒预算
python run_all.py --dataset eye --rq 4 --epochs 20

# Table 6 / RQ5：跨被试
python run_all.py --dataset eye --rq 6 --epochs 20

# Table 7 / λ 消融
python run_all.py --dataset eye --rq 5 --epochs 20

# Table 8 / 5.8：五 seed
python run_all.py --dataset eye --rq 1 --epochs 20 --seeds 5
```

每次运行会写 `results/*.json`；`python show_results.py` 按论文顺序打印。

## 说明

- 表 4–7 是 seed 0 单跑；5.8 的五 seed 只复现 ASR/ACC，BCA 不单独列表；
- `run_all.py` 的 `run_rq1` 里对 ASR/ACC/BCA 做了跨 seed 聚合；
- 论文主表数字全部来自 `results/` 下的 JSON，没有手填；
- 不包含训练好的权重（ckpt），按上面的命令可复训。
