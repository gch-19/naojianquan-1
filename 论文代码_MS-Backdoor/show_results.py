# -*- coding: utf-8 -*-
"""把 results/*.json 里的数字打印成表格，省得自己翻 JSON。

    python show_results.py                 # 默认看 eye_s1
    python show_results.py eye_s2
"""
from __future__ import annotations

import json
import sys

import config as C


def table(title, headers, rows, fmt="{}"):
    print(f"\n{title}")
    print("-" * 72)
    print(" | ".join(headers))
    print("-" * 72)
    for r in rows:
        print(" | ".join(fmt.format(x) if isinstance(x, float) else str(x) for x in r))


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "eye_s1"
    path = C.RESULTS / f"{tag}.json"
    if not path.exists():
        print(f"找不到 {path}")
        print("先跑一次，例如： python run_all.py --dataset smoke --rq all --epochs 5")
        return
    d = json.loads(path.read_text(encoding="utf-8"))
    print(f"数据: {d.get('dataset')}  被试: {d.get('subject')}  epochs: {d.get('epochs')}")
    print(f"已完成的实验: {[k for k in ('rq1','rq2','rq3','rq4','rq5','rq6') if k in d]}")

    if "rq1" in d:
        table("RQ1 跨融合架构",
              ["Attack", "Fusion", "ASR%", "ACC%", "SAS"],
              [[r["Attack"], r["Fusion"], round(r["ASR"] * 100, 2),
                round(r["ACC_clean"] * 100, 2), round(r["SAS"], 3)] for r in d["rq1"]])
    if "rq2" in d:
        table("RQ2 载体对比",
              ["Carrier", "ASR%", "ACC%", "dACC(pp)", "SAS"],
              [[r["Carrier"], round(r["ASR"] * 100, 2), round(r["ACC_clean"] * 100, 2),
                round(r.get("dACC", 0) * 100, 2), round(r.get("SAS", 0), 4)] for r in d["rq2"]])
    if "rq3" in d:
        table("RQ3 防御逃逸率",
              ["Attack", "D1", "D2", "D3", "D4", "ER(no D4)"],
              [[r["Attack"], round(r["D1-SOD"], 1), round(r["D2-AEAD"], 1),
                round(r["D3-CSPOD"], 1), round(r["D4"], 1), round(r["ER_noD4"], 1)] for r in d["rq3"]])
    if "rq4" in d:
        table("RQ4 投毒比例",
              ["Ratio", "ASR%", "ACC%"],
              [[r["Ratio"], round(r["ASR"] * 100, 2), round(r["ACC_clean"] * 100, 2)] for r in d["rq4"]])
    if "rq5" in d:
        table("RQ5 lambda",
              ["lambda", "ASR%", "ACC%"],
              [[r["lambda"], round(r["ASR"] * 100, 2), round(r["ACC_clean"] * 100, 2)] for r in d["rq5"]])
    if "rq6" in d:
        table("RQ6 跨被试",
              ["Carrier", "within%", "cross%", "drop(pp)"],
              [[r["Carrier"], round(r["within"] * 100, 2), round(r["cross"] * 100, 2),
                round(r["drop"] * 100, 2)] for r in d["rq6"]])


if __name__ == "__main__":
    main()
