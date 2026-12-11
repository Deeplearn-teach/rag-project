# -*- coding: utf-8 -*-
"""序列长度 → 吞吐曲线（只读）

这是全套基准里最重要的一个：证明编码吞吐由**序列长度**主导，而非 batch_size。

用法（项目根目录）：
    portable_python\\python.exe test\\bench_length.py

本机实测结果（32 核 CPU，16 线程，bs=4）：
    token 数      142    209    343    474    812   1024
    块/秒        6.48   3.94   2.41  1.34~  0.94   0.78
    token 数涨 7.2 倍 → 每块耗时涨 8.3 倍（注意力 O(L²) 的典型表现）

对项目的意义：
    - split_langchain_md(sub_chunk_size=2400) 允许块长到约 1600 token，
      按此曲线吞吐约 0.5 块/秒（每块约 2 秒），比中位块长（187 token）慢 6 倍以上。
    - 而 config.py 的 MAX_LENGTH=1024 又会把这类块静默截断（尾部内容不进向量）。
      → 切分参数与编码参数未对齐，既慢又丢内容。详见 docs/02_performance_report.md
"""

import os
import sys
import time
import json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch

torch.set_num_threads(16)

from FlagEmbedding import BGEM3FlagModel

m = BGEM3FlagModel(os.path.join(ROOT, "models", "bge-m3"), device="cpu", use_fp16=False)
tok = m.tokenizer

base = ("材料力学中低碳钢拉伸试验分为弹性阶段、屈服阶段、强化阶段和颈缩阶段四个阶段。"
        "应力与应变成正比，满足胡克定律 sigma = E * epsilon。屈服极限 sigma_s，强度极限 sigma_b。")

rows = []
for chars in (200, 300, 500, 800, 1200, 2000, 3000):
    texts = [("样本%04d " % i) + (base * (chars // 20 + 2))[:chars] for i in range(32)]
    tl = [len(x) for x in tok(texts, truncation=True, max_length=1024, padding=False)["input_ids"]]
    for bs in (4, 16):
        m.encode(texts[:1], batch_size=1, max_length=1024)   # 预热
        t0 = time.time()
        m.encode(texts, batch_size=bs, max_length=1024)
        dt = time.time() - t0
        rows.append({"chars": chars, "tokens": max(tl), "bs": bs,
                     "chunks_per_s": round(32 / dt, 2), "s_per_chunk": round(dt / 32, 3)})
        print(json.dumps(rows[-1]))

print("\n=== 汇总表 ===")
print("{:>6} {:>6} {:>8} {:>10} {:>10}".format("chars", "tokens", "bs", "块/秒", "秒/块"))
for r in rows:
    print("{:>6} {:>6} {:>8} {:>10.2f} {:>10.3f}".format(
        r["chars"], r["tokens"], r["bs"], r["chunks_per_s"], r["s_per_chunk"]))
print("DONE")
