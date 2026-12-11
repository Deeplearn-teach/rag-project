# -*- coding: utf-8 -*-
"""单配置编码基准测试（只读，不写任何项目数据）

在本机实测 BGE-M3 的编码吞吐，用于回答"batch_size / max_length / 线程数
到底哪个参数重要"。

用法（在项目根目录执行）：
    portable_python\\python.exe test\\bench_encode.py <batch_size> <max_length> <threads> <chars> [dtype]

示例：
    portable_python\\python.exe test\\bench_encode.py 4  1024 16 700
    portable_python\\python.exe test\\bench_encode.py 16 1024 16 700
    portable_python\\python.exe test\\bench_encode.py 16 1024 16 700 bfloat16

输出一行 JSON，便于批量扫描（见 bench_sweep.ps1）。

⚠️ 关键结论（本机 32 核 CPU / CPU 版 torch 实测）：
   - batch_size 越大并不越快：bs=4 始终比 bs=16 快 1.3~1.5 倍。
   - 真正的瓶颈是序列长度：142 token → 6.48 块/秒，1024 token → 0.78 块/秒。
   - 因此 config.py 里"BATCH_SIZE=4 适配 8G 显存"的注释方向是反的
     （CPU 上该用小批量，GPU 上才该用 16~32）。
"""

import os
import sys
import time
import json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

if len(sys.argv) < 5:
    print(__doc__)
    sys.exit(1)

bs = int(sys.argv[1])
ml = int(sys.argv[2])
threads = int(sys.argv[3])
chars = int(sys.argv[4])
dtype = sys.argv[5] if len(sys.argv) > 5 else "float32"

import torch

torch.set_num_threads(threads)

from FlagEmbedding import BGEM3FlagModel

t0 = time.time()
m = BGEM3FlagModel(os.path.join(ROOT, "models", "bge-m3"), device="cpu", use_fp16=False)
load_s = time.time() - t0

if dtype == "bfloat16":
    m.model = m.model.to(torch.bfloat16)

base = (
    "材料力学中低碳钢拉伸试验分为弹性阶段、屈服阶段、强化阶段和颈缩阶段四个阶段。"
    "在弹性阶段应力与应变成正比，满足胡克定律 sigma = E * epsilon，其中 E 为弹性模量。"
    "屈服阶段出现明显的塑性变形，对应的应力称为屈服极限 sigma_s。"
    "强化阶段材料重新获得抵抗变形的能力，最高点对应强度极限 sigma_b。公式："
    "\\[ \\sigma = \\frac{F}{A_0}, \\quad \\varepsilon = \\frac{\\Delta L}{L_0} \\] "
)
texts = [("样本%04d " % i) + (base * (chars // len(base) + 2))[:chars] for i in range(32)]

# 记录真实 token 数，避免字符数造成误读
try:
    enc = m.tokenizer(texts, truncation=False, padding=False)
    lens = [len(x) for x in enc["input_ids"]]
    tokstats = {"min": min(lens), "max": max(lens), "mean": round(sum(lens) / len(lens), 1)}
except Exception as e:
    tokstats = {"error": repr(e)}

m.encode(texts[:1], batch_size=1, max_length=ml)  # 预热，排除图编译开销
t0 = time.time()
m.encode(texts, batch_size=bs, max_length=ml)
dt = time.time() - t0

print(json.dumps({
    "bs": bs, "max_length": ml, "threads": threads, "chars": chars, "dtype": dtype,
    "load_s": round(load_s, 2),
    "seconds_for_32": round(dt, 2),
    "chunks_per_s": round(32 / dt, 3),
    "token_stats": tokstats,
}, ensure_ascii=False))
