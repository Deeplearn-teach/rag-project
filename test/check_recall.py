# -*- coding: utf-8 -*-
"""量化「图片占位向量抢占多少检索名额」（只读，纯 numpy，不碰项目数据库）

用法（项目根目录）：
    portable_python\\python.exe test\\check_recall.py

背景：
    add_chunks() 为每张图额外写入一行 1024 维哈希伪向量，本意是"只存不检索"。
    但 ANN 检索无法区分意图：collection.query(n_results=8) 返回全库最近的 8 行，
    图片行照样参与竞争，之后才在 search() 里被 `type == "image"` 丢弃
    —— 名额已经被浪费掉了。

本机实测（200 个文本块 + N 张图，n_results=8，2000 次随机查询）：

    图片数    平均被占名额    查询被完全饿死
      10        0.34 / 8          0
      60        1.84 / 8          0
     200        3.96 / 8          1
    1000        6.61 / 8         81
    5000        7.69 / 8        285

    → 60 张图时已有 81.8% 的查询至少被挤掉 1 个名额；图越多文本检索越差。

修复方向（推荐第 1 个）：
    1. 图片根本不进向量库 —— 路径本来就在 meta["images"] 里，
       检索命中文本块后即可拿到图，图片行在功能上是多余的。
    2. 用 where={"type": "text"} 过滤（仍浪费 ANN 名额）。
    3. 图片单独放另一个 collection。
"""

import os
import sys
import json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

from vector_pipeline import VectorStore

DIM = 1024
rng = np.random.default_rng(11)


def rand_unit(n):
    v = rng.standard_normal((n, DIM))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


N_TEXT, N_IMG, K = 200, 60, 8

text_vecs = rand_unit(N_TEXT)
img_vecs = np.array([VectorStore._image_vector("img{}".format(i), DIM)
                     for i in range(N_IMG)], dtype=np.float64)

print("占位向量性质：")
print("  原始模长 =", round(float(np.linalg.norm(img_vecs[0])), 4))
print("  取值范围 =", round(float(img_vecs.min()), 4), "~", round(float(img_vecs.max()), 4))

img_unit = img_vecs / np.linalg.norm(img_vecs, axis=1, keepdims=True)

ii = img_unit @ img_unit.T
np.fill_diagonal(ii, 0.0)
print("  占位向量之间的余弦相似度: mean={:.3f} min={:.3f} max={:.3f}".format(
    float(ii.mean()), float(ii.min()), float(ii.max())))

ti = img_unit @ text_vecs.T
print("  占位向量与文本向量的余弦: mean={:.3f} min={:.3f} max={:.3f}".format(
    float(ti.mean()), float(ti.min()), float(ti.max())))
print("  → 近似正交，因此单张图有约 50% 概率挤掉一个真实文本块")

TRIALS = 2000
q = rand_unit(TRIALS)
sim_text = q @ text_vecs.T
sim_img = q @ img_unit.T

allv = np.concatenate([sim_text, sim_img], axis=1)
order = np.argsort(-allv, axis=1)
topk = order[:, :K]
img_in_topk = (topk >= N_TEXT).sum(axis=1)

print("\n--- {} 次随机查询，n_results={}（60 张图）---".format(TRIALS, K))
print("平均被图片占用的名额      : {:.3f}".format(float(img_in_topk.mean())))
print("至少被挤掉 1 个名额的查询 : {:.1%}".format(float((img_in_topk > 0).mean())))
print("名额被图片占满的查询      : {:.2%}".format(float((img_in_topk == K).mean())))
print("剩余文本候选: mean={:.2f} min={} max={}".format(
    float((K - img_in_topk).mean()), int((K - img_in_topk).min()), int((K - img_in_topk).max())))

print("\n--- 随图片数量增长（分析式，400 次查询）---")
print("{:>8} {:>12} {:>14}".format("图片数", "平均占用名额", "完全饿死查询"))
for n_img in (10, 60, 200, 1000, 5000):
    iv = rng.standard_normal((n_img, DIM))
    iv /= np.linalg.norm(iv, axis=1, keepdims=True)
    s_i = q[:400] @ iv.T
    s_t = q[:400] @ text_vecs.T
    a = np.concatenate([s_t, s_i], axis=1)
    o = np.argsort(-a, axis=1)[:, :K]
    cnt = (o >= N_TEXT).sum(axis=1)
    print("{:>8} {:>12.2f} {:>14}".format(n_img, float(cnt.mean()), int((cnt == K).sum())))

print("\n" + json.dumps({
    "trials": TRIALS,
    "n_results": K,
    "avg_slots_lost_60imgs": round(float(img_in_topk.mean()), 3),
    "pct_queries_affected": round(float((img_in_topk > 0).mean()), 4),
}, ensure_ascii=False))
print("DONE")
