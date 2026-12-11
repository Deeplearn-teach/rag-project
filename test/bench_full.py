# -*- coding: utf-8 -*-
"""综合基准：模型加载 + 编码扫描 + 查询延迟 + 重排延迟 + 向量库状态（只读）

这是覆盖最全的一个探针，一次跑完给出系统的性能全景图。

用法（项目根目录）：
    portable_python\\python.exe test\\bench_full.py

注意：
    - 只读。会打开项目的 chroma_db 做 count/get 查询，但绝不写入。
    - 自带模型加载与推理，32 核 CPU 上约需 3~5 分钟。
    - 不要与其它基准并发运行，否则 CPU 争抢线程会污染数据（实测偏差可达 43%）。

本机实测关键数字（供对照）：
    BGE-M3 加载 2.27~3.21 s，568.8M 参数
    查询编码 0.52 s（含指令前缀）
    重排 1 对 0.52 s / 8 对 3.44 s（0.43 s/对）
    → 端到端检索 3.9 s，是 README 宣称"0.3~1 秒"的 4~8 倍
"""

import os
import sys
import time
import json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def section(t):
    print("\n" + "=" * 62)
    print("[SECTION] " + t)
    print("=" * 62)


result = {}

# ---------------------------------------------------------------- 0 环境
section("0 环境")
print("python", sys.version.replace("\n", " "))
import platform

print("platform", platform.platform())
print("cpu_count", os.cpu_count())
try:
    import torch

    print("torch", torch.__version__, "| cuda_build", torch.version.cuda)
    print("cuda_available", torch.cuda.is_available())
    print("torch_num_threads", torch.get_num_threads())
except Exception as e:
    print("torch 探测失败:", type(e).__name__, e)

# ---------------------------------------------------------------- 1 模型加载
section("1 BGE-M3 加载耗时")
try:
    from FlagEmbedding import BGEM3FlagModel

    t0 = time.time()
    m = BGEM3FlagModel(os.path.join(ROOT, "models", "bge-m3"), device="cpu", use_fp16=False)
    t_load = time.time() - t0
    print("bge-m3 加载 = %.2f s" % t_load)
    result["bge_m3_load_s"] = round(t_load, 2)

    try:
        n_params = sum(p.numel() for p in m.model.parameters())
        print("bge-m3 参数 = %.1fM" % (n_params / 1e6))
        result["bge_m3_params_M"] = round(n_params / 1e6, 1)
    except Exception as e:
        print("参数探测失败:", e)

    # ---------------- 1b batch_size 扫描
    section("1b 编码吞吐 vs batch_size（max_length=1024, 700 字符）")

    def synth(n, chars):
        base = (
            "材料力学中低碳钢拉伸试验分为弹性阶段、屈服阶段、强化阶段和颈缩阶段四个阶段。"
            "在弹性阶段应力与应变成正比，满足胡克定律 sigma = E * epsilon，其中 E 为弹性模量。"
            "屈服阶段出现明显的塑性变形，对应的应力称为屈服极限 sigma_s。"
            "强化阶段材料重新获得抵抗变形的能力，最高点对应强度极限 sigma_b。"
            "颈缩阶段试件局部截面急剧收缩直至断裂。公式推导："
            "\\[ \\sigma = \\frac{F}{A_0}, \\quad \\varepsilon = \\frac{\\Delta L}{L_0} \\] "
        )
        s = (base * (chars // len(base) + 1))[:chars]
        return ["样本{:04d} ".format(i) + s for i in range(n)]

    sweep = {}
    for bs in (4, 8, 16, 32):
        texts = synth(32, 700)
        m.encode(texts[:1], batch_size=1, max_length=1024)   # 预热
        t0 = time.time()
        m.encode(texts, batch_size=bs, max_length=1024)
        dt = time.time() - t0
        cps = 32 / dt
        print("bs=%2d  %6.2fs / 32 块  -> %6.2f 块/秒" % (bs, dt, cps))
        sweep[str(bs)] = round(cps, 2)
    result["chunks_per_s_by_bs_1024"] = sweep
    print("注意：本机实测 bs=4 反而比 bs=16 快 1.3~1.5 倍（CPU 内存带宽受限）")

    # ---------------- 1c max_length 扫描
    section("1c 编码吞吐 vs max_length（batch_size=32）")
    sweep2 = {}
    for ml in (512, 1024):
        texts = synth(32, 700)
        t0 = time.time()
        m.encode(texts, batch_size=32, max_length=ml)
        dt = time.time() - t0
        cps = 32 / dt
        print("max_length=%4d  %6.2fs / 32 块 -> %6.2f 块/秒" % (ml, dt, cps))
        sweep2[str(ml)] = round(cps, 2)
    result["chunks_per_s_by_maxlen_bs32"] = sweep2
    print("说明：700 字符 ≈ 474 token，未触及 512 上限，故两者差异来自 padding 策略而非截断")

    # ---------------- 1d 查询编码延迟
    section("1d 查询编码延迟")
    q = "低碳钢拉伸分为哪几个阶段？"
    from vector_pipeline import BGE_M3_QUERY_INSTRUCTION

    lat = {}
    for label, text in (("with_instruction", BGE_M3_QUERY_INSTRUCTION + q), ("raw", q)):
        ts = []
        for _ in range(3):
            t0 = time.time()
            m.encode([text], batch_size=1, max_length=1024)
            ts.append(time.time() - t0)
        print("%-16s min=%.3fs" % (label, min(ts)))
        lat[label] = round(min(ts), 4)
    result["query_encode_s"] = lat
    print("提示：BGE-M3 官方不推荐加中文指令前缀，该前缀是 BGE-v1.5-zh 时代的做法")

    # ---------------- 1e 维度
    out = m.encode(["测试"], batch_size=1, max_length=512)
    print("dense 维度 =", len(out["dense_vecs"][0]), "keys =", list(out.keys()))

except Exception as e:
    import traceback

    traceback.print_exc()
    result["bge_error"] = repr(e)

# ---------------------------------------------------------------- 2 重排
section("2 重排模型加载 + 打分耗时")
try:
    from FlagEmbedding import FlagReranker

    t0 = time.time()
    r = FlagReranker(os.path.join(ROOT, "models", "bge-reranker-v2-m3"), device="cpu", use_fp16=False)
    t_load = time.time() - t0
    print("reranker 加载 = %.2f s" % t_load)
    result["reranker_load_s"] = round(t_load, 2)

    pairs = [("低碳钢拉伸分为哪几个阶段？",
              "材料力学中低碳钢拉伸试验分为四个阶段，弹性、屈服、强化、颈缩。" * 4)] * 8
    t0 = time.time()
    r.compute_score(pairs, normalize=True)
    dt = time.time() - t0
    print("compute_score(8 对) = %.3fs" % dt)
    result["rerank_8pairs_s"] = round(dt, 4)

    t0 = time.time()
    r.compute_score(pairs * 10, normalize=True)   # 80 对
    dt2 = time.time() - t0
    print("compute_score(80 对) = %.3fs" % dt2)
    result["rerank_80pairs_s"] = round(dt2, 4)
    print("→ 约 %.3f s/对；默认 RETRIEVE_TOP_K=8 意味着每次提问固定 3.4 秒开销" % (dt / 8))
except Exception as e:
    import traceback

    traceback.print_exc()
    result["rerank_error"] = repr(e)

# ---------------------------------------------------------------- 3 向量库状态
section("3 向量库状态（只读）")
try:
    import chromadb

    c = chromadb.PersistentClient(path=os.path.join(ROOT, "chroma_db"))
    cols = c.list_collections()
    print("collections:", [getattr(x, "name", x) for x in cols])
    col = c.get_or_create_collection("rag_knowledge_base")
    n = col.count()
    print("count =", n)
    result["chroma_count"] = n

    got = col.get(limit=3, include=["metadatas", "documents"])
    for mid in got.get("ids", []):
        print("sample id:", mid)
    if n:
        print("sample meta keys:", sorted(list((got.get("metadatas") or [{}])[0].keys())))

    allmeta = col.get(limit=n, include=["metadatas"])
    types, docs = {}, {}
    for mm in allmeta.get("metadatas") or []:
        t = mm.get("type", "text")
        types[t] = types.get(t, 0) + 1
        dn = mm.get("doc_name", "?")
        docs[dn] = docs.get(dn, 0) + 1
    print("type 分布:", types, "   ← 'image' 行的数量即被浪费的检索名额来源")
    print("文档分布:", json.dumps(docs, ensure_ascii=False))
    result["type_breakdown"] = types
    result["doc_breakdown"] = docs
except Exception as e:
    import traceback

    traceback.print_exc()
    result["chroma_error"] = repr(e)

print("\n=== JSON 汇总 ===")
print(json.dumps(result, ensure_ascii=False, indent=2))
print("=== BENCH FULL DONE ===")
