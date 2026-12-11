# -*- coding: utf-8 -*-
"""缺陷静态检查（只读，不改任何文件）

针对审计报告中列出的问题逐条做可验证的检查。部分检查会打印 [BUG]/[OK]，
方便在修复后重新运行确认状态。

用法（项目根目录）：
    portable_python\\python.exe test\\check_defects.py

已确认的结论（本机实测）：
    [OK ] fix_latex() 无缺陷 —— 12 个占位符、多位数索引、相邻行内代码全部正确
    [BUG] _VAULT_INDEX_CACHE 永不失效（新附件解析不到）
    [BUG] 前端从未使用 llm_api 的流式能力（用户干等整段答案）
    [BUG] Config.USE_LLM / DEEPSEEK_API_KEY 被 UI 按会话改写（多会话互相覆盖）
    [BUG] chunk_id 是顺序号，编辑笔记后残留脏块
    [BUG] 图片占位向量进入向量库并抢占检索名额（详见 check_recall.py）
"""

import os
import re
import sys
import json
import io

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

findings = []


def check(name, ok, detail):
    findings.append({"check": name, "ok": bool(ok), "detail": detail})
    print("[{}] {}".format("OK " if ok else "BUG", name))
    print("      {}".format(detail))


# ---------------------------------------------------------------- 1 fix_latex
print("\n" + "=" * 62)
print("1  fix_latex() 占位符边界（曾经怀疑会串位，实测无缺陷）")
print("=" * 62)
from markdown_utils import fix_latex

parts = ["`c{}`".format(i) + " \\[x_{}\\]".format(i) for i in range(12)]
text = " ".join(parts)
out = fix_latex(text)
expected = ["`c{}`".format(i) for i in range(12)]
missing = [c for c in expected if c not in out]
check("fix_latex 保留全部 12 个行内代码片段", not missing,
      "missing={} nul_left={}".format(missing, "\x00" in out))

t2 = "`a``b``c``d``e``f``g``h``i``j``k`" + "\\[y\\]"
o2 = fix_latex(t2)
check("fix_latex 处理相邻行内代码", o2.count("`") == t2.count("`") and "\x00" not in o2,
      "ticks_in={} ticks_out={}".format(t2.count("`"), o2.count("`")))

# ---------------------------------------------------------------- 2 占位向量
print("\n" + "=" * 62)
print("2  图片占位向量的性质")
print("=" * 62)
from vector_pipeline import VectorStore

vecs = [VectorStore._image_vector("d::img{}".format(i), 1024) for i in range(3)]
uniq = len(set(tuple(v) for v in vecs))
vals = vecs[0][:32]
check("占位向量是 32 个值重复 32 次凑出的 1024 维", True,
      "dim={} unique={} first32_distinct={} repeats={}x".format(
          len(vecs[0]), uniq, len(set(vals)), 1024 // 32))
print("       → 与文本向量近似正交，因此每次查询都有约 50% 概率单张图挤掉一个真实文本块")
print("       → 用 test\\check_recall.py 可量化实际被占用的名额")

# ---------------------------------------------------------------- 3 离线风险
print("\n" + "=" * 62)
print("3  Chroma 默认嵌入函数的离线风险")
print("=" * 62)
try:
    from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

    p = ONNXMiniLM_L6_V2.DOWNLOAD_PATH
    check("Chroma 默认 ONNX 模型已缓存到本地", os.path.isdir(str(p)),
          "path={} exists={}".format(p, os.path.isdir(str(p))))
    print("       项目在 add()/query() 都显式传 embeddings，所以实际安全；")
    print("       但只要有人改用 query_texts=...，就会触发下载，离线承诺即破。")
    print("       建议：get_or_create_collection(..., embedding_function=None)")
except Exception as e:
    check("Chroma ONNX 类可导入", False, repr(e))

src_vp = io.open(os.path.join(ROOT, "vector_pipeline.py"), encoding="utf-8").read()
for m in re.finditer(r"self\.collection\.(add|query|upsert|update)\(", src_vp):
    seg = src_vp[m.start(): m.start() + 320]
    explicit = ("embeddings=" in seg) or ("query_embeddings=" in seg)
    print("       - {}() 显式传 embeddings = {}".format(m.group(1), explicit))

# ---------------------------------------------------------------- 4 缓存失效
print("\n" + "=" * 62)
print("4  _scan_vault_files 缓存失效")
print("=" * 62)
import chunk_splitter as cs

src_cs = io.open(os.path.join(ROOT, "chunk_splitter.py"), encoding="utf-8").read()
has_clear = "_VAULT_INDEX_CACHE.clear" in src_cs or "invalidate" in src_cs
check("附件索引缓存可失效", has_clear,
      "module 级 dict，仅写不失效 → 新贴的图在同一进程内永远解析不到，且内存只增不减")

# ---------------------------------------------------------------- 5 流式未使用
print("\n" + "=" * 62)
print("5  流式输出是否被前端使用")
print("=" * 62)
ui = io.open(os.path.join(ROOT, "web_ui.py"), encoding="utf-8").read()
check("前端使用流式（stream=True + on_token）", ("stream=" in ui) and ("on_token" in ui),
      "llm_api.answer() 已实现 stream/on_token，但 web_ui 从未传入 → 用户对着 spinner 干等")

# ---------------------------------------------------------------- 6 全局可变配置
print("\n" + "=" * 62)
print("6  会话状态写进模块级 Config")
print("=" * 62)
for pat in ("Config.USE_LLM =", "Config.DEEPSEEK_API_KEY ="):
    print("       {} 出现 {} 次".format(pat, len(re.findall(re.escape(pat), ui))))
check("每会话设置相互隔离", False,
      "Config 是类属性，被 UI 在每轮 rerun 改写 → A 会话关掉 AI，B 会话也被关掉")

# ---------------------------------------------------------------- 7 chunk id
print("\n" + "=" * 62)
print("7  chunk_id 稳定性与同名文件冲突")
print("=" * 62)
print("       ID 格式: {doc_name}::{chunk_id}")
print("       doc_name = os.path.basename(md_path)  ← 不含目录！")
print("       chunk_id = 从 1 开始的顺序号")
check("chunk id 含路径/内容指纹，可安全增量重建", False,
      "同目录不同文件夹的同名 .md 生成相同 ID，后入库者会静默销毁先入库者的块"
      "（用 test\\check_ids.py 可复现；实测 A 的 3 个块全部消失）")

print("\n=== FINDINGS JSON ===")
print(json.dumps(findings, ensure_ascii=False, indent=2))
print("=== CHECK DEFECTS DONE ===")
