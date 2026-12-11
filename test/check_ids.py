# -*- coding: utf-8 -*-
"""复现「同名 Markdown 文件跨目录 ID 冲突 → 数据被静默销毁」（只读，用临时目录）

用法（项目根目录）：
    portable_python\\python.exe test\\check_ids.py

本机实测结论：
    两个不同目录下的「笔记.md」生成完全相同的 ID 列表
        ['笔记.md::1', '笔记.md::2', '笔记.md::3']
    先入库 A、再入库 B 后集合计数不变（3 -> 3，完全没有增长），
    存活的只有 A 的内容，**B 的 3 个块全部消失**，全过程没有任何报错。

    ⚠️ 实际后果比"覆盖"更糟：因为 ID 相同，重新入库一篇已编辑过的笔记时，
       旧块会原地保留、新内容进不去 —— 表现为"笔记明明是新的，答案却是旧的"。

根因：vector_pipeline.add_chunks() 中
        cid_full = "{}::{}".format(doc_name, cid)
        而 doc_name = os.path.basename(md_path)   ← 丢失了目录信息

本脚本不加载任何模型（用确定性哈希向量替代），因此几秒即可跑完。
所有落盘操作都在系统临时目录内，绝不触碰项目的 chroma_db 与 vault。
"""

import os
import sys
import shutil
import tempfile
import hashlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

work = os.path.join(tempfile.gettempdir(), "_rag_check_ids")
shutil.rmtree(work, ignore_errors=True)
os.makedirs(os.path.join(work, "A"))
os.makedirs(os.path.join(work, "B"))

longpad = "补充内容" * 20
body = """## 第一章 绪论

这是{tag}版本的正文内容，用于测试同名文件的 chunk id 冲突。{pad}

### 1.1 小节

小节内容{tag}，包含一些公式 $E=mc^2$ 与文字说明，长度需要超过最短阈值八十个字符。{pad}

## 第二章 结论

结论内容{tag}，同样需要足够长以避免被 min_len 过滤掉。{pad}
"""
for tag, sub in (("版本甲AAAA", "A"), ("版本乙BBBB", "B")):
    with open(os.path.join(work, sub, "笔记.md"), "w", encoding="utf-8") as f:
        f.write(body.format(tag=tag, pad=longpad))

from main import prepare_chunks
from config import Config
from vector_pipeline import VectorStore

chunks_a = prepare_chunks(os.path.join(work, "A", "笔记.md"), "langchain_md")
chunks_b = prepare_chunks(os.path.join(work, "B", "笔记.md"), "langchain_md")


def ids_of(chunks):
    return ["{}::{}".format(c["meta"]["doc_name"], c["meta"]["chunk_id"]) for c in chunks]


ia, ib = ids_of(chunks_a), ids_of(chunks_b)
print("\n--- 生成的 ID ---")
print("文件 A:", ia)
print("文件 B:", ib)
overlap = sorted(set(ia) & set(ib))
print("重叠 ID:", overlap)
print("A 内容指纹:", chunks_a[0]["text"][:20] if chunks_a else None)
print("B 内容指纹:", chunks_b[0]["text"][:20] if chunks_b else None)


class TmpCfg:
    """指向临时目录，避免任何对项目数据的写入。"""
    CHROMA_DIR = os.path.join(work, "db")
    COLLECTION_NAME = "check_ids"
    DEVICE_PREFERENCE = "cpu"
    BATCH_SIZE = 4
    MAX_LENGTH = 1024
    EMBED_MODEL_PATH = os.path.join(ROOT, "models", "bge-m3")
    RERANK_MODEL_PATH = os.path.join(ROOT, "models", "bge-reranker-v2-m3")


class FakeStore(VectorStore):
    """用确定性哈希向量替代真实嵌入 → 不加载模型，几秒跑完。"""

    def init_models(self, load_reranker=True):
        return self

    def add_chunks(self, chunks, batch_size=None, progress=None):
        if self.collection is None:
            self.init_store()
        ids, docs, metas, embs = [], [], [], []
        for c in chunks:
            meta = c["meta"]
            cid = "{}::{}".format(meta["doc_name"], meta["chunk_id"])
            h = hashlib.sha256(c["text"].encode("utf-8")).digest()
            vec = [((b - 128) / 128.0) for b in h] * 32
            ids.append(cid)
            docs.append(c["text"])
            metas.append({k: v for k, v in meta.items()
                          if isinstance(v, (str, int, float, bool))})
            embs.append(vec[:1024])
        self.collection.add(ids=ids, documents=docs, metadatas=metas, embeddings=embs)
        if progress:
            progress(len(chunks), len(chunks))
        return len(chunks)


st = FakeStore(TmpCfg(), log=lambda *a: None)
st.add_chunks(chunks_a)
n_a = st.collection.count()
st.add_chunks(chunks_b)
n_b = st.collection.count()

print("\n--- 入库结果 ---")
print("入库 A 后计数:", n_a)
print("入库 B 后计数:", n_b)

got = st.collection.get(include=["documents"])
surv_a = sum(1 for d in got["documents"] if "版本甲AAAA" in d)
surv_b = sum(1 for d in got["documents"] if "版本乙BBBB" in d)
print("存活的「甲」块:", surv_a, " 存活的「乙」块:", surv_b)
print("计数变化:", "{} -> {}（完全没有增长）".format(n_a, n_b))

# 判定：ID 冲突导致后入库文档的内容被静默丢弃（先入库的旧内容残留）
lost_doc = "乙(B)" if surv_b == 0 and surv_a > 0 else (
           "甲(A)" if surv_a == 0 and surv_b > 0 else None)
if lost_doc:
    print("\n结论: ★BUG 确认★ 文件 {} 的 {} 个块全部消失，且没有任何报错。".format(
        lost_doc, n_a))
    print("      两个不同目录下的同名 .md 生成了完全相同的 ID：{}".format(overlap))
    print("      实际后果：重新入库一篇已编辑过的笔记时，旧块原地保留、新内容进不去，")
    print("                表现为『笔记明明是新的，答案却是旧的』。")
else:
    print("\n结论: 未观察到销毁（两个文档的块都存活）")

# 释放 Chroma 的 sqlite 句柄后再清理（Windows 上文件被占用会导致删不掉）
try:
    if getattr(st, "client", None) is not None and hasattr(st.client, "clear_system_cache"):
        st.client.clear_system_cache()
except Exception:
    pass
del st, got
import gc
gc.collect()
for _ in range(3):
    try:
        shutil.rmtree(work)
        break
    except Exception:
        import time
        time.sleep(0.5)
print("(临时目录已清理:", not os.path.isdir(work), ")")
