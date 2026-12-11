# -*- coding: utf-8 -*-
"""
vector_pipeline.py —— 向量管线层（四大核心模块之一，CPU/GPU 自动适配）

功能：
  - 本地加载 BGE-M3、BGE-Reranker（完全离线，无任何联网下载）
  - 自动检测 CUDA：有 N 卡 -> GPU 高速；无 N 卡 -> CPU 兜底（功能一致，仅慢）
  - 批量向量化入库（ChromaDB 本地持久化）
  - 向量召回 + BGE 精细重排
  - 返回带分数、带 meta、带图片路径的结构化结果

设计要点：
  - 向量化文本 = meta 中的 text（图片标签已在切分阶段清除，无噪声）
  - ChromaDB 使用内置默认嵌入（不会联网），真实向量由 BGE-M3 计算后写入
"""

import os
import re
import hashlib

# 屏蔽 ChromaDB 匿名遥测（保证完全离线、不联网）
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY_IMPL", "chromadb.telemetry.product.posthog.Posthog")

BGE_M3_QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


# ======================================================================
# 设备自动适配
# ======================================================================
def auto_device(prefer: str = "auto", log=print):
    """返回 'cuda' 或 'cpu'。无 torch / 无 GPU 时安全回落到 cpu。"""
    if prefer not in ("auto", "cuda", "cpu"):
        prefer = "auto"
    try:
        import torch

        if prefer == "cuda" or (prefer == "auto" and torch.cuda.is_available()):
            if torch.cuda.is_available():
                try:
                    log("[device] 检测到 CUDA：{}，启用 GPU 加速".format(torch.cuda.get_device_name(0)))
                except Exception:
                    log("[device] 检测到 CUDA，启用 GPU 加速")
                return "cuda"
        if prefer == "cuda":
            log("[device] 指定 cuda 但当前不可用，自动回落到 CPU")
    except Exception as e:
        log("[device] 未检测到可用的 torch/CUDA（{}），使用 CPU".format(e))
    log("[device] 使用 CPU（功能一致，批量入库速度较慢）")
    return "cpu"


# ======================================================================
# FlagEmbedding 兼容导入
# ======================================================================
def _import_flagembedding():
    """兼容不同版本的 FlagEmbedding 导入。"""
    try:
        from FlagEmbedding import BGEM3FlagModel, FlagReranker

        return BGEM3FlagModel, FlagReranker
    except Exception:
        try:
            from FlagEmbedding import BGEM3FlagModel  # type: ignore

            try:
                from FlagEmbedding import FlagReranker  # type: ignore
            except Exception:
                from FlagEmbedding.reranker import FlagReranker  # type: ignore
            return BGEM3FlagModel, FlagReranker
        except Exception as e:
            raise ImportError(
                "未能导入 FlagEmbedding，请先运行 install_deps.bat 安装依赖。原始错误：" + str(e)
            )


# ======================================================================
# 向量库封装
# ======================================================================
class VectorStore:
    def __init__(self, config, log=print):
        self.cfg = config
        self.log = log
        self.client = None
        self.collection = None
        self.emb_model = None
        self.reranker = None
        self.device = None

    # ---------- 初始化 ----------
    def init_models(self, load_reranker=True):
        """加载本地离线模型（BGE-M3 + 可选 Reranker）。"""
        BGEM3FlagModel, FlagReranker = _import_flagembedding()
        self.device = auto_device(self.cfg.DEVICE_PREFERENCE, log=self.log)

        self.log("[model] 加载 BGE-M3：{}".format(self.cfg.EMBED_MODEL_PATH))
        self.emb_model = BGEM3FlagModel(
            self.cfg.EMBED_MODEL_PATH,
            device=self.device,
            use_fp16=(self.device == "cuda"),
        )

        if load_reranker:
            self.log("[model] 加载 BGE-Reranker：{}".format(self.cfg.RERANK_MODEL_PATH))
            self.reranker = FlagReranker(
                self.cfg.RERANK_MODEL_PATH,
                device=self.device,
                use_fp16=(self.device == "cuda"),
            )
        return self

    def init_store(self):
        """初始化 ChromaDB 本地持久化集合（强制默认嵌入，不联网）。"""
        import chromadb
        from chromadb.utils import embedding_functions

        os.makedirs(self.cfg.CHROMA_DIR, exist_ok=True)
        self.client = chromadb.PersistentClient(path=self.cfg.CHROMA_DIR)
        # 使用内置哈希嵌入；真实向量由 BGE-M3 计算后显式写入，绝不联网
        self.collection = self.client.get_or_create_collection(
            name=self.cfg.COLLECTION_NAME,
            embedding_function=embedding_functions.DefaultEmbeddingFunction(),
        )
        return self

    # ---------- 图片占位向量 ----------
    @staticmethod
    def _image_vector(seed_text, dim):
        """
        为 meta.image 生成确定性占位向量（永不参与检索）。
        dim 必须与 BGE-M3 dense 向量维度一致（1024），否则 ChromaDB 会报
        Inconsistent dimensions。
        """
        h = hashlib.sha256(seed_text.encode("utf-8")).digest()
        vals = [(b - 128) / 128.0 for b in h]
        reps = (dim // len(vals)) + 1
        return (vals * reps)[:dim]

    # ---------- 入库 ----------
    def add_chunks(self, chunks, batch_size=None, progress=None):
        """
        批量向量化并写入向量库。
        :param chunks: [{"text", "meta"}]，meta 可含 "images"
        :return: 实际写入条数
        """
        if not chunks:
            return 0
        if self.collection is None:
            self.init_store()
        if self.emb_model is None:
            self.init_models(load_reranker=False)

        bs = batch_size or self.cfg.BATCH_SIZE
        total = len(chunks)
        done = 0

        for start in range(0, total, bs):
            batch = chunks[start : start + bs]
            texts = [c["text"] for c in batch]
            out = self.emb_model.encode(
                texts, batch_size=bs, max_length=self.cfg.MAX_LENGTH
            )
            dense = out["dense_vecs"] if isinstance(out, dict) else out
            emb_dim = len(dense[0])
            if getattr(self, "_emb_dim", None) is None:
                self._emb_dim = emb_dim
                self.log("[store] 向量维度：{}".format(emb_dim))

            ids, documents, metadatas, embeddings = [], [], [], []
            for j, c in enumerate(batch):
                gi = start + j
                meta = c.get("meta", {}) or {}
                cid = str(meta.get("chunk_id", gi))
                doc_name = str(meta.get("doc_name", "unknown"))
                cid_full = "{}::{}".format(doc_name, cid)
                clean_meta = {
                    k: v
                    for k, v in meta.items()
                    if isinstance(v, (str, int, float, bool))
                }
                clean_meta["doc_name"] = doc_name
                clean_meta["chunk_id"] = cid
                ids.append(cid_full)
                documents.append(c["text"])
                metadatas.append(clean_meta)
                embeddings.append([float(x) for x in dense[j]])

                # 图片占位向量（只存不检索）
                # 兼容两种写法：meta["images"] 可能是列表，也可能是 "a|b|c" 字符串；
                # 且必须先拆成路径列表再遍历，绝不能直接遍历字符串（会按字符炸成几十上百条）。
                raw_imgs = meta.get("images", [])
                if isinstance(raw_imgs, str):
                    img_list = [s for s in raw_imgs.split("|") if s]
                else:
                    img_list = list(raw_imgs or [])
                for k, ipath in enumerate(img_list):
                    img_id = "{}::img{}".format(cid_full, k)
                    ids.append(img_id)
                    documents.append("[image] {}".format(os.path.basename(str(ipath))))
                    img_meta = dict(clean_meta)
                    img_meta["type"] = "image"
                    img_meta["image"] = str(ipath)
                    metadatas.append(img_meta)
                    embeddings.append(self._image_vector(img_id, emb_dim))

            self.collection.add(
                ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings
            )
            done += len(batch)
            if progress:
                progress(done, total)
        self.log("[store] 入库完成：{} 个 chunk".format(done))
        return done

    # ---------- 检索 ----------
    def search(self, query, retrieve_top_k=None, rerank_top_k=None):
        """
        向量召回 + BGE 重排。
        :return: 结构化结果列表
            [{"text","meta","images","retrieve_score","rerank_score"}, ...]
        """
        if self.collection is None:
            self.init_store()
        if self.emb_model is None:
            self.init_models(load_reranker=True)

        rk = retrieve_top_k or self.cfg.RETRIEVE_TOP_K
        kk = rerank_top_k or self.cfg.RERANK_TOP_K

        # query 加指令前缀（BGE 中文推荐做法）
        q_text = BGE_M3_QUERY_INSTRUCTION + query
        q_out = self.emb_model.encode(
            [q_text], batch_size=1, max_length=self.cfg.MAX_LENGTH
        )
        q_vec = q_out["dense_vecs"] if isinstance(q_out, dict) else q_out
        q_vec = [float(x) for x in q_vec[0]]

        res = self.collection.query(
            query_embeddings=[q_vec],
            n_results=max(rk, kk),
            include=["documents", "metadatas", "distances"],
        )
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        # 只保留文本 chunk（图片占位块 type=image 不参与）
        candidates = []
        for text, meta, dist in zip(docs, metas, dists):
            meta = meta or {}
            if meta.get("type") == "image":
                continue
            sim = 1.0 - float(dist)  # 余弦距离 -> 相似度
            images = []
            raw_img = meta.get("images")
            if isinstance(raw_img, str) and raw_img:
                images = [s for s in raw_img.split("|") if s]
            candidates.append(
                {
                    "text": text,
                    "meta": meta,
                    "images": images,
                    "retrieve_score": sim,
                }
            )

        if not candidates:
            return []

        # 精细重排
        if self.reranker is not None and len(candidates) > 1:
            pairs = [(query, c["text"]) for c in candidates]
            try:
                scores = self.reranker.compute_score(pairs, normalize=True)
            except TypeError:
                scores = self.reranker.compute_score(pairs)
            if not isinstance(scores, list):
                scores = [scores]
            for c, s in zip(candidates, scores):
                c["rerank_score"] = float(s)
            candidates.sort(key=lambda x: x.get("rerank_score", 0.0), reverse=True)
        else:
            for c in candidates:
                c["rerank_score"] = c["retrieve_score"]
            candidates.sort(key=lambda x: x["rerank_score"], reverse=True)

        return candidates[:kk]

    # ---------- 维护 ----------
    def count(self):
        try:
            if self.collection is None:
                self.init_store()
            return self.collection.count()
        except Exception:
            return 0

    def reset(self):
        """清空向量库（需用户确认后调用）。"""
        if self.client is None:
            self.init_store()
        try:
            self.client.delete_collection(self.cfg.COLLECTION_NAME)
        except Exception:
            pass
        return self.init_store()
