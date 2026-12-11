# -*- coding: utf-8 -*-
"""
chunk_splitter.py —— 多文档独立切分层（四大核心模块之一）

职责（严格解耦，不碰向量 / 模型 / 前端 / LLM）：
  1. 每种文档【独立写一套切分函数】 split_xxx(md_path) -> List[dict]
  2. 自动清洗图片 ![...](...) 文本噪声
  3. 图片路径存入 meta（不参与向量化）
  4. 输出统一标准结构：[{"text": 干净正文, "meta": {...}}]

规范（技术文档 3.1「图片处理黄金规范」）：
  - text：纯干净文本，只用于向量检索
  - meta：图片路径、题号、文档类型、chunk 编号 / 章节层级，不参与向量计算

新增一类文档流程（技术文档 2.1 / 7）：
  1. 写新 split_xxxx() 函数
  2. 在 SPLIT_FUNC_MAP 注册一行
  3. 前端、主函数、向量模块完全不用改
"""

import os
import re

# ======================================================================
# 公共工具：图片噪声清洗 + 图片路径提取
# ======================================================================
# Markdown 图片语法：![alt](path "title")
_IMG_RE = re.compile(r"!\[[^\]]*\]\(\s*([^)\s]+)(?:\s+[^)]*)?\)")
# Obsidian 嵌入语法：![[path]] 或 ![[path|size]] 或 ![[path|alt]]
_WIKI_RE = re.compile(r"!\[\[([^\]|]+)(?:\|[^\]]*)?\]\]")

# 图片最外层扩展名（用于判定嵌入是否图片，而非笔记）
_IMG_EXT = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg",
            ".tif", ".tiff", ".avif", ".heic", ".ico")

# 库内附件名 -> 绝对路径 缓存（按 vault 根目录缓存）
_VAULT_INDEX_CACHE = {}


def _scan_vault_files(md_dir):
    """以 md_dir（观察视角为库根）递归建立「文件名 -> 绝对路径」索引，用于解析 Obsidian 相对嵌入。"""
    md_dir = os.path.abspath(md_dir)
    if md_dir in _VAULT_INDEX_CACHE:
        return _VAULT_INDEX_CACHE[md_dir]
    idx = {}
    for root, dirs, files in os.walk(md_dir):
        dirs[:] = [d for d in dirs if d not in (".obsidian", ".trash", ".git") and not d.startswith(".")]
        for fn in files:
            if fn.startswith("."):
                continue
            idx.setdefault(fn, os.path.join(root, fn))
            idx.setdefault(os.path.splitext(fn)[0], os.path.join(root, fn))
    _VAULT_INDEX_CACHE[md_dir] = idx
    return idx


def _resolve_img_path(raw, md_dir, vault_dir=None):
    """把图片路径解析为绝对路径（支持网络/本地/库内相对）。"""
    raw = (raw or "").strip().strip("<>")
    if not raw:
        return raw
    if raw.startswith(("http://", "https://", "data:")):
        return raw
    p = raw.replace("/", os.sep).replace("\\", os.sep)
    cand = []
    if os.path.isabs(p):
        cand.append(p)
    else:
        cand.append(os.path.join(md_dir, p))
    for base in (vault_dir, md_dir):
        if base:
            idx = _scan_vault_files(base)
            key = os.path.basename(p)
            key2 = os.path.splitext(key)[0]
            for k in (p, key, key2):
                if k in idx:
                    cand.append(idx[k])
    for c in cand:
        if os.path.isfile(c):
            return os.path.normpath(c)
    return os.path.normpath(cand[0])


def extract_image_paths(text: str, md_dir: str, vault_dir=None) -> list:
    """从文本中提取所有图片路径（含标准 Markdown 与 Obsidian ![[...]]）。

    相对路径按 md 所在目录补全；若提供 vault_dir，则在库内按文件名全局解析
    （Obsidian 的附件常在附件文件夹中，与笔记不同目录）。
    """
    paths = []
    for m in _IMG_RE.finditer(text):
        paths.append(_resolve_img_path(m.group(1), md_dir, vault_dir))
    for m in _WIKI_RE.finditer(text):
        target = m.group(1).strip()
        # 只把「图片类」嵌入当作图片，笔记嵌入（.md）忽略
        if os.path.splitext(target)[1].lower() in _IMG_EXT or target.lower().endswith(_IMG_EXT):
            paths.append(_resolve_img_path(target, md_dir, vault_dir))
    return paths


def strip_images(text: str) -> str:
    """删除所有图片标签（标准 Markdown + Obsidian ![[...]] 图片），得到纯文本（向量化用）。"""

    def _wiki_sub(m):
        target = m.group(1).strip()
        # 只删图片类嵌入；非图片嵌入（如引用其它笔记）保留文字指向
        if os.path.splitext(target)[1].lower() in _IMG_EXT:
            return ""
        return os.path.splitext(target)[0]

    text = _IMG_RE.sub("", text)
    text = _WIKI_RE.sub(_wiki_sub, text)
    return text


def _tail_clean(text: str) -> str:
    """压缩多余空行 / 去首尾空白。"""
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    return text.strip()


def _make_chunk(text, doc_name, scheme, chunk_id, images, extra_meta=None):
    """组装统一标准结构 {text, meta}。"""
    meta = {
        "doc_name": doc_name,
        "scheme": scheme,
        "chunk_id": chunk_id,
        # 图片路径存为 "a|b|c" 字符串（ChromaDB metadata 只接受标量）
        "images": "|".join([str(p) for p in (images or [])]),
    }
    if extra_meta:
        # 章节层级等附加元数据（全部不参与向量化）
        for k, v in extra_meta.items():
            meta[k] = v
    return {"text": text, "meta": meta}


# ======================================================================
# 方案一：LangChain 标题层级切分（默认，最通用）
#   复用原有 Function_langchainchunk.py 的成熟逻辑：
#   按 ##/###/####/#####/###### 标题切分 + 递归兜底 + 短块过滤 + metadata 清洗
# ======================================================================
HEADERS_TO_SPLIT_ON = [
    ("##", "大章节"),
    ("###", "章节"),
    ("####", "小节"),
    ("#####", "子小节"),
    ("######", "知识点"),
]


def split_langchain_md(md_path, sub_chunk_size=2400, sub_chunk_overlap=200, min_len=80, vault_dir=None):
    """按 Markdown 标题层级切分，返回标准 chunk 列表。"""
    from langchain_text_splitters import (
        MarkdownHeaderTextSplitter,
        RecursiveCharacterTextSplitter,
    )

    md_dir = os.path.dirname(os.path.abspath(md_path))
    doc_name = os.path.basename(md_path)

    with open(md_path, "r", encoding="utf-8") as f:
        raw_md = f.read()

    # 标题格式修复 + 压缩空行（保留图片，稍后按块提取路径）
    clean_md = re.sub(r"^(#{2,6})(\*\*)", r"\1 \2", raw_md, flags=re.MULTILINE)
    clean_md = re.sub(r"\n{3,}", "\n\n", clean_md)

    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=HEADERS_TO_SPLIT_ON, strip_headers=False
    )
    raw_chunks = splitter.split_text(clean_md)

    sub_splitter = RecursiveCharacterTextSplitter(
        chunk_size=sub_chunk_size,
        chunk_overlap=sub_chunk_overlap,
        separators=["\n\n", "\n", "。", "，", " ", ""],
    )
    sub_chunks = sub_splitter.split_documents(raw_chunks)

    out = []
    cid = 0
    for d in sub_chunks:
        images = extract_image_paths(d.page_content, md_dir, vault_dir)
        text = _tail_clean(strip_images(d.page_content))
        if len(text) < min_len:
            continue
        meta = {}
        for k, v in d.metadata.items():
            if isinstance(v, str):
                v = v.replace("**", "").strip()
            if v:
                meta[k] = v
        cid += 1
        out.append(_make_chunk(text, doc_name, "langchain_md", cid, images, meta))
    return out


# ======================================================================
# 方案二：Mistune AST 分块（LaTeX 公式保护 / C 路线）
#   复用原有「自研 Mistune-AST 分块器.py」逻辑：
#   子小节优先完整、$$ 与行内 $ 未闭合时禁止切割、面包屑元数据、图片过滤
# ======================================================================
def _render_ast_children(node):
    return "".join(_render_ast_node(c) for c in node.get("children", []) or [])


def _render_ast_node(node):
    """把单个 mistune AST 节点还原为 Markdown 文本。

    ⚠️ 兼容性修复（相对原「自研 Mistune-AST 分块器.py」）：
      mistune 2.0.4 的 AST **没有 `raw` 字段**，节点是结构化的
      （heading 带 level+children；image 是独立节点 src/alt/title；
      strong/emphasis/codespan/link 等各有自己的 children）。
      原脚本直接取 n["raw"] 会 KeyError，本实现按节点类型递归还原，
      同时保留对旧式含 `raw` 节点的兼容。
    """
    t = node.get("type")
    if t == "heading":
        return "#" * node.get("level", 1) + " " + _render_ast_children(node).strip() + "\n"
    if t == "paragraph":
        return _render_ast_children(node) + "\n"
    if t in ("block_code", "fence"):
        info = node.get("info", "") or ""
        if "raw" in node and "text" not in node:
            body = node["raw"]
        else:
            body = node.get("text", "")
        return "``` {} \n{}\n```\n".format(info, body)
    if t == "block_quote":
        return _render_ast_children(node) + "\n"
    if t == "list":
        return _render_ast_children(node) + "\n"
    if t == "list_item":
        return _render_ast_children(node)
    if t == "block_text":
        return _render_ast_children(node) + "\n"
    if t == "blank_line":
        return "\n"
    if t == "newline":
        return "\n"
    if t == "thematic_break":
        return "---\n"
    if t == "text":
        return node.get("text", "")
    if t == "strong":
        return "**" + _render_ast_children(node) + "**"
    if t == "emphasis":
        return "*" + _render_ast_children(node) + "*"
    if t == "codespan":
        return "`" + node.get("text", "") + "`"
    if t == "link":
        return _render_ast_children(node)
    if t == "image":
        # 还原成 Markdown 图片语法，供 extract_image_paths 捕获
        return "![{}]({})".format(node.get("alt", "") or "", node.get("src", "") or "")
    if t in ("inline_html", "html", "block_html", "block_html"):
        return node.get("text", "") or node.get("raw", "")
    # 旧式/未知节点兜底
    if "raw" in node:
        return node["raw"]
    if "children" in node:
        return _render_ast_children(node)
    return node.get("text", "")


def _render_ast_nodes(nodes):
    return "".join(_render_ast_node(n) for n in nodes)


def _count_latex_delimiter(text):
    block_cnt = text.count("$$")
    temp = text.replace("$$", "")
    inline_cnt = temp.count("$")
    return (block_cnt % 2 == 1, inline_cnt % 2 == 1)


def _is_pure_directory_block(content):
    real = [
        s
        for s in (ln.strip() for ln in content.splitlines())
        if s and not s.startswith(("#", "##", "###", "####", "#####", "######"))
    ]
    return len(real) <= 2


def _split_section_safe_latex(nodes, hard_max):
    result_groups, buf_nodes, buf_text = [], [], ""
    for node in nodes:
        piece = _render_ast_nodes([node])
        candidate_text = buf_text + piece
        unclosed_block, unclosed_inline = _count_latex_delimiter(buf_text)
        if len(candidate_text) > hard_max and not unclosed_block and not unclosed_inline:
            if buf_nodes:
                result_groups.append(buf_nodes)
            buf_nodes = [node]
            buf_text = piece
        else:
            buf_nodes.append(node)
            buf_text = candidate_text
    if buf_nodes:
        result_groups.append(buf_nodes)
    return result_groups


def split_mistune_ast_md(md_path, hard_max=1100, min_len=120, merge_upper_limit=1100, vault_dir=None):
    """Mistune AST 分块（LaTeX 全公式保护）。需 pip install mistune==2.0.4。"""
    import mistune

    md_dir = os.path.dirname(os.path.abspath(md_path))
    doc_name = os.path.basename(md_path)

    with open(md_path, "r", encoding="utf-8") as f:
        md_content = f.read()

    md = mistune.create_markdown(renderer="ast")
    ast_tree = md(md_content)

    breadcrumb_stack, section_buffer, section_list = [], [], []
    for node in ast_tree:
        if node.get("type") == "heading":
            lvl = node["level"]
            headline = _render_ast_node(node).strip().lstrip("#").strip()
            if section_buffer:
                section_list.append((list(breadcrumb_stack), section_buffer))
                section_buffer = []
            while breadcrumb_stack and breadcrumb_stack[-1][0] >= lvl:
                breadcrumb_stack.pop()
            breadcrumb_stack.append((lvl, headline))
            section_buffer.append(node)
        else:
            section_buffer.append(node)
    if section_buffer:
        section_list.append((list(breadcrumb_stack), section_buffer))

    raw_items = []
    for bread_stack, sec_nodes in section_list:
        for g_nodes in _split_section_safe_latex(sec_nodes, hard_max):
            txt = _render_ast_nodes(g_nodes)
            images = extract_image_paths(txt, md_dir, vault_dir)
            clean = _tail_clean(strip_images(txt))
            if len(clean) < min_len or _is_pure_directory_block(clean):
                continue
            bread_texts = ["{} {}".format("#" * lv, t) for lv, t in bread_stack]
            raw_items.append(
                (clean, images, bread_texts, bread_texts[-1] if bread_texts else "无标题")
            )

    # 合并相邻、面包屑完全一致的碎片
    final_items = []
    for clean, images, bread, cur in raw_items:
        if final_items:
            last = final_items[-1]
            if last[2] == bread and len(last[0]) + len(clean) + 2 <= merge_upper_limit:
                merged = {
                    "text": _tail_clean(last[0] + "\n\n" + clean),
                    "images": last[1] + images,
                    "bread": bread,
                    "cur": cur,
                }
                final_items[-1] = (merged["text"], merged["images"], bread, cur)
                continue
        final_items.append((clean, images, bread, cur))

    out = []
    for i, (text, images, bread, cur) in enumerate(final_items, start=1):
        meta = {
            "full_breadcrumb": bread,
            "小节": cur,
        }
        out.append(_make_chunk(text, doc_name, "mistune_ast", i, images, meta))
    return out


# ======================================================================
# 方案三：定长窗口切分（通用兜底，无需任何第三方库）
# ======================================================================
def split_fixed_window(md_path, chunk_size=800, overlap=100, min_len=40, vault_dir=None):
    """无标题依赖的定长窗口切分，适合结构不规整的纯文本类文档。"""
    md_dir = os.path.dirname(os.path.abspath(md_path))
    doc_name = os.path.basename(md_path)
    with open(md_path, "r", encoding="utf-8") as f:
        text = f.read()
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    images_all = extract_image_paths(text, md_dir, vault_dir)
    out = []
    step = max(1, chunk_size - overlap)
    cid = 0
    for start in range(0, len(text), step):
        piece = text[start : start + chunk_size]
        images = extract_image_paths(piece, md_dir, vault_dir)
        clean = _tail_clean(strip_images(piece))
        if len(clean) < min_len:
            continue
        cid += 1
        out.append(_make_chunk(clean, doc_name, "fixed_window", cid, images))
    return out


# ======================================================================
# 切分方案注册表（新增文档/方案只在此加一行）
# ======================================================================
SPLIT_FUNC_MAP = {
    "langchain_md": {
        "label": "1. LangChain 标题切分（默认）",
        "func": split_langchain_md,
    },
    "mistune_ast": {
        "label": "2. Mistune AST 分块（公式保护）",
        "func": split_mistune_ast_md,
    },
    "fixed_window": {
        "label": "3. 定长窗口切分（兜底）",
        "func": split_fixed_window,
    },
}


def list_schemes():
    """返回 [(key, label), ...]，供前端下拉框使用。"""
    return [(k, v["label"]) for k, v in SPLIT_FUNC_MAP.items()]


def run_split(md_path, scheme_key="langchain_md", vault_dir=None, **kwargs):
    """统一调用入口：按方案 key 调对应切分函数。"""
    if scheme_key not in SPLIT_FUNC_MAP:
        raise KeyError("未知切分方案: {}，可选：{}".format(scheme_key, list(SPLIT_FUNC_MAP)))
    return SPLIT_FUNC_MAP[scheme_key]["func"](md_path, vault_dir=vault_dir, **kwargs)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("用法: python chunk_splitter.py <md文件> [方案key]")
        print("可用方案:", list(SPLIT_FUNC_MAP))
        sys.exit(0)
    p = sys.argv[1]
    scheme = sys.argv[2] if len(sys.argv) > 2 else "langchain_md"
    chunks = run_split(p, scheme)
    print("方案 {} 切分完成，共 {} 个 chunk".format(scheme, len(chunks)))
    for c in chunks[:3]:
        print("-" * 70)
        print("meta:", c["meta"])
        print(c["text"][:200])
